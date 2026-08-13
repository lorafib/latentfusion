"""Dense voxel grids and the operations defined purely on them.

Deliberately dependency-light: torch and nothing else. Both the renderer
(`src/utils/render_sdf.py`) and the distance-field losses (`src/loss/loss_df.py`) build on
this, and neither should have to pull in nvblox, open3d or matplotlib to difference a
volume or sample one.

Convention throughout: volumes are `[B,C,D,H,W]` with `D=Z, H=Y, W=X`, bounds are `[B,3]`
as `(x,y,z)`, and sampling uses `grid_sample(align_corners=False)` - so the bounds are the
outer faces of the box and one voxel spans `extent / N` along each axis.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


def world_to_grid_coords(pts_world: torch.Tensor, world_min: torch.Tensor, world_max: torch.Tensor, eps=1e-8):
    """
    pts_world: [B,N,3] -> grid coords [B,N,3] in [-1,1] for grid_sample
    """
    denom = (world_max - world_min).clamp_min(eps)
    pts01 = (pts_world - world_min[:, None, :]) / denom[:, None, :]
    return pts01 * 2.0 - 1.0


def grid_sample_5d(volume: torch.Tensor, coords_bN3: torch.Tensor,
                   padding_mode="border", align_corners=False) -> torch.Tensor:
    """
    volume: [B,C,D,H,W]
    coords: [B,N,3] in [-1,1] (x,y,z) corresponding to (W,H,D)
    returns: [B,C,N]
    """
    B, N, _ = coords_bN3.shape
    coords = coords_bN3.view(B, N, 1, 1, 3)  # [B,N,1,1,3]
    out = F.grid_sample(volume, coords, mode="bilinear",
                        padding_mode=padding_mode, align_corners=align_corners)
    return out[:, :, :, 0, 0]  # [B,C,N]


def _central_difference(field: torch.Tensor, dim: int) -> torch.Tensor:
    """Undivided central difference along `dim`, second-order one-sided at both ends.

    Interior: f[i+1] - f[i-1]. First slice: -3f0 + 4f1 - f2. Last slice:
    3f_n - 4f_{n-1} + f_{n-2}. Dividing the result by 2h gives an O(h^2) derivative
    everywhere, including the boundary, where a replicated or clamped difference would
    instead return half the true slope.

    The expressions are written as a forward/backward pair rather than as the collected
    one-sided formulae so the arithmetic matches the original SDFDiff-derived
    implementation term for term.
    """
    n = field.shape[dim] - 1

    def at(i: int) -> torch.Tensor:
        return field.select(dim, i)

    forward = torch.cat(
        (field.narrow(dim, 1, n), (3 * at(n) - 3 * at(n - 1) + at(n - 2)).unsqueeze(dim)),
        dim,
    )
    backward = torch.cat(
        ((-3 * at(1) + 3 * at(0) + at(2)).unsqueeze(dim), field.narrow(dim, 0, n)),
        dim,
    )
    return forward - backward


def lattice_gradient(scalar_field: torch.Tensor, spacing: torch.Tensor) -> torch.Tensor:
    """Gradient of a scalar field sampled on its own voxel lattice.

    scalar_field: [B,D,H,W] with D=Z, H=Y, W=X
    spacing:      [B,3] world units per voxel as (x,y,z)
    returns:      [B,3,D,H,W] in (x,y,z) channel order

    One estimator for both consumers. The losses want an accurate gradient for the eikonal
    and curvature terms; the renderer samples this trilinearly to get a normal at arbitrary
    points. The boundary stencil matters more than it looks: a replicate-padded central
    difference returns half the true slope on the outermost slice, which is wrong for a
    loss that asks ||grad|| to be 1.
    """
    # dims of [B,D,H,W] are (batch, z, y, x), so x is dim 3 and z is dim 1.
    gx = _central_difference(scalar_field, 3)
    gy = _central_difference(scalar_field, 2)
    gz = _central_difference(scalar_field, 1)
    grad = torch.stack([gx, gy, gz], dim=1)  # [B,3,D,H,W]
    return grad / (2.0 * spacing)[:, :, None, None, None]


@dataclass
class VoxelGrid:
    """One volume on a voxel lattice, together with the world box it spans.

    volume:        [B,C,D,H,W] with D=Z, H=Y, W=X
    world_min/max: [B,3] as (x,y,z)

    Deliberately generic: the SDF, the colour and the SDF gradient are all just a volume
    over a box, differing only in channel count. One container for all three beats three
    near-identical ones.
    """
    volume: torch.Tensor
    world_min: torch.Tensor
    world_max: torch.Tensor

    @property
    def voxel_size(self) -> torch.Tensor:
        """World-space size of one voxel, [B,3] as (x,y,z).

        `align_corners=False` puts the bounds on the outer faces, so a voxel is
        `extent / N`, not `extent / (N-1)`.
        """
        _, _, D, H, W = self.volume.shape
        extent = (self.world_max - self.world_min).clamp_min(1e-8)  # [B,3]
        return torch.stack([extent[:, 0] / W, extent[:, 1] / H, extent[:, 2] / D], dim=-1)

    def batch_slice(self, index: int) -> "VoxelGrid":
        return VoxelGrid(
            volume=self.volume[index : index + 1],
            world_min=self.world_min[index : index + 1],
            world_max=self.world_max[index : index + 1],
        )

    def sample(self, pts_world: torch.Tensor) -> torch.Tensor:
        """Trilinearly sample at [B,N,3] world points, returning [B,N,C]."""
        coords = world_to_grid_coords(pts_world, self.world_min, self.world_max)
        return grid_sample_5d(self.volume, coords).permute(0, 2, 1)


def build_sdf_gradient_volume(sdf: VoxelGrid) -> VoxelGrid:
    """Differentiate the SDF once on the lattice instead of six times per sample point.

    Returns a [B,3,D,H,W] grid in (x,y,z) channel order over the *same* box as the SDF, so
    the two share grid coordinates and can be sampled together.

    Sampling this trilinearly is what gives the renderer its normals. In the interior it is
    exactly the central difference of the trilinear interpolant at a one-voxel step,
    because the interpolant is a tensor product: shifting by one lattice spacing along an
    axis leaves the other two axes' weights untouched, so the difference interpolates the
    way the values do. In the outermost voxel it differs from that, by using the accurate
    one-sided stencil rather than reproducing what `padding_mode="border"` would clamp to -
    measured at 3e-16 on the render for a surface inside the box, and 3e-06 for a surface
    sitting on the box face.
    """
    return VoxelGrid(
        volume=lattice_gradient(sdf.volume[:, 0], sdf.voxel_size),
        world_min=sdf.world_min,
        world_max=sdf.world_max,
    )


@dataclass
class SdfScene:
    """What the encoder hands the decoder: an SDF and its colour on one shared lattice.

    sdf: [B,1,...] and rgb: [B,3,...] over the same box, so one set of grid coordinates
    serves both.

    color_is_positional_debug marks an `rgb` that is `position_to_rgb` of the voxel centres
    rather than a predicted appearance. Such a render must not be compared against
    photographs without saying so on purpose; see
    `DecoderVolSDFCfg.allow_positional_debug_color`.
    """
    sdf: VoxelGrid
    rgb: VoxelGrid
    color_is_positional_debug: bool = False

    def batch_slice(self, index: int) -> "SdfScene":
        return SdfScene(
            sdf=self.sdf.batch_slice(index),
            rgb=self.rgb.batch_slice(index),
            color_is_positional_debug=self.color_is_positional_debug,
        )

    def sampling_volume(self, grad: VoxelGrid) -> VoxelGrid:
        """sdf | rgb | grad packed into one [B,7,...] grid: channels 0, 1:4, 4:7.

        All three sit on the same lattice over the same box, so packing them once lets
        every ray chunk fetch value, colour and normal with a single `grid_sample` instead
        of one per volume.
        """
        return VoxelGrid(
            volume=torch.cat([self.sdf.volume, self.rgb.volume, grad.volume], dim=1),
            world_min=self.sdf.world_min,
            world_max=self.sdf.world_max,
        )
