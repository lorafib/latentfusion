"""Volume rendering of a dense voxel SDF with Neuralangelo-style NeuS alphas.

The grid is built by the encoder in `query3d._voxel_grid_scene_from_sdf` and consumed
by `DecoderVolSDF`. All sampling goes through `grid_sample` with
`align_corners=False`, so `world_min`/`world_max` are the outer faces of the volume and
one voxel spans `extent / N` in world units along each axis.
"""

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .sdf_grid import (
    SdfScene,
    VoxelGrid,
    build_sdf_gradient_volume,
    grid_sample_5d,
    world_to_grid_coords,
)


# ------------------------------------------------------------
# Camera / Rays
# ------------------------------------------------------------

def normalized_intrinsics_to_pixel_intrinsics(
    K_norm: torch.Tensor, H: int, W: int
) -> torch.Tensor:
    """
    Intrinsics are stored normalized: fx, fy by image width/height and cx, cy in
    [0,1] relative coords. Convert to pixel-space K.

    K_norm: [...,3,3]
    returns: [...,3,3] pixel intrinsics
    """
    K = K_norm.clone()

    # Convert fx, fy
    K[..., 0, 0] = K_norm[..., 0, 0] * W
    K[..., 1, 1] = K_norm[..., 1, 1] * H

    # Convert cx, cy
    K[..., 0, 2] = K_norm[..., 0, 2] * W
    K[..., 1, 2] = K_norm[..., 1, 2] * H

    return K


def make_pixel_grid(
    H: int, W: int, device: torch.device, dtype: torch.dtype,
    downsample: int = 1, center_pixels: bool = True
) -> Tuple[torch.Tensor, int, int]:
    """
    Returns pixel coordinates grid [h,w,2] (x,y) in pixel units.

    Rendering at `downsample` d produces one ray per d x d block of pixels.
    `center_pixels` aims that ray at the block centre, which sits `d/2` from the block's
    first pixel - not `0.5`, which is only correct at d = 1. Offsetting by `0.5` at d = 4
    points every ray 1.5 px up and to the left of its block, misregistering the whole
    low-resolution render against the full-resolution image it is compared against.

    Coordinates are indexed per block rather than strided over the full pixel range, which
    keeps the count at exactly h * w: `arange(0, H, d)` would yield `ceil(H/d)` rows while
    the caller reshapes to `floor(H/d)`, mismatching whenever d does not divide H.
    """
    h = H // downsample
    w = W // downsample
    offset = 0.5 * downsample if center_pixels else 0.0
    ys = torch.arange(h, device=device, dtype=dtype) * downsample + offset
    xs = torch.arange(w, device=device, dtype=dtype) * downsample + offset
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], dim=-1)  # [h,w,2]
    return grid, h, w


def rays_from_c2w_and_K(
    c2w: torch.Tensor,
    K_pix: torch.Tensor,
    H: int, W: int,
    downsample: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """
    c2w: [4,4]
    K_pix: [3,3] in pixels
    Returns:
      rays_o: [N,3]
      rays_d: [N,3], NOT normalized: the camera-space z component is exactly 1, so the
              ray parameter t is metric z-depth rather than Euclidean distance along the
              ray. `near`/`far` and the ground-truth depth maps are z-planes, so this is
              the convention the rest of the pipeline already assumes. Anything that needs
              a true arc length must scale by ||rays_d|| = 1/cos(theta).
      h,w: render resolution
    """
    device = c2w.device
    dtype = c2w.dtype
    pix, h, w = make_pixel_grid(H, W, device, dtype, downsample=downsample)

    fx = K_pix[0, 0]
    fy = K_pix[1, 1]
    cx = K_pix[0, 2]
    cy = K_pix[1, 2]

    # Camera-space directions
    x = (pix[..., 0] - cx) / fx
    y = (pix[..., 1] - cy) / fy
    z = torch.ones_like(x)
    dirs_cam = torch.stack([x, y, z], dim=-1)  # [h,w,3]

    # World-space
    R = c2w[:3, :3]  # camera-to-world rotation
    t = c2w[:3, 3]   # camera origin in world

    # Deliberately not normalized; see the docstring.
    dirs_world = (dirs_cam @ R.T)

    rays_o = t[None, None, :].expand_as(dirs_world).reshape(-1, 3)
    rays_d = dirs_world.reshape(-1, 3)
    return rays_o, rays_d, h, w


# ------------------------------------------------------------
# Voxel SDF sampling (trilinear via grid_sample)
# ------------------------------------------------------------

def position_to_rgb(pos01: torch.Tensor) -> torch.Tensor:
    """
    pos01: [...,3] in [0,1]
    returns: [...,3] in [0,1]

    A debug colormap that makes a position legible as a color. It is not a
    predicted appearance: see `DecoderVolSDFCfg.allow_positional_debug_color`.
    """
    x, y, z = pos01[..., 0], pos01[..., 1], pos01[..., 2]

    # Make it more visually distinct than raw xyz
    r = x
    g = y
    b = z

    # Add a bit of "banding" contrast without hard steps
    r = torch.sin((r * 2.0 - 1.0) * math.pi * 0.5) * 0.5 + 0.5
    g = torch.sin((g * 2.0 - 1.0) * math.pi * 0.5) * 0.5 + 0.5
    b = torch.sin((b * 2.0 - 1.0) * math.pi * 0.5) * 0.5 + 0.5

    return torch.stack([r, g, b], dim=-1).clamp(0.0, 1.0)


# ------------------------------------------------------------
# NeuS-style weights from SDF (Neuralangelo variant)
# ------------------------------------------------------------

def get_iter_cos(true_cos: torch.Tensor, progress: float) -> torch.Tensor:
    term0 = 0.8 * F.relu(-true_cos * 0.5 + 0.5) + 0.2
    term1 = F.relu(-true_cos)
    return -((1.0 - progress) * term0 + progress * term1)


def compute_neus_alphas_na(
    ray_unit: torch.Tensor,      # [B,R,3]
    sdfs: torch.Tensor,          # [B,R,N]
    gradients: torch.Tensor,     # [B,R,N,3]
    dists: torch.Tensor,         # [B,R,N]
    inv_s: float,
    progress: float = 1.0,
    eps: float = 1e-5,
    ray_len: torch.Tensor | None = None,   # [B,R], ||rays_d||
) -> torch.Tensor:
    grad_n = F.normalize(gradients, dim=-1)
    true_cos = (ray_unit[:, :, None, :] * grad_n).sum(dim=-1)   # [B,R,N]
    iter_cos = get_iter_cos(true_cos, progress=progress)

    dist_intvs = dists[:, :, 1:] - dists[:, :, :-1]
    dist_intvs = torch.cat([dist_intvs, dist_intvs[:, :, -1:]], dim=-1)
    if ray_len is not None:
        # `dists` is z-depth, but the SDF it is compared against is in world units, so the
        # segment length along the ray is the z interval times 1/cos(theta).
        dist_intvs = dist_intvs * ray_len[:, :, None]

    est_prev_sdf = sdfs - iter_cos * dist_intvs * 0.5
    est_next_sdf = sdfs + iter_cos * dist_intvs * 0.5

    prev_cdf = torch.sigmoid(est_prev_sdf * inv_s)
    next_cdf = torch.sigmoid(est_next_sdf * inv_s)
    alphas = ((prev_cdf - next_cdf) / (prev_cdf + eps))
    # The lower bound is a floor, not just a range guard: it keeps some gradient alive in
    # empty space instead of hard-zeroing it. The cost is that a ray through empty space
    # accumulates ~1 - (1-eps)^N of opacity (~1.9e-3 at eps=1e-5, N=192), well under the
    # `acc > 1e-2` threshold that selects the background depth.
    alphas = alphas.clamp(eps, 1.0)
    return alphas


def alpha_to_weights(alphas: torch.Tensor) -> torch.Tensor:
    """
    alphas: [B,R,N]
    returns weights: [B,R,N]
    """
    one_minus = (1.0 - alphas).clamp(0.0, 1.0)
    trans = torch.cumprod(
        torch.cat([torch.ones_like(one_minus[:, :, :1]), one_minus[:, :, :-1]], dim=2),
        dim=2
    )
    return trans * alphas


# ------------------------------------------------------------
# Renderer
# ------------------------------------------------------------

@dataclass
class RenderConfig:
    n_samples: int = 128
    inv_s: float | torch.Tensor = 50.0
    downsample: int = 4
    white_bg: bool = True
    # Rays marched per chunk. Bounds peak memory without affecting the result.
    ray_chunk: int = 65536
    # Narrow near/far to the grid's bounding box before sampling. Off by default: the
    # released weights were not trained with it, and it visibly changes the render.
    clip_to_bbox: bool = False


def ray_aabb_intersect(
    rays_o: torch.Tensor,   # [B,N,3]
    rays_d: torch.Tensor,   # [B,N,3]
    world_min: torch.Tensor,  # [B,3]
    world_max: torch.Tensor,  # [B,3]
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Slab test against the grid bounds. Returns t_lo, t_hi, hit, each [B,N].

    `t` is in the same units as the ray parameter, i.e. z-depth for the z-normalized
    directions this module produces.

    A direction component smaller than `eps` is replaced by a signed `eps`, which turns
    the slab it cannot cross into a huge but finite interval. That interval never
    constrains the intersection when the origin lies inside the slab, and empties it when
    the origin lies outside, which is exactly the desired parallel-ray behaviour without
    branching or infinities. Rays that lie exactly in a boundary plane come out as misses;
    that set has zero measure and contributes no volume.
    """
    safe_d = torch.where(rays_d.abs() < eps, torch.full_like(rays_d, eps).copysign(rays_d), rays_d)
    t0 = (world_min[:, None, :] - rays_o) / safe_d
    t1 = (world_max[:, None, :] - rays_o) / safe_d
    t_lo = torch.minimum(t0, t1).amax(dim=-1)
    t_hi = torch.maximum(t0, t1).amin(dim=-1)
    return t_lo, t_hi, t_hi > t_lo


def stratified_samples_per_ray(
    near: torch.Tensor,   # [B,N]
    far: torch.Tensor,    # [B,N]
    n_samples: int,
    randomized: bool = True,
) -> torch.Tensor:
    """
    Returns t: [B,N,n_samples] in [near, far] per ray.

    Split [near, far] into `n_samples` equal bins and draw
    one sample per bin - uniformly inside it when randomized, at its centre otherwise.

    """
    assert near.ndim == 2 and far.ndim == 2, (near.shape, far.shape)
    B, N = near.shape
    device, dtype = near.device, near.dtype

    # Lower edge of each of the n_samples equal bins, in [0,1).
    edges = torch.arange(n_samples, device=device, dtype=dtype) / n_samples  # [S]
    u = edges.view(1, 1, n_samples).expand(B, N, n_samples)                  # [B,N,S]

    if randomized:
        offset = torch.rand(B, N, n_samples, device=device, dtype=dtype)
    else:
        offset = 0.5
    u = u + offset / n_samples

    t = near[..., None] + (far - near)[..., None] * u  # [B,N,S]
    return t


def render_rays(
    scene: SdfScene,
    rays_o: torch.Tensor,  # [N,3]
    rays_d: torch.Tensor,  # [N,3]
    near: torch.Tensor,    # [N] or scalar
    far: torch.Tensor,     # [N] or scalar
    n_samples: int = 256,
    inv_s: float = 10.0,
    randomized: bool = False,
    progress: float = 1.0,
    white_bg: bool = True,
    ray_chunk: int = 65536,
    clip_to_bbox: bool = False,
):
    device = rays_o.device
    dtype = rays_o.dtype
    N = rays_o.shape[0]
    B = 1

    rays_o_b = rays_o[None, ...]  # [1,N,3]
    rays_d_b = rays_d[None, ...]  # [1,N,3]
    ray_unit = F.normalize(rays_d_b, dim=-1)
    # rays_d is z-normalized, not unit length, so t is z-depth. Keep the scale factor for
    # the alpha computation, which needs true distances along the ray.
    ray_len = rays_d_b.norm(dim=-1)  # [1,N]

    near = near.reshape(-1)
    far = far.reshape(-1)
    if near.numel() == 1:
        near = near.expand(N)
    if far.numel() == 1:
        far = far.expand(N)
    near_bn = near[None, :]  # [1,N]
    far_bn  = far[None, :]   # [1,N]

    world_min = scene.sdf.world_min.to(device=device, dtype=dtype)
    world_max = scene.sdf.world_max.to(device=device, dtype=dtype)

    # Background depth keeps using the caller's far plane even when sampling is clipped.
    far_bg_bn = far_bn
    hit_volume = None
    if clip_to_bbox:
        # Without this the samples spread over the whole dataset near/far range while the
        # grid occupies part of it, so a large fraction land where inside_volume forces
        # alpha = 0. Clipping concentrates them on the part of the ray that can matter.
        t_lo, t_hi, box_hit = ray_aabb_intersect(rays_o_b, rays_d_b, world_min, world_max)
        near_c = torch.maximum(near_bn, t_lo)
        far_c = torch.minimum(far_bn, t_hi)
        overlap = box_hit & (far_c > near_c)
        # Rays that miss keep a degenerate span so the shapes stay uniform; their samples
        # are masked out below, so the span only has to be finite and ordered.
        near_orig_bn = near_bn
        near_bn = torch.where(overlap, near_c, near_orig_bn)
        far_bn = torch.where(overlap, far_c, near_orig_bn + torch.finfo(dtype).eps)
        hit_volume = overlap

    # Sample distances for every ray up front, so the jitter values - and therefore the
    # render - do not depend on how the rays are chunked below.
    t = stratified_samples_per_ray(near_bn, far_bn, n_samples, randomized=randomized)

    # Built once and reused by every chunk. The gradient shares the SDF's box, so value,
    # color and normal all ride in one [B,7,...] volume and a chunk needs a single
    # grid_sample.
    grad_grid = build_sdf_gradient_volume(scene.sdf)
    packed = scene.sampling_volume(grad_grid)

    # Compositing is per-ray, so chunking the march is exact. It bounds peak memory,
    # which otherwise scales with rays * n_samples.
    rgb_chunks, acc_chunks, depth_chunks = [], [], []
    chunk = max(1, ray_chunk)
    for lo in range(0, N, chunk):
        hi = min(lo + chunk, N)
        t_c = t[:, lo:hi]                                     # [1,n,S]
        o_c = rays_o_b[:, lo:hi]
        d_c = rays_d_b[:, lo:hi]
        n_c = hi - lo

        pts = o_c[:, :, None, :] + d_c[:, :, None, :] * t_c[..., None]   # [1,n,S,3]
        pts_flat = pts.reshape(B, n_c * n_samples, 3)
        inside_volume = ((pts >= world_min[:, None, None, :]) & (pts <= world_max[:, None, None, :])).all(dim=-1)
        if hit_volume is not None:
            inside_volume = inside_volume & hit_volume[:, lo:hi, None]

        sampled = packed.sample(pts_flat)                    # [B,n*S,7] = sdf | rgb | grad
        sdf = sampled[..., 0].view(B, n_c, n_samples)
        rgb = sampled[..., 1:4].view(B, n_c, n_samples, 3)
        grad = sampled[..., 4:7].view(B, n_c, n_samples, 3)

        # alphas + weights 
        alphas = compute_neus_alphas_na(
            ray_unit=ray_unit[:, lo:hi],
            sdfs=sdf,
            gradients=grad,
            dists=t_c,
            inv_s=inv_s,
            progress=progress,
            ray_len=ray_len[:, lo:hi],
        )
        alphas = torch.where(inside_volume, alphas, torch.zeros_like(alphas))
        weights = alpha_to_weights(alphas)  # [1,n,S]

        # composite rgb
        rgb_chunks.append((weights[..., None] * rgb).sum(dim=2))   # [1,n,3]
        acc_c = weights.sum(dim=2)                                 # [1,n]
        acc_chunks.append(acc_c)
        depth_chunks.append((weights * t_c).sum(dim=2) / acc_c.clamp_min(1e-8))

    rgb_out = torch.cat(rgb_chunks, dim=1)
    acc = torch.cat(acc_chunks, dim=1)
    depth = torch.cat(depth_chunks, dim=1)

    # background handling
    depth = torch.where(acc > 1e-2, depth, far_bg_bn)
    if white_bg:
        rgb_out = rgb_out + (1.0 - acc[..., None])

    return {
        "rgb": rgb_out[0],           # [N,3]
        "depth": depth[0],           # [N]
        "acc": acc[0],               # [N]
    }


def render_view(
    progress: float,
    scene: SdfScene,
    c2w: torch.Tensor,          # [4,4]
    K_norm: torch.Tensor,       # [3,3] normalized
    H: int, W: int,
    near: torch.Tensor,         # scalar or [..]
    far: torch.Tensor,          # scalar or [..]
    cfg: RenderConfig,
) -> Dict[str, torch.Tensor]:
    K_pix = normalized_intrinsics_to_pixel_intrinsics(K_norm, H, W)
    rays_o, rays_d, h, w = rays_from_c2w_and_K(c2w, K_pix, H, W, downsample=cfg.downsample)

    # near/far per-ray (broadcast OK)
    out = render_rays(
        scene=scene,
        rays_o=rays_o,
        rays_d=rays_d,
        near=near,
        far=far,
        n_samples=cfg.n_samples,
        inv_s=cfg.inv_s,
        randomized=True, # Stochastic at eval as well, so renders vary run to run.
        progress=progress,
        white_bg=cfg.white_bg,
        ray_chunk=cfg.ray_chunk,
        clip_to_bbox=cfg.clip_to_bbox,
    )

    rgb = out["rgb"].view(h, w, 3).permute(2, 0, 1).contiguous()  # [3,h,w]
    depth = out["depth"].view(h, w)
    acc = out["acc"].view(h, w)

    return {"rgb": rgb, "depth": depth, "acc": acc}
