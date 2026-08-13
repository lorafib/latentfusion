import torch
from torch import nn
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as pl

# sdf processing on combined pcd
import torch
from typing import Optional, Tuple, Union

class TSDF:
    """
    Batched TSDF/SDF from point clouds using pure PyTorch.

    Initialize with:
      points:  [B, N, 3]
      normals: [B, N, 3] (optional, unit vectors). If omitted and
               estimate_normals=True, per-point normals are estimated with PCA.
    Sign rule (when normals exist):
      sign(x) = sign( (x - p_nn) · n_nn )  where p_nn/n_nn are the nearest
      point/normal. Magnitude is the true nearest point distance.
    Without normals, distances are unsigned; truncation/normalization still apply.
    """

    def __init__(
        self,
        points: torch.Tensor,                          # [B, N, 3]
        normals: Optional[torch.Tensor] = None,        # [B, N, 3] (optional)
        *,
        estimate_normals: bool = False,
        knn_k: int = 16,
        bbox: Optional[torch.Tensor] = None,           # [B, 2, 3] (min,max)
        truncation: Optional[float] = None,            # absolute distance
        normalize: bool = True,                        # scale by truncation to [-1,1]
        padding_ratio: float = 0.03,                   # extra extent on auto bbox
    ):
        assert points.ndim == 3 and points.size(-1) == 3, "points must be [B,N,3]"
        self.points = points
        self.device = points.device
        self.dtype = points.dtype
        self.B, self.N, _ = points.shape

        # Prepare/estimate normals if requested
        if normals is None and estimate_normals:
            normals = self._estimate_normals_pca(points, k=knn_k)
        if normals is not None:
            assert normals.shape == points.shape
            normals = torch.nn.functional.normalize(normals.to(self.device, self.dtype), dim=-1, eps=1e-9)
        self.normals = normals  # may be None

        # Bounding boxes per batch
        if bbox is None:
            pmin = points.amin(dim=1)                                  # [B,3]
            pmax = points.amax(dim=1)                                  # [B,3]
            center = 0.5 * (pmin + pmax)
            half_extent = 0.5 * (pmax - pmin).amax(dim=-1, keepdim=True)  # [B,1] -> cubic box
            half_extent = half_extent * (1.0 + float(padding_ratio))
            mins = center - half_extent
            maxs = center + half_extent
        else:
            assert bbox.shape == (self.B, 2, 3)
            mins = bbox[:, 0, :].to(self.device, self.dtype)
            maxs = bbox[:, 1, :].to(self.device, self.dtype)

        self.mins = mins                                              # [B,3]
        self.maxs = maxs                                              # [B,3]
        self.ranges = (self.maxs - self.mins).clamp(min=1e-12)        # [B,3]

        # Truncation/normalization config
        self.user_truncation = truncation
        self.normalize = bool(normalize)

    # ------------------------------ Public API ------------------------------

    @torch.no_grad()
    def to_volume(
        self,
        grid_size: Union[int, Tuple[int, int, int]] = 128,
        *,
        truncation: Optional[float] = None,
        chunk_voxels: int = 262_144,
        return_aux: bool = False,
    ):
        """
        Create a (t)SDF/TSDF volume on a regular grid covering the per-batch bbox.
        Returns:
          tsdf: [B, D, H, W] (Z,Y,X) on voxel centers.
          If return_aux=True, also returns (mins [B,3], maxs [B,3], voxel_size_xyz [B,3]).
        """
        if isinstance(grid_size, int):
            D = H = W = grid_size
        else:
            assert len(grid_size) == 3, "grid_size must be int or (D,H,W)"
            D, H, W = grid_size

        steps = self._voxel_sizes((D, H, W))                           # [B,3]
        voxel_diag = torch.linalg.norm(steps, dim=-1)                  # [B]
        trunc = self._resolve_truncation(truncation, voxel_diag)

        # Generate voxel center coordinates in world space: [B, M, 3]
        coords = self._grid_world_coords(D, H, W)                      # [B, M, 3]
        tsdf_flat = self._sdf_at(coords, trunc=trunc, chunk=chunk_voxels)  # [B, M]
        tsdf = tsdf_flat.view(self.B, D, H, W)

        if return_aux:
            return tsdf, self.mins, self.maxs, steps
        return tsdf

    @torch.no_grad()
    def query(
        self,
        query_points: torch.Tensor,     # [B, M, 3] or [M, 3]
        *,
        truncation: Optional[float] = None,
        normalize: Optional[bool] = None,
        chunk: int = 262_144,
    ) -> torch.Tensor:
        """
        Query SDF/TSDF values at arbitrary batched 3D points (world coordinates).

        Args:
          query_points: [B, M, 3] (batch aligned with initializer) or [M, 3] (B=1).
          truncation: absolute truncation distance; if None uses initializer rule.
          normalize:  if True, scales by truncation to [-1, 1]. If None, uses initializer's setting.
          chunk:      number of query points per chunk (memory control).

        Returns:
          sdf: [B, M] signed if normals are available; otherwise unsigned.
        """
        qp = query_points
        if qp.ndim == 2:                     # [M,3] -> [1,M,3]
            qp = qp[None, ...]
        assert qp.ndim == 3 and qp.size(-1) == 3, "query_points must be [B,M,3] or [M,3]"
        assert qp.shape[0] == self.B, f"query batch {qp.shape[0]} != TSDF batch {self.B}"
        qp = qp.to(self.device, self.dtype)

        # Pick truncation/normalization
        # Use voxel diag from a "virtual" 128 grid to get a sensible default if needed.
        if truncation is None:
            steps = self._voxel_sizes((128, 128, 128))
            voxel_diag = torch.linalg.norm(steps, dim=-1)
            trunc = self._resolve_truncation(None, voxel_diag)
        else:
            trunc = float(truncation)

        norm = self.normalize if normalize is None else bool(normalize)

        sdf = self._sdf_at(qp, trunc=trunc, chunk=chunk)               # [B, M]
        if norm and trunc > 0:
            sdf = sdf / trunc
        return sdf

    # ------------------------------ Internals -------------------------------

    @staticmethod
    @torch.no_grad()
    def _estimate_normals_pca(points: torch.Tensor, k: int = 16) -> torch.Tensor:
        """
        Local PCA normals. O(N^2) pairwise distances.
        points: [B, N, 3] -> normals: [B, N, 3]
        """
        B, N, _ = points.shape
        device, dtype = points.device, points.dtype
        kk = min(k + 1, max(2, N))

        dists = torch.cdist(points, points)                                # [B,N,N]
        knn_idx = dists.topk(kk, largest=False).indices[:, :, 1:kk]        # [B,N,k]

        bidx = torch.arange(B, device=device)[:, None, None]
        nbrs = points[bidx, knn_idx, :]                                    # [B,N,k,3]
        centers = points[:, :, None, :]                                    # [B,N,1,3]
        X = nbrs - centers                                                 # [B,N,k,3]

        cov = X.transpose(-1, -2) @ X                                      # [B,N,3,3]
        cov = cov / max(1, k)
        evals, evecs = torch.linalg.eigh(cov)
        normals = evecs[..., 0]                                            # smallest eigenvector
        normals = torch.nn.functional.normalize(normals, dim=-1, eps=1e-9)

        # Coarse outward orientation: point away from batch centroid
        centroid = points.mean(dim=1, keepdim=True)                        # [B,1,3]
        toward_out = torch.sign(((points - centroid) * normals).sum(-1, keepdim=True) + 1e-12)
        normals = normals * toward_out
        return normals

    def _voxel_sizes(self, grid_size: Tuple[int, int, int]) -> torch.Tensor:
        D, H, W = grid_size
        steps = self.ranges / torch.tensor(
            [max(1, D - 1), max(1, H - 1), max(1, W - 1)],
            device=self.device, dtype=self.dtype
        )  # [B,3]
        return steps

    def _resolve_truncation(self, truncation_arg: Optional[float], voxel_diag: torch.Tensor) -> float:
        """
        Choose the truncation radius (a single float for all batches) if not given.
        Default = 3 * max(voxel_diag) which is ~3 voxel diagonals.
        """
        if truncation_arg is not None:
            return float(truncation_arg)
        if self.user_truncation is not None:
            return float(self.user_truncation)
        return float(3.0 * voxel_diag.max().item())

    def _grid_world_coords(self, D: int, H: int, W: int) -> torch.Tensor:
        """
        Returns voxel-center world coordinates: [B, (D*H*W), 3]
        """
        zs = torch.linspace(0, 1, D, device=self.device, dtype=self.dtype)
        ys = torch.linspace(0, 1, H, device=self.device, dtype=self.dtype)
        xs = torch.linspace(0, 1, W, device=self.device, dtype=self.dtype)
        zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")        # [D,H,W]
        base = torch.stack([zz, yy, xx], dim=-1).reshape(-1, 3)       # [M,3]
        coords = self.mins[:, None, :] + base[None, :, :] * self.ranges[:, None, :]
        return coords                                                 # [B,M,3]

    def _sdf_at(self, q: torch.Tensor, *, trunc: float, chunk: int) -> torch.Tensor:
        """
        Compute (signed or unsigned) distances at query points q: [B, M, 3]
        Returns [B, M], truncated (and optionally normalized by caller).
        """
        B, M, _ = q.shape
        out = torch.empty((B, M), device=self.device, dtype=self.dtype)
        m = 0
        while m < M:
            m2 = min(m + chunk, M)
            q_chunk = q[:, m:m2, :]                                    # [B,m,3]
            d = torch.cdist(q_chunk, self.points)                      # [B,m,N]
            min_d, min_idx = d.min(dim=-1)                             # [B,m], [B,m]
            if self.normals is not None:
                bidx = torch.arange(B, device=self.device)[:, None]
                nn_pts = self.points[bidx, min_idx, :]                 # [B,m,3]
                nn_nrm = self.normals[bidx, min_idx, :]                # [B,m,3]
                plane_dot = ((q_chunk - nn_pts) * nn_nrm).sum(dim=-1)  # [B,m]
                sign = torch.sign(plane_dot + 1e-12)
                sdf_chunk = min_d * sign
            else:
                sdf_chunk = min_d
            # Truncate
            sdf_chunk = torch.clamp(sdf_chunk, min=-trunc, max=trunc)
            out[:, m:m2] = sdf_chunk
            m = m2
        return out

# ------------------------------ Example usage ------------------------------
if __name__ == "__main__":
    B, N = 2, 10_000
    pts = torch.randn(B, N, 3, device="cuda", dtype=torch.float32) * 0.5

    tsdf = TSDF(pts, estimate_normals=False, truncation=None, normalize=True)

    # 1) Build a 128^3 TSDF volume
    vol, mins, maxs, vox = tsdf.to_volume(128, return_aux=True)
    print(vol.shape, vox[0])  # [2,128,128,128], per-axis voxel sizes

    # 2) Query SDF at arbitrary 3D points (batched)
    Q = 50_000
    qpts = torch.empty(B, Q, 3, device=pts.device).uniform_(mins[:, None, :], maxs[:, None, :])
    sdf_vals = tsdf.query(qpts)  # [B, Q], normalized to [-1,1] by default
    print(sdf_vals.shape)



