#!/usr/bin/env python3
"""
pca_voxel_slices.py

Inputs:
  - feats: list of .pth files, each containing a tensor of shape (1, C, D, H, W)
  - optional sdfs: list of .pth files, aligned 1:1 with feats, each containing a tensor of shape
        (1, s*D, s*H, s*W, 1)  (note the channel last)

If SDFs are provided:
  - nearest-upsample the feature tensor to match the SDF resolution (s*D, s*H, s*W)
  - create mask: abs(sdf) < t (default t=0.025)
  - fit PCA only on masked voxels across all files
  - project ALL voxels to PCs (using that PCA), normalize RGB as before, then set masked-out voxels to white
  - save central slices along main axes

If SDFs are NOT provided:
  - behaves like before: PCA on all voxels at the feature resolution

Usage:
  python pca_voxel_slices.py feats1.pth feats2.pth --outdir out
  python pca_voxel_slices.py feats1.pth feats2.pth --sdf-files sdf1.pth sdf2.pth --outdir out
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

import sys
sys.path.append("..")
sys.path.append(".")
from src.model.sdf_nvblox_wrapper import extract_mesh_from_tsdf_grid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "feat_files",
        nargs="+",
        help="List of .pth feature files. Each must contain a tensor of shape (1,C,D,H,W) or a dict with such a tensor.",
    )
    p.add_argument(
        "--sdf-files",
        nargs="*",
        default=None,
        help="Optional list of .pth SDF files aligned with feat_files. Each must contain a tensor of shape (1,sD,sH,sW,1).",
    )
    p.add_argument(
        "--feat-tensor-key",
        default=None,
        help="If feature .pth contains a dict, specify which key holds the (1,C,D,H,W) tensor. "
             "If omitted, the script tries to find the first tensor with shape (1,C,D,H,W).",
    )
    p.add_argument(
        "--sdf-tensor-key",
        default=None,
        help="If SDF .pth contains a dict, specify which key holds the (1,sD,sH,sW,1) tensor. "
             "If omitted, the script tries to find the first tensor with shape (1,*,*,*,1).",
    )
    p.add_argument(
        "--sdf-threshold",
        type=float,
        default=0.075,
        help="Mask threshold t for abs(sdf) < t. Default: 0.025",
    )
    p.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for PCA computation (torch). Default: cpu",
    )
    p.add_argument(
        "--max-voxels-per-file",
        type=int,
        default=None,
        help="Optional: randomly subsample up to this many (selected) voxels per file for PCA fitting "
             "(useful if volumes are huge). PCA is fit on the subsample.",
    )
    p.add_argument(
        "--norm",
        default="zscore",
        choices=["zscore", "minmax"],
        help="How to map PCA components to visible [0,1] range. Default: zscore",
    )
    p.add_argument(
        "--zscore-clip",
        type=float,
        default=3.,
        help="For zscore normalization: clamp to [-clip, +clip] before mapping to [0,1]. Default: 2.5",
    )
    p.add_argument(
        "--outdir",
        default="pca_slices_out",
        help="Output directory. Default: pca_slices_out",
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Saved image DPI. Default: 150",
    )
    p.add_argument(
        "--pca-k-start",
        type=int,
        default=0,
        help="start pf pca dims for vis",
    )
    p.add_argument(
        "--mask_with_sdf",
        action="store_true",
        default=False,
        help="If set, mask with SDF.",
    )
    return p.parse_args()


def _pick_feat_tensor(obj, tensor_key=None):
    """Return tensor shaped (1,C,D,H,W)."""
    if torch.is_tensor(obj):
        t = obj
        if t.ndim != 5 or t.shape[0] != 1:
            raise ValueError(f"Expected feature tensor shape (1,C,D,H,W), got {tuple(t.shape)}")
        return t

    if isinstance(obj, dict):
        if tensor_key is not None:
            if tensor_key not in obj:
                raise KeyError(f"Feature key '{tensor_key}' not found. Keys: {list(obj.keys())}")
            t = obj[tensor_key]
            if not torch.is_tensor(t):
                raise ValueError(f"Feature obj['{tensor_key}'] is not a tensor (type={type(t)})")
            if t.ndim != 5 or t.shape[0] != 1:
                raise ValueError(f"Expected feature tensor shape (1,C,D,H,W) at key '{tensor_key}', got {tuple(t.shape)}")
            return t

        for _, v in obj.items():
            if torch.is_tensor(v) and v.ndim == 5 and v.shape[0] == 1:
                return v
        raise ValueError(
            "Feature .pth is a dict but no tensor of shape (1,C,D,H,W) was found. "
            "Use --feat-tensor-key."
        )

    raise ValueError(f"Unsupported feature .pth content type: {type(obj)}")


def _pick_sdf_tensor(obj, tensor_key=None):
    """Return tensor shaped (1,SD,SH,SW,1)."""
    if torch.is_tensor(obj):
        t = obj
        if t.ndim != 5 or t.shape[0] != 1 or t.shape[-1] != 1:
            raise ValueError(f"Expected SDF tensor shape (1,SD,SH,SW,1), got {tuple(t.shape)}")
        return t

    if isinstance(obj, dict):
        if tensor_key is not None:
            if tensor_key not in obj:
                raise KeyError(f"SDF key '{tensor_key}' not found. Keys: {list(obj.keys())}")
            t = obj[tensor_key]
            if not torch.is_tensor(t):
                raise ValueError(f"SDF obj['{tensor_key}'] is not a tensor (type={type(t)})")
            if t.ndim != 5 or t.shape[0] != 1 or t.shape[-1] != 1:
                raise ValueError(f"Expected SDF tensor shape (1,SD,SH,SW,1) at key '{tensor_key}', got {tuple(t.shape)}")
            return t

        for _, v in obj.items():
            if torch.is_tensor(v) and v.ndim == 5 and v.shape[0] == 1 and v.shape[-1] == 1:
                return v
        raise ValueError(
            "SDF .pth is a dict but no tensor of shape (1,SD,SH,SW,1) was found. "
            "Use --sdf-tensor-key."
        )

    raise ValueError(f"Unsupported SDF .pth content type: {type(obj)}")


def fit_pca_torch(X: torch.Tensor, k: tuple = (0,3)):
    """
    X: (M, C) float32
    Returns:
      mean: (C,)
      V: (C, k) principal directions (columns)
    """
    print(X.shape)
    mean = X.mean(dim=0, keepdim=True)
    # std = X.std(dim=0, keepdim=True)
    
    Xc = (X - mean) #/ std
    _, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    svals = S.cpu().numpy()
    var = svals**2
    ratio = var / var.sum()

    print("Singular values:", svals[:10])
    print("Explained variance ratio:", ratio[:10])
    V = Vh.transpose(0, 1)[:, k[0]:k[1]]
    return mean.squeeze(0), V


def normalize_colors(colors: np.ndarray, mode: str, zclip: float):
    """colors: (N,3) -> [0,1]"""
    if mode == "minmax":
        cmin = colors.min(axis=0, keepdims=True)
        cmax = colors.max(axis=0, keepdims=True)
        denom = np.maximum(cmax - cmin, 1e-8)
        return np.clip((colors - cmin) / denom, 0.0, 1.0)

    mu = colors.mean(axis=0, keepdims=True)
    sigma = np.maximum(colors.std(axis=0, keepdims=True), 1e-8)
    z = (colors - mu) / sigma
    z = np.clip(z, -zclip, zclip)
    out = (z + zclip) / (2.0 * zclip)
    return np.clip(out, 0.0, 1.0)


def save_slices(rgb_grid: np.ndarray, out_prefix: Path, dpi: int, sdf_grid: np.ndarray = None):
    """
    rgb_grid: (D,H,W,3) in [0,1]
    Saves central slices:
      - XY @ mid Z
      - XZ @ mid Y (vertical=z)
      - YZ @ mid X (vertical=z)
    """
    D, H, W, _ = rgb_grid.shape
    z = D // 2
    y = H // 2
    x = W // 2

    xy = rgb_grid[z, :, :, :]
    xz = rgb_grid[:, y, :, :]
    yz = rgb_grid[:, :, x, :]

    xy_coords = xz_coords = yz_coords = None
    if sdf_grid is not None:
        SD, SH, SW = sdf_grid.shape
        sz = int(np.clip(np.round(((z + 0.5) * SD / D) - 0.5), 0, SD - 1))
        sy = int(np.clip(np.round(((y + 0.5) * SH / H) - 0.5), 0, SH - 1))
        sx = int(np.clip(np.round(((x + 0.5) * SW / W) - 0.5), 0, SW - 1))

        # sdf_xy = sdf_grid[sz, :, :]
        # sdf_xz = sdf_grid[:, sy, :]
        # sdf_yz = sdf_grid[:, :, sx]
        
        sdf_xy = sdf_grid.min(axis=0)
        sdf_xz = sdf_grid.min(axis=1)
        sdf_yz = sdf_grid.min(axis=2)

        # Keep original SDF resolution and align contour coordinates to low-res RGB axes.
        xy_coords = (
            (np.arange(SW, dtype=np.float32) + 0.5) * (W / SW) - 0.5,
            (np.arange(SH, dtype=np.float32) + 0.5) * (H / SH) - 0.5,
        )
        xz_coords = (
            (np.arange(SW, dtype=np.float32) + 0.5) * (W / SW) - 0.5,
            (np.arange(SD, dtype=np.float32) + 0.5) * (D / SD) - 0.5,
        )
        yz_coords = (
            (np.arange(SH, dtype=np.float32) + 0.5) * (H / SH) - 0.5,
            (np.arange(SD, dtype=np.float32) + 0.5) * (D / SD) - 0.5,
        )
        print("vals", sdf_yz.min(), sdf_yz.max(), sdf_xy.min(), sdf_xy.max(), sdf_xz.min(), sdf_xz.max())
    else:
        print(" sdf is none")
        sdf_xy = sdf_xz = sdf_yz = None

    slices = [
        (xy, sdf_xy, xy_coords, out_prefix.with_name(out_prefix.name + "_xy_zmid.png"), "XY @ mid Z"),
        (xz, sdf_xz, xz_coords, out_prefix.with_name(out_prefix.name + "_xz_ymid.png"), "XZ @ mid Y (vertical=z)"),
        (yz, sdf_yz, yz_coords, out_prefix.with_name(out_prefix.name + "_yz_xmid.png"), "YZ @ mid X (vertical=z)"),
    ]


    for arr, sdf_slice, sdf_coords, path, title in slices:
        plt.figure()
        plt.imshow(arr)
        if sdf_slice is not None:
            smin = float(sdf_slice.min())
            smax = float(sdf_slice.max())
            levels = [lv for lv in (0.0, 0.0125) if smin <= lv <= smax]
            if levels:
                if sdf_coords is None:
                    plt.contour(
                        sdf_slice,
                        levels=levels,
                        colors=["black"] * len(levels),
                        linewidths=0.8,
                        origin="upper",
                    )
                else:
                    sx, sy = sdf_coords
                    plt.contour(
                        sx,
                        sy,
                        sdf_slice,
                        levels=levels,
                        colors=["black"] * len(levels),
                        linewidths=0.8,
                        origin="upper",
                    )
        plt.axis("off")
        # plt.title(title)
        plt.tight_layout(pad=0)
        plt.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0)
        plt.close()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    use_sdf_as_mask = args.mask_with_sdf
    use_sdf_as_overlay = (not use_sdf_as_mask) and bool(args.sdf_files)
    if (use_sdf_as_mask or use_sdf_as_overlay) and len(args.sdf_files) != len(args.feat_files):
        raise ValueError(
            f"--sdf-files length must match feat_files length. "
            f"Got {len(args.sdf_files)} vs {len(args.feat_files)}."
        )

    # Load tensors, upsample (if needed), build flats and masks
    flats_all = []      # list of (N,C) at final resolution (feat or sdf)
    masks_all = []      # list of (N,) bool; True = selected (inside abs(sdf)<t). If no SDF, all True.
    shapes_all = []     # list of (D,H,W) at final resolution
    Cs = []
    sdfs_all = []
    sdf_slices_all = []

    for i, feat_fp in enumerate(args.feat_files):
        feat_obj = torch.load(feat_fp, map_location="cpu")
        feat = _pick_feat_tensor(feat_obj, tensor_key=args.feat_tensor_key).contiguous()  # (1,C,D,H,W)
        print(feat.shape)
        if feat.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
            feat = feat.float()
        feat = feat.to(torch.float32)

        _, C, D, H, W = feat.shape
        Cs.append(C)
        

        if use_sdf_as_mask:
            sdf_fp = args.sdf_files[i]
            sdf_obj = torch.load(sdf_fp, map_location="cpu")
            sdf = _pick_sdf_tensor(sdf_obj, tensor_key=args.sdf_tensor_key).contiguous()  # (1,SD,SH,SW,1)
            if sdf.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                sdf = sdf.float()
            sdf = sdf.to(torch.float32)
            
            # sdf = sdf - 0.0125 # hacky bias

            SD, SH, SW = int(sdf.shape[1]), int(sdf.shape[2]), int(sdf.shape[3])

            # Upsample features to (SD,SH,SW) using nearest
            feat_up = F.interpolate(feat, size=(SD, SH, SW), mode="nearest")  # (1,C,SD,SH,SW)

            # Mask: abs(sdf) < t  (sdf is (1,SD,SH,SW,1))
            sdf_vol = sdf[0, :, :, :, 0]  # (SD,SH,SW)
            mask = (sdf_vol.abs() < float(args.sdf_threshold))  # (SD,SH,SW) bool

            # Flatten
            flat = feat_up[0].permute(1, 2, 3, 0).reshape(-1, C).contiguous()   # (N,C)
            mask_flat = mask.reshape(-1).contiguous()                            # (N,)

            sdfs_all.append(sdf)
            sdf_slices_all.append(None)
            flats_all.append(flat)
            masks_all.append(mask_flat)
            shapes_all.append((SD, SH, SW))
        else:
            # No SDF: keep original resolution, mask all True
            flat = feat[0].permute(1, 2, 3, 0).reshape(-1, C).contiguous()
            mask_flat = torch.ones(flat.shape[0], dtype=torch.bool)
            flats_all.append(flat)
            masks_all.append(mask_flat)
            shapes_all.append((D, H, W))
            if use_sdf_as_overlay:
                sdf_fp = args.sdf_files[i]
                sdf_obj = torch.load(sdf_fp, map_location="cpu")
                sdf = _pick_sdf_tensor(sdf_obj, tensor_key=args.sdf_tensor_key).contiguous()  # (1,SD,SH,SW,1)
                if sdf.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                    sdf = sdf.float()
                sdf = sdf.to(torch.float32)
                sdf_slices_all.append(sdf[0, :, :, :, 0].contiguous())
            else:
                sdf_slices_all.append(None)

    if len(set(Cs)) != 1:
        raise ValueError(f"All feature files must have the same C. Got: {Cs}")
    C = Cs[0]

    # Build PCA fitting set from ONLY selected voxels
    fit_chunks = []
    g = torch.Generator().manual_seed(0)
    for flat, mask in zip(flats_all, masks_all):
        sel = flat[mask]
        if sel.numel() == 0:
            # no selected voxels in this file; skip for fitting
            continue
        if args.max_voxels_per_file is not None and sel.shape[0] > args.max_voxels_per_file:
            idx = torch.randperm(sel.shape[0], generator=g)[: args.max_voxels_per_file]
            sel = sel[idx]
        fit_chunks.append(sel)

    if len(fit_chunks) == 0:
        raise RuntimeError(
            "No voxels selected for PCA fitting (mask was empty for all inputs). "
            "Try increasing --sdf-threshold."
        )

    X_fit = torch.cat(fit_chunks, dim=0)  # (M,C)

    # Fit PCA on selected features
    device = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    X_fit = X_fit.to(device=device, dtype=torch.float32)
    mean, V = fit_pca_torch(X_fit, k=(args.pca_k_start, args.pca_k_start+3))
    mean = mean.to("cpu")
    V = V.to("cpu")

    # Transform each file (ALL voxels), normalize colors, then whiten masked-out voxels, save slices
    rgb_grids_all = []
    for i, (flat, mask, (D, H, W)) in enumerate(zip(flats_all, masks_all, shapes_all)):
        pcs = (flat.to(torch.float32) - mean) @ V  # (N,3)
        pcs_np = pcs.numpy()

        rgb = normalize_colors(pcs_np, mode=args.norm, zclip=args.zscore_clip)  # (N,3) in [0,1]

        # Set voxels that were NOT selected to white
        # (mask True = selected; mask False = outside -> white)
        mask_np = mask.numpy()
        rgb[~mask_np] = 1.0

        rgb_grid = rgb.reshape(D, H, W, 3)
        
        rgb_grids_all.append(rgb_grid)
        
    for i, (feat_fp, rgb_grid, sdf_grid) in enumerate(zip(args.feat_files, rgb_grids_all, sdf_slices_all)):
        stem = Path(feat_fp).parent.stem
        out_prefix = outdir / stem
        save_slices(
            rgb_grid,
            out_prefix=out_prefix,
            dpi=args.dpi,
            sdf_grid=None if sdf_grid is None else sdf_grid.numpy(),
        )
        
    
    for i, (feat_fp, rgb_grid, sdf) in enumerate(zip(args.feat_files, rgb_grids_all, sdfs_all)):
        stem = Path(feat_fp).parent.stem
        out_prefix = outdir / stem
        
        extract_mesh_from_tsdf_grid(sdf[0], rgb_grid, out_path=str(out_prefix)+"_pca_mesh.ply")

    print(f"Done. Wrote slice images to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
