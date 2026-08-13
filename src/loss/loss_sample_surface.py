import timeit
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import copy, deepcopy

from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.encoder.vggt.utils.rotation import mat_to_quat
from src.utils.point import get_normal_map

from src.model.utils import print_shape
from src.utils.sdf_grid import world_to_grid_coords, grid_sample_5d
from src.model.sdf_nvblox_wrapper import TDFWrapper, plot_udf_slice, extract_mesh_from_tsdf_grid, calc_somewhat_robust_sdf_from_mesh, ESDF_UNKNOWN_DISTANCE
import open3d
from typing import Literal, Optional, Protocol, runtime_checkable, Any, Tuple
    
def huber_loss(x, y, delta=1.0):
    """Calculate element-wise Huber loss between x and y"""
    diff = x - y
    abs_diff = diff.abs()
    flag = (abs_diff <= delta).to(diff.dtype)
    return flag * 0.5 * diff**2 + (1 - flag) * delta * (abs_diff - 0.5 * delta)


class SampleSurfaceLoss(nn.Module):
    def __init__(self):
        super().__init__()
        

    def forward(self, meshes, occupancy, pred_df, query_3d_vox, bbox, loss_eikonal, tdf_impl, voxel_sizes, align_corners=False, gt_colors=None):
        b, d, h, w, c = query_3d_vox.shape
        # Occupancy can be [B,D,H,W] or [B,D,H,W,1]; reduce to [B,D,H,W].
        occ = occupancy[..., 0] if occupancy.ndim == 5 else occupancy
        # We supervise only the SDF channel.
        pred_df_vol = pred_df[..., :1].permute(0, 4, 1, 2, 3)

        # Normalize eikonal tensor to [B,1,D,H,W] so it can be sampled with grid_sample_5d.
        if loss_eikonal.ndim == 4:
            loss_eikonal_vol = loss_eikonal.unsqueeze(1)
        elif loss_eikonal.ndim == 5 and loss_eikonal.shape[1] == 1:
            loss_eikonal_vol = loss_eikonal
        else:
            loss_eikonal_vol = loss_eikonal.permute(0, 4, 1, 2, 3)

        # Pack eikonal + pred sdf together to sample both in one grid_sample call.
        sample_vol = torch.cat([loss_eikonal_vol, pred_df_vol], dim=1)
        unknown_distance = pred_df.new_tensor(ESDF_UNKNOWN_DISTANCE)

        total_loss = pred_df.new_zeros(())
        total_count = pred_df.new_zeros(())

        for bidx in range(b):
            # Keep only points near predicted surface.
            surface_mask = occ[bidx] > 0.5
            if not torch.any(surface_mask):
                continue

            surface_pts = query_3d_vox[bidx][surface_mask].detach()
            # Jitter in world space with per-batch voxel size.
            std = voxel_sizes[bidx].reshape(-1)[0]
            jittered_pts = surface_pts + torch.randn_like(surface_pts) * std
            # Convert world points to normalized grid coordinates for volume sampling.
            coords = world_to_grid_coords(
                jittered_pts.unsqueeze(0), bbox[0][bidx:bidx + 1], bbox[1][bidx:bidx + 1]
            )

            # Sample eikonal and predicted sdf at jittered positions.
            sampled = grid_sample_5d(
                sample_vol[bidx:bidx + 1], coords, align_corners=align_corners
            )[0]
            sampled_eikonal = sampled[0]
            sampled_pred_df = sampled[1]
            # Build mesh-derived GT SDF at the same positions.
            sampled_gt_df = torch.as_tensor(
                calc_somewhat_robust_sdf_from_mesh(
                    meshes[bidx], jittered_pts.detach().cpu().numpy()
                ),
                device=sampled_pred_df.device,
                dtype=sampled_pred_df.dtype,
            )

            # Valid samples: eikonal-consistent and known predicted sdf.
            eikonal_valid_mask = sampled_eikonal < 2.0
            known_df_mask = sampled_pred_df.abs() < unknown_distance - 1.0
            valid_mask = known_df_mask & eikonal_valid_mask
            invalid_mask = known_df_mask & (~eikonal_valid_mask)

            # Signed supervision on stable regions.
            if torch.any(valid_mask):
                total_loss = total_loss + F.l1_loss(
                    sampled_pred_df[valid_mask],
                    sampled_gt_df[valid_mask],
                    reduction="sum",
                )
                total_count = total_count + valid_mask.sum().to(total_count.dtype)
            # Unsigned supervision on unstable regions.
            if torch.any(invalid_mask):
                total_loss = total_loss + F.l1_loss(
                    sampled_pred_df[invalid_mask].abs(),
                    sampled_gt_df[invalid_mask].abs(),
                    reduction="sum",
                )
                total_count = total_count + invalid_mask.sum().to(total_count.dtype)

        # Mean loss over all contributing sampled points.
        df_loss = total_loss / total_count.clamp_min(1.0)


        return df_loss
      
