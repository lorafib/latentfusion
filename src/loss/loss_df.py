import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.sdf_nvblox_wrapper import extract_mesh_from_tsdf_grid, ESDF_UNKNOWN_DISTANCE
from src.utils.sdf_grid import lattice_gradient


def eikonal_loss(grad):
    """Squared eikonal residual on the interior voxels.

    grad: [B,3,D,H,W] from `lattice_gradient` -> [B,D-2,H-2,W-2]
    """
    interior = grad[:, :, 1:-1, 1:-1, 1:-1]
    eikonal = torch.sqrt(torch.clamp_min(interior.pow(2).sum(dim=1), min=1e-8))
    # nan_to_num rather than an isnan().any() check: the check forces a device sync
    # every step and only fed a warning print.
    return torch.nan_to_num((eikonal - 1) ** 2)


def curvature_loss(grad, spacing):
    """Sum over components of the magnitude of that component's own gradient, squared."""
    curvature = None
    for i in range(grad.shape[1]):
        second = lattice_gradient(grad[:, i], spacing)[:, :, 1:-1, 1:-1, 1:-1]
        c = torch.sqrt(torch.clamp_min(second.pow(2).sum(dim=1), min=1e-8))
        curvature = c if curvature is None else curvature + c
    curvature = torch.nan_to_num(curvature)
    return curvature ** 2


def _interior_to_full(interior, d, h, w):
    """Pad an interior-only volume [B,D-2,H-2,W-2] back to [B,D,H,W].

    `eikonal_loss` drops the boundary shell, but `loss_eik_gt_full` is consumed at full
    resolution (SampleSurfaceLoss concatenates it with the full-resolution SDF). Replicate
    padding keeps the rank and shape unconditional across `tdf_impl` branches.
    """
    if interior.shape[1:] == (d, h, w):
        return interior
    padded = F.pad(interior.unsqueeze(1), (1, 1, 1, 1, 1, 1), mode="replicate")
    return padded.squeeze(1)


class DFLoss(nn.Module):
    def __init__(self, gamma=0.6, curvature_weight=1.0, eikonal_weight=0.1, eikonal_dist2surf_threshold_vox=1.0, curvature_smooth_weight=0.000001):
        super().__init__()
        self.gamma = gamma
        self.step =0
        self.eikonal_weight = eikonal_weight
        self.curvature_weight = curvature_weight
        self.eikonal_dist2surf_threshold_vox = eikonal_dist2surf_threshold_vox
        self.curvature_smooth_weight = curvature_smooth_weight


    def forward(self, gt_df, pred_df, query_3d_vox, batched_views, tdf_impl, voxel_sizes):

        b, d, h, w, c = query_3d_vox.shape
        # lattice_gradient wants per-axis spacing [B,3]; the grid is cubic so the single
        # per-batch voxel size applies to all three axes.
        spacing = voxel_sizes.reshape(b, 1).expand(b, 3)

        with torch.no_grad():


            pseudo_gt_df_mask = torch.ones_like(gt_df)
            pseudo_gt_normal = lattice_gradient(gt_df.squeeze(-1), spacing)

            if tdf_impl == "nvblox":
                # mask unknown values
                pseudo_gt_df_mask[gt_df.abs() >= ESDF_UNKNOWN_DISTANCE - 1.0] = 0
                pseudo_gt_df_mask[pred_df.abs() >= ESDF_UNKNOWN_DISTANCE - 1.0] = 0


            loss_eik_gt_full = eikonal_loss(pseudo_gt_normal)
            loss_eik_gt_full_orig = loss_eik_gt_full.clone()
            if tdf_impl == "mesh":
                # let's find errrorneous sign flips in th gt by evaluating the eikonal term, if the sign is instable, the eikonal term should be an indicator
                loss_eik_gt_full = loss_eik_gt_full.unsqueeze(1) # add channel
                loss_eik_gt_full = torch.nn.functional.max_pool3d(loss_eik_gt_full, kernel_size=5)
                loss_eik_gt_full = torch.clamp(loss_eik_gt_full, max=10.) # WARNING scene scale dependent
                loss_eik_gt_full = F.interpolate(loss_eik_gt_full, size=(d,h,w), mode='trilinear', align_corners=False)

                loss_eik_gt_full = loss_eik_gt_full.permute(0,2,3,4,1) # channel to last dim
                pseudo_gt_df_mask[loss_eik_gt_full > 2.] = 0  # WARNING scene scale dependent
                loss_eik_gt_full = loss_eik_gt_full.squeeze(-1) # remove channel again
            else:
                loss_eik_gt_full = _interior_to_full(loss_eik_gt_full, d, h, w)

        valid_mask = pseudo_gt_df_mask > 0.5


        # loss functions l1(p_df, gt_df) + l2(p_df_derivative, gt_df_derivative): Yariv et al. https://arxiv.org/pdf/2312.09222
        valid_pred = pred_df[valid_mask]
        valid_gt = gt_df[valid_mask]
        loss_df = torch.nan_to_num(F.l1_loss(valid_pred, valid_gt, reduction='none')).mean()

        if (tdf_impl == "mesh") and torch.any(~valid_mask):
            # if we get the df from the mesh and find instable signs because of eikonal conditition violations, we resort to an unsigned loss

            invalid_pred = pred_df[~valid_mask]
            invalid_gt = gt_df[~valid_mask]
            loss_udf = torch.nan_to_num(F.l1_loss(invalid_pred.abs(), invalid_gt.abs(), reduction='none')).mean()
            loss_df = loss_df + loss_udf

        # debug nvlox
        if tdf_impl == "nvblox":
            valid_ratio = pseudo_gt_df_mask.mean()
            if loss_df.item() > 3.0 or valid_ratio < 0.015 or (self.step % 100 == 5 and pseudo_gt_df_mask.device == torch.device("cuda", 0)) : # catch high error cases and log
                with torch.no_grad():

                    for bidx in range(b):
                        extract_mesh_from_tsdf_grid(torch.cat([gt_df.detach()], dim=-1)[bidx],  out_path=f"err_meshes/{loss_df.item()}_gt_mesh_tsdfres_samplingres-{w}_{bidx}.ply")
                        extract_mesh_from_tsdf_grid(torch.cat([pred_df.detach()], dim=-1)[bidx],            out_path=f"err_meshes/{loss_df.item()}_pred_mesh_samplingres-{w}_{bidx}.ply")

        self.step +=1

        loss_eik, loss_curv_smooth, loss_curv_reco, loss_eik_full = None, None, None, None
        pred_normal = None
        valid_mask = valid_mask.squeeze(-1)
        if self.curvature_weight or self.eikonal_weight > 0. or self.curvature_smooth_weight > 0.:
            pred_normal = lattice_gradient(pred_df.squeeze(-1), spacing)
            valid_mask = valid_mask & (pred_normal.abs() < 1.5).all(dim=1) # 1.5 is already bigger than 1!



        if self.eikonal_weight > 0.:
            loss_eik_full = eikonal_loss(pred_normal)
            loss_eik = self.eikonal_weight * loss_eik_full.mean()

        # TODO: apply curvature smoothness loss where gt is invalid but pred is valid
        if self.curvature_smooth_weight > 0.:
            loss_curv_smooth = self.curvature_smooth_weight * (curvature_loss(pred_normal, spacing)[(gt_df[:,1:-1,1:-1,1:-1].squeeze(-1).abs() > voxel_sizes*self.eikonal_dist2surf_threshold_vox)]).mean() # only appy if far away from surface

        if self.curvature_weight > 0.:

                # gradient reconstruction loss

            valid_mask = valid_mask & (pseudo_gt_normal.abs() < 1.5).all(dim=1) # 1.5 is already bigger than 1!

            # [B,3,D,H,W] -> [B,D,H,W,3] so the [B,D,H,W] mask indexes whole vectors.
            pred_normal = pred_normal.permute(0, 2, 3, 4, 1)
            pseudo_gt_normal = pseudo_gt_normal.permute(0, 2, 3, 4, 1)

            # NOTE, mismatch to paper, this should haven been the mean distance and not the mse!
            loss_curv_reco = torch.nan_to_num(F.mse_loss(pred_normal[valid_mask], pseudo_gt_normal[valid_mask], reduction='none')).mean()

        return loss_df, loss_curv_reco, loss_eik, loss_curv_smooth, gt_df, loss_eik_full, loss_eik_gt_full, loss_eik_gt_full_orig
