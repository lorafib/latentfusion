from dataclasses import dataclass
from pathlib import Path
import gc
import os
import random
from typing import Literal, Optional, Protocol, runtime_checkable, Any
import timeit
from copy import deepcopy
import open3d as o3d


import numpy as np
import torch
import torchvision
from einops import pack, rearrange, repeat
from jaxtyping import Float
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers.wandb import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from tabulate import tabulate
from torch import Tensor, nn, optim
import torch.nn.functional as F

from model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri

from ..loss import Loss
from ..loss.loss_lpips import LossLpips
from ..loss.loss_mse import LossMse
from ..loss.loss_huber import HuberLoss, extri_intri_to_pose_encoding
from ..loss.loss_df import DFLoss
from ..loss.loss_sample_surface import SampleSurfaceLoss
from ..loss.loss_ssim import ssim

from src.model.sdf_nvblox_wrapper import TDFWrapper, plot_udf_slice, extract_mesh_from_tsdf_grid, query_nblox_mapper, calc_somewhat_robust_sdf_from_mesh, pinned_numpy_rng, MeshOutput, ESDF_UNKNOWN_DISTANCE, NVBLOX_AVAILABLE, NVBLOX_REQUIRED_MSG
from src.utils.render import generate_path
from src.utils.point import get_normal_map
from src.write_report import ReportWriter
from src.visualization import renderer_offscreen as mesh_renderer
import trimesh 

from .utils import roe_scale_only, align_camera_extrinsics, ransac_style_pcd_alignment, calc_edge_map, calc_normals, _apply_similarity_transform

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim, abs_relative_difference, delta1_acc
from ..global_cfg import get_cfg
from ..misc.benchmarker import Benchmarker
from ..misc.cam_utils import update_pose, get_pnp_pose, rotation_6d_to_matrix
from ..misc.image_io import prep_image, save_image, save_video
from ..misc.LocalLogger import LOG_PATH, LocalLogger
from ..misc.nn_module_tools import convert_to_buffer
from ..misc.step_tracker import StepTracker
from ..misc.utils import inverse_normalize, vis_depth_map, confidence_map, get_overlap_tag
from ..visualization.annotation import add_label
from ..visualization.camera_trajectory.interpolation import (
    interpolate_extrinsics,
    interpolate_intrinsics,
)
from ..visualization.camera_trajectory.wobble import (
    generate_wobble,
    generate_wobble_transformation,
)
from ..visualization.color_map import apply_color_map_to_image
from ..visualization.layout import add_border, hcat, vcat
from .decoder.decoder import Decoder, DepthRenderingMode
from .encoder.encoder import Encoder, EncoderOutput
from .encoder.visualization.encoder_visualizer import EncoderVisualizer


try:  
    from encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map
except:
    from .encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map

@dataclass
class OptimizerCfg:
    lr: float
    warm_up_steps: int
    backbone_lr_multiplier: float


@dataclass
class TestCfg:
    output_path: Path
    align_pose: bool
    pose_align_steps: int
    rot_opt_lr: float
    trans_opt_lr: float
    eval_sdfs: bool
    write_sdfs: bool
    write_feats3d: bool
    poisson_reco_of_pcd: bool
    nvblox_enabled: bool = True


@dataclass
class TrainCfg:
    output_path: Path
    print_log_every_n_steps: int
    pose_loss_alpha: float = 1.0
    pose_loss_delta: float = 1.0
    cxt_depth_weight: float = 0.01
    weight_pose: float = 1.0
    weight_depth: float = 1.0
    weight_normal: float = 1.0
    supervise_via_nvs: bool = False
    df_loss: bool = False
    df_loss_from: Literal["depth_gt", "mesh_gt"] = "mesh_gt"
    df_loss_curvature_reco_weight: float = 0000000.0
    df_loss_eikonal_weight: float = 0.0
    df_loss_eikonal_dist2surf_threshold_vox: float = 1.0
    df_loss_curvature_smooth_weight: float = 0.0
    df_fusion_resolution: int = 196
    surface_loss: Literal["none", "depth_gt", "mesh_gt"] = "none"
    surface_loss_weight: float = 1.0
    edge_filter_threshold_gt: float = -100.0
    edge_filter_threshold_vggtbb: float = 0.5


@runtime_checkable
class TrajectoryFn(Protocol):
    def __call__(
        self,
        t: Float[Tensor, " t"],
    ) -> tuple[
        Float[Tensor, "batch view 4 4"],  # extrinsics
        Float[Tensor, "batch view 3 3"],  # intrinsics
    ]:
        pass


class ModelWrapper(LightningModule):
    logger: Optional[WandbLogger]
    model: nn.Module
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        model: nn.Module,
        losses: list[Loss],
        step_tracker: StepTracker | None
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker

        # nvblox is optional. Decide here, once, rather than letting a run die at
        # its first validation: `write_sdfs` fuses a TSDF in validation_step, so
        # every train config would otherwise reach nvblox even when training
        # itself supervises from meshes.
        if self.test_cfg.nvblox_enabled and not NVBLOX_AVAILABLE:
            print(
                "WARNING: nvblox_torch is not installed - disabling "
                "test.nvblox_enabled. TSDF fusion outputs and the metrics derived "
                "from them are skipped; everything else runs unchanged. Build "
                "nvblox (see README.md) to enable them."
            )
            self.test_cfg.nvblox_enabled = False
        # Supervising the distance field from depth needs the fusion itself, so
        # there is nothing to fall back to.
        if self.train_cfg.df_loss and self.train_cfg.df_loss_from == "depth_gt" and not NVBLOX_AVAILABLE:
            raise ImportError(NVBLOX_REQUIRED_MSG)


        # Set up the model.
        self.encoder_visualizer = None
        self.model = model
        self.data_shim = get_data_shim(self.model.encoder)
        self.losses = nn.ModuleList(losses)
        
        self.loss_pose = HuberLoss(alpha=self.train_cfg.pose_loss_alpha, delta=self.train_cfg.pose_loss_delta)
        
        if self.train_cfg.df_loss:
            self.loss_df = DFLoss(
                eikonal_weight=self.train_cfg.df_loss_eikonal_weight,
                curvature_weight=self.train_cfg.df_loss_curvature_reco_weight,
                eikonal_dist2surf_threshold_vox=self.train_cfg.df_loss_eikonal_dist2surf_threshold_vox,
                curvature_smooth_weight=self.train_cfg.df_loss_curvature_smooth_weight,
            )
        if self.train_cfg.surface_loss != "none":
            self.loss_surface = SampleSurfaceLoss()
            
            

        # This is used for testing.
        self.benchmarker = Benchmarker()
        
    def on_train_epoch_start(self) -> None:
        print("set epoch")
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        if hasattr(self.trainer.datamodule.train_loader.dataset, "set_epoch"):
            self.trainer.datamodule.train_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.train_loader.sampler, "set_epoch"):
            self.trainer.datamodule.train_loader.sampler.set_epoch(self.current_epoch)

    def on_validation_epoch_start(self) -> None:
        print(f"Validation epoch start on rank {self.trainer.global_rank}")
        print("set epoch")
        # our custom dataset and sampler has to have epoch set by calling set_epoch
        if hasattr(self.trainer.datamodule.val_loader.dataset, "set_epoch"):
            self.trainer.datamodule.val_loader.dataset.set_epoch(self.current_epoch)
        if hasattr(self.trainer.datamodule.val_loader.sampler, "set_epoch"):
            self.trainer.datamodule.val_loader.sampler.set_epoch(self.current_epoch)
     
    def on_test_start(self) -> None:
        self.rp = ReportWriter(f"{self.train_cfg.output_path}/sdf_eval.xlsx")
        
                

        def merge_dicts(a, b):
            if isinstance(a, dict) and isinstance(b, dict):
                result = deepcopy(a)
                for k, v in b.items():
                    if k in result and isinstance(result[k], dict) and isinstance(v, dict):
                        result[k] = merge_dicts(result[k], v)
                    else:
                        result[k] = deepcopy(v)
                return result
            return deepcopy(b)
        
        def flatten_conf(conf):
            conf_dict = dict(conf)
            def f(c, d={}, flat_k=""):
                for k, v in c.items():
                    if isinstance(v, dict):
                        d = merge_dicts(d, f(v, d, flat_k+"."+k))
                    else:
                        flat_entry = {flat_k+"."+k: v}
                        d = merge_dicts(d, flat_entry)
                
                return d

            return f(conf_dict)
        
        self.rp.append_row_to_sheet("00_CONFIG", ["THESE ARE THE TEST PARAMS, NOT THE TRAIN PARAMS"])
        logger_experiment = getattr(self.trainer.logger, "experiment", None)
        logger_config = getattr(logger_experiment, "config", None)
        flat_conf = flatten_conf(logger_config if logger_config is not None else get_cfg())
        for k, v in flat_conf.items():
            v = str(v)
            self.rp.append_row_to_sheet("00_CONFIG", [k, v])
        
    def on_test_epoch_end(self) -> None:
        print("save report")
        self.rp.save_and_close()
     
     
    def training_step(self, batch, batch_idx):
        start_time  = timeit.default_timer()
        metric = {}
        total_loss = 0
        # combine batch from different dataloaders
        if isinstance(batch, list):
            batch_combined = None
            for batch_per_dl in batch:
                        
                if batch_combined is None:
                    batch_combined = batch_per_dl
                else:
                    for k in batch_combined.keys():
                        if isinstance(batch_combined[k], list):
                            batch_combined[k] += batch_per_dl[k]
                        elif isinstance(batch_combined[k], dict):
                            for kk in batch_combined[k].keys():
                                batch_combined[k][kk] = torch.cat([batch_combined[k][kk], batch_per_dl[k][kk]], dim=0)
                        else:
                            raise NotImplementedError
            batch = batch_combined
      
    
        b, v, c, h_img, w_img = batch["context"]["image"].shape
        device = batch["context"]["image"].device
        
        # Run the model.
        visualization_dump = None

        encoder_output, output = self.model(batch["context"]["image"], batch["target"]["image"], batch["context"]["valid_mask"], batch["target"]["valid_mask"], batch.get("bbox", None), self.global_step, visualization_dump=visualization_dump, near=batch["context"]["near"], far=batch["context"]["far"])
        scene, pred_pose_enc_list, depth_dict = encoder_output.scene, encoder_output.pred_pose_enc_list, encoder_output.depth_dict
        pred_context_pose = encoder_output.pred_context_pose
        infos = encoder_output.infos
        
        
        time = timeit.default_timer() - start_time
        metric["time/forward context"] = time
        print("time/forward  context", time)
        
        num_context_views = batch["context"]["image"].shape[1]
        using_index = torch.arange(num_context_views, device=device)
        batch["context"]["using_index"] = using_index
        
        num_target_views = batch["target"]["image"].shape[1]
        using_index = torch.arange(num_target_views, device=device)
        batch["target"]["using_index"] = using_index
        
        # forward pass of novel target views
        if self.train_cfg.supervise_via_nvs:
            
            # calculate scale in order to map the gt cam positions to the prediction scale
            scaled_tgt_extrinsics = batch["target"]["extrinsics"].clone()
            # if there is only one view, we don't want to scale as first view should ~0^3 anyways
            if num_context_views >= 2:
                pose_scale, scale_error = roe_scale_only(batch["context"]["extrinsics"][...,:3,3].clone(), pred_context_pose['extrinsic'][...,:3,3].clone())
                scaled_tgt_extrinsics[...,:3,3] = scaled_tgt_extrinsics[...,:3,3]*pose_scale.view(-1, 1, 1)         
                assert not torch.any(torch.isnan(scaled_tgt_extrinsics))
            
            
            output_target_views_using_gt_poses = self.model.decoder.forward(
                            scene,
                            scaled_tgt_extrinsics,
                            batch["target"]["intrinsics"],
                            batch["target"]["near"],
                            batch["target"]["far"],
                            (h_img, w_img),
                        )            
            
            
            time = timeit.default_timer() - start_time
            metric["time/forward target"] = time
            print("time/forward target", time)
            
            
            ################################
            ### target losses
            
            # per img /  depth map losses    
            with torch.amp.autocast('cuda', enabled=False):
                for loss_fn in self.losses:
                    if "depth_consis" in str(type(loss_fn)).lower(): continue # we only use color losses here!
                    loss = loss_fn.forward(output_target_views_using_gt_poses, batch["target"], scene, depth_dict, self.global_step, mode="target")
                    metric[f"loss/{loss_fn.name}_nvs"] = loss
                    total_loss = total_loss + loss
            

        target_gt = batch["context"]["image"]
        assert output.color.min() >= 0. and target_gt.min() >= 0., f"Min of target_gt {target_gt.min()} but color output is {output.color.min()}"
        # Compute metrics.
        psnr_probabilistic = compute_psnr(
            rearrange(target_gt, "b v c h w -> (b v) c h w"),
            rearrange(output.color, "b v c h w -> (b v) c h w"),
        )
        metric["train/psnr_probabilistic"] = psnr_probabilistic.mean()

        consis_absrel = abs_relative_difference(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'], "b v h w c -> (b v c) h w"),
            rearrange(batch["context"]["valid_mask"], "b v h w c -> (b v c) h w"),
        )
        metric["train/consis_absrel"] = consis_absrel.mean()

        consis_delta1 = delta1_acc(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            rearrange(batch["context"]["valid_mask"], "b v h w c -> (b v c) h w"),
        )
        metric["train/consis_delta1"] = consis_delta1.mean()
        
        #################################
        # Compute and log losses.
        
        
        with torch.amp.autocast('cuda', enabled=False):
            # per img losses 
            for loss_fn in self.losses:
                loss = loss_fn.forward(output, batch["context"], scene, depth_dict, self.global_step, mode="context")
                print(f"loss/{loss_fn.name}")
                metric[f"loss/{loss_fn.name}"] = loss
                total_loss = total_loss + loss



            if self.train_cfg.df_loss:
                gt_df = "dummy"
                pred_df = encoder_output.attrib_3d_dict["out_attribs_3d"][...,0:1]
                query_3d_vox = encoder_output.attrib_3d_dict["query_3d"]
                if self.train_cfg.df_loss_from == "depth_gt":
                    # create sdf from gt
                    # concat context and target inputs
                    depth_maps = torch.cat([batch["context"]["depth"], batch["target"]["depth"]], dim=1)
                    gt_images = torch.cat([batch["context"]["image"], batch["target"]["image"]], dim=1)
                    gt_extrinsics = torch.cat([batch["context"]["extrinsics"], batch["target"]["extrinsics"]], dim=1)
                    gt_intrinsics = torch.cat([batch["context"]["intrinsics"],batch["target"]["intrinsics"]], dim=1).clone()
                    
                    gt_edge_masked_depth, gt_edge_map = self.edge_filter_depth(depth_maps, edge_filter_threshold=self.train_cfg.edge_filter_threshold_gt)

                    gt_df = self.build_tsdf_from_rgbd(
                        gt_intrinsics,
                        gt_extrinsics,
                        gt_images,
                        gt_edge_masked_depth,
                        resolution=self.train_cfg.df_fusion_resolution,
                        bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs),
                        trunc_dm_threshold=batch["depth_range"][:,1]
                    )
                    
                    
                    pseudo_gt_df_vals = gt_df.query(query_3d_vox.flatten(1,3)).reshape(*query_3d_vox.shape[:4], -1)
                    df_infos = gt_df.get_query_infos(query_3d_vox.shape[1])  
                    
                    
                    assert torch.allclose(df_infos.query_vox_sizes, infos["df_infos"].query_vox_sizes), f"{df_infos.query_vox_sizes} != {infos['df_infos'].query_vox_sizes}"
                    
                elif self.train_cfg.df_loss_from == "mesh_gt":
                    assert "mesh" in batch
                    pseudo_gt_df_vals = []
                    for m, p in zip(batch["mesh"], query_3d_vox.flatten(1,3)):
                        
                        pseudo_gt_df_vals += [query_3d_vox.new_tensor(calc_somewhat_robust_sdf_from_mesh(m, p.detach().cpu().numpy()))]
                        
                    pseudo_gt_df_vals = torch.stack(pseudo_gt_df_vals, dim=0).view(*pred_df.shape)
                    df_infos = infos["df_infos"]
                    df_infos.impl = "mesh"
                else: assert False, " unkonw df loss from"
                del gt_df
                     
                loss_df, loss_curv_reco, loss_eik, loss_curv_smooth, gt_df_vals, loss_eik_full, loss_eik_gt_full, loss_eik_gt_full_orig = self.loss_df(pseudo_gt_df_vals, pred_df, query_3d_vox, batch["context"], df_infos.impl, df_infos.query_vox_sizes.view(b,1,1,1))
                metric["loss/df"] = loss_df
                total_loss = total_loss + loss_df
                if not loss_eik is None:
                    metric["loss/eikonal"] = loss_eik
                    total_loss = total_loss + loss_eik
                if not loss_curv_smooth is None:
                    metric["loss/curvature_smooth"] = loss_curv_smooth
                    total_loss = total_loss + loss_curv_smooth
                if not loss_curv_reco is None:
                    metric["loss/curvature_reco"] = loss_curv_reco
                    total_loss = total_loss + loss_curv_reco
                
                
                occ = None
                if "occupancy" in encoder_output.attrib_3d_dict:
                    occ = encoder_output.attrib_3d_dict["occupancy"]
                  
                    assert "mesh" in batch
                    pseudo_gt_df_vals_occ = []
                    for m, p in zip(batch["mesh"], query_3d_vox.flatten(1,3)):
                        
                        pseudo_gt_df_vals_occ += [query_3d_vox.new_tensor(calc_somewhat_robust_sdf_from_mesh(m, p.detach().cpu().numpy()))]
                        
                    pseudo_gt_df_vals_occ = torch.stack(pseudo_gt_df_vals_occ, dim=0).view(*pred_df.shape)
                    
                    gt_occ = (pseudo_gt_df_vals_occ.abs() < (df_infos.bbox_ranges[0,0].item()/32)).float()
                    
                    loss_occ = torch.mean((occ- gt_occ)**2)
                    print("occupancy loss", loss_occ)
                    metric["loss/occupany_mse"] = loss_occ
                    total_loss = total_loss + loss_occ

            
            
            if self.train_cfg.surface_loss != "none":
                if (occ is not None) and ("mesh" in batch):
                    loss_eik = loss_eik_gt_full if self.train_cfg.df_loss_from == "mesh_gt" else torch.full_like(pred_df[..., :1], float("inf"))
                    loss_surface = self.loss_surface(
                        batch["mesh"],
                        occ,
                        pred_df,
                        query_3d_vox,
                        (infos["df_infos"].bbox_mins, infos["df_infos"].bbox_maxs),
                        loss_eik,
                        df_infos.impl,
                        df_infos.query_vox_sizes.view(b, 1, 1, 1),
                    )
                    total_loss = total_loss + self.train_cfg.surface_loss_weight*loss_surface
                    print("surface loss", loss_surface)
                    metric["loss/surface"] = loss_surface

        print(f"total_loss: {total_loss.item()}")
            

        metric["loss/total"] = total_loss

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            print(
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"loss = {total_loss.item():.6f}; "
            )
            
        metric["info/global_step"] = self.global_step  # hack for ckpt monitor
        
        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)
        
        del batch
        if self.global_step % 50 == 0:
            gc.collect()
            torch.cuda.empty_cache()

        time = timeit.default_timer() - start_time
        metric["time/training step"] = time
        print("time/training step", time)
        self.log_dict(metric)
        return total_loss
    
    def on_after_backward(self):
        total_norm = 0.0
        counter = 0
        for p in self.parameters():
            if p.grad is not None:
                param_norm = p.grad.detach().data.norm(2)
                total_norm += param_norm.item() ** 2
                counter += 1
        total_norm = (total_norm / counter) ** 0.5
        self.log("loss/grad_norm", total_norm)

    def record_tdf_mapper_memory(self, tag: str, tdf_wrapper: TDFWrapper) -> None:
        self.benchmarker.record_resource(tag, getattr(tdf_wrapper, "mappers_memory", None))
        
    @torch.no_grad
    def test_step(self, batch, batch_idx):
        # seems to be broken if called with multi gpu        
        from ..loss.chamfer.fscore import fscore 
        from ..loss.chamfer.chamfer3D import dist_chamfer_3D
        from ..loss.earth_mover_dist.earth_mover_distance import earth_mover_distance
        
        self.benchmarker.record_allocated_memory("test_step/start")
        
        b, vtgt, _, h_img, w_img = batch["target"]["image"].shape
        _, vctx, _, _, _ = batch["context"]["image"].shape
        device = batch["target"]["image"].device
        assert b == 1
        bidx = 0
        write_meshes_every = 1
        if batch_idx % 1 == 0:
            
            print(f"Test step {batch_idx:0>6}.")
            print(batch['scene'])
        

        self.model.eval()
        with self.benchmarker.time("forward"):
            encoder_output, output = self.model(batch["context"]["image"], batch["target"]["image"], batch["context"]["valid_mask"], batch["target"]["valid_mask"], batch.get("bbox", None), self.global_step, visualization_dump=None, near=batch["context"]["near"], far=batch["context"]["far"])
        self.benchmarker.record_allocated_memory("test_step/after_forward")
        scene, pred_pose_enc_list, depth_dict = encoder_output.scene, encoder_output.pred_pose_enc_list, encoder_output.depth_dict
        pred_context_pose = encoder_output.pred_context_pose
        infos = encoder_output.infos
        for tag, value in encoder_output.attrib_3d_dict.items():
            if isinstance(value, TDFWrapper):
                self.record_tdf_mapper_memory(tag, value)
        
        num_context_views = pred_context_pose['extrinsic'].shape[1]
        num_target_views = batch["target"]["extrinsics"].shape[1]
        
        outputs = {}
            
            
        if self.test_cfg.align_pose and self.test_cfg.nvblox_enabled:
            print("ALIGN POSE")
            if torch.any(depth_dict['depth'].max().isnan()): 
                return
            def align_vggtbb_to_gt_space(depth_dict, pred_context_pose, gt_mesh, gt_extr):
                v_ctxt = depth_dict['depth'].shape[1]
                # -----------------------------------------------------------------
                # create sdf from vggt backbone
                pred_edge_masked_depth, pred_edge_map = self.edge_filter_depth(depth_dict['depth'].squeeze(-1), edge_filter_threshold=self.train_cfg.edge_filter_threshold_vggtbb)
                pred_edge_masked_depth  = torch.where(batch["context"]["valid_mask"].squeeze(-1), pred_edge_masked_depth, torch.zeros_like(pred_edge_map))
                vggtbb_sdf = self.build_tsdf_from_rgbd(pred_context_pose['intrinsic'], 
                    pred_context_pose['extrinsic'], 
                    batch["context"]["image"], 
                    pred_edge_masked_depth, 
                    resolution=self.train_cfg.df_fusion_resolution*0.5, 
                    bbox=None, # bbox will be calced from fused depth (infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs), 
                    trunc_dm_threshold=batch["depth_range"][:,1]
                )
                self.record_tdf_mapper_memory("align_vggtbb_sdf", vggtbb_sdf)
                
                aligned_extrinsics = pred_context_pose['extrinsic'].clone()
                aligned_depth =  depth_dict['depth'].clone()
                aligned_meshes = deepcopy(vggtbb_sdf.meshes)
                aligned_meshes_icp = deepcopy(vggtbb_sdf.meshes)
                for bi in range(b):
                    
                    with torch.amp.autocast("cuda", enabled=False):
                        vggt_vertices = aligned_depth.new_tensor(np.asarray(vggtbb_sdf.meshes[bi].vertices)).to(dtype=torch.float32).unsqueeze(0)
                        gt_vertices = aligned_depth.new_tensor(gt_mesh[bi].vertices).to(dtype=torch.float32).unsqueeze(0)

                        gt_extr_c2w = batch["context"]["extrinsics"][bi,None].clone().to(torch.float32)  # (1, v_ctxt, 4, 4)
                        gt_campos   = gt_extr_c2w[..., :3, 3].clone().to(torch.float32)         # (1, v_ctxt, 3)

                        pred_campos = pred_context_pose['extrinsic'][bi,None,:,:3,3].clone().to(torch.float32)
                        s = pred_campos.new_ones(1,1)
                        R = torch.eye(3,3,device=device)[None, ...]
                        T = s.new_zeros(1,3)
                        if v_ctxt >= 3: # we cannot estimate 7 degrees of ffreedom from less than 3 points
                            R, T, s = ransac_style_pcd_alignment(pred_campos, gt_campos, estimate_scale=True)
                        elif v_ctxt == 2:
                            pose_scale, scale_error = roe_scale_only(pred_campos, gt_campos)
                
                            s = pose_scale
                            R = torch.eye(3,3,device=device)[None, ...]
                            T = s.new_zeros(1,3)
                        
                        invalid_alignement = (s.item() < 1e-3) or torch.any(s.isnan()) or torch.any(s.isinf()) or torch.any(R.isnan())  or torch.any(R.isinf()) or torch.any(T.isnan())  or torch.any(T.isinf())
                        if (v_ctxt == 1) or invalid_alignement:
                            stride = 8
                            mask = ((depth_dict['depth'][bi,0,None,::stride, ::stride, 0] > 0 ) & (batch["context"]["depth"][bi,0,None,::stride, ::stride] > 0)).reshape(1,-1)
                            pose_scale, scale_error = roe_scale_only(depth_dict['depth'][bi,0,None,::stride, ::stride].reshape(1,-1,1).repeat(1,1,3), batch["context"]["depth"][bi,0,None,::stride, ::stride].reshape(1,-1,1).repeat(1,1,3), mask=mask)
                
                            s = pose_scale
                            R = torch.eye(3,3,device=device)[None, ...]
                            T = s.new_zeros(1,3)
                                                    

                        invalid_alignement = (s.item() < 1e-3) or torch.any(s.isnan()) or torch.any(s.isinf()) or torch.any(R.isnan())  or torch.any(R.isinf()) or torch.any(T.isnan())  or torch.any(T.isinf())
                        if invalid_alignement:
                            print("WARNING: ALIGNEMENT FAILED!!")
                            s = torch.ones_like(s)
                            R = torch.eye(3,3,device=device)[None, ...]
                            T = s.new_zeros(1,3)
                                                    

                        R_row = R[0]                 # from corresponding_points_alignment, (3,3)
                        R_col = R_row.transpose(0, 1)
                        T0 = T[0].reshape(3)
                        s0 = s[0].reshape(())

                        # apply to c2w extrinsics in column-vector sense: T' = S @ T
                        aligned_extrinsics[bi, :, :3, :3] = R_col @ aligned_extrinsics[bi, :, :3, :3]
                        aligned_extrinsics[bi, :, :3, 3]  = s0 * (R_col @ aligned_extrinsics[bi, :, :3, 3].T).T + T0

                    aligned_depth[bi] = aligned_depth[bi]*s.squeeze()
                    vggt_vertices_in_gt = _apply_similarity_transform(vggt_vertices, R, T, s).squeeze(0)
                    aligned_meshes[bi].vertices =  o3d.utility.Vector3dVector(vggt_vertices_in_gt.cpu().numpy())

                return aligned_depth,aligned_extrinsics, aligned_meshes, aligned_meshes_icp, (R,T,s)
                
            print("pred poses NAN", torch.any(pred_context_pose['extrinsic'].isnan()))   
            depth_dict['depth'], pred_context_pose['extrinsic'], aligned_meshes, aligned_meshes_icp, (R,T,s)    = align_vggtbb_to_gt_space(depth_dict, pred_context_pose, batch["mesh"], batch["context"]["extrinsics"])
            print("pred poses NAN", torch.any(pred_context_pose['extrinsic'].isnan()))  
            print(str(self.test_cfg.output_path/"alignmeshdebug.ply"))
            o3d.io.write_triangle_mesh(str(self.test_cfg.output_path/"alignmeshdebug.ply"), aligned_meshes[bidx])
            print(str(self.test_cfg.output_path/"alignmeshdebug_icp.ply"))
            o3d.io.write_triangle_mesh(str(self.test_cfg.output_path/"alignmeshdebug_icp.ply"), aligned_meshes_icp[bidx])

            
        
        # per img
        
        valid_mask = batch["context"]["valid_mask"]

        rgb_pred_unmasked = output.color[0].float()
        rgb_pred = rgb_pred_unmasked*valid_mask[0].permute(0,3,1,2).float()
            
        rgb_gt = batch["context"]["image"][0].float()*valid_mask[0].permute(0,3,1,2).float()
        psnr = compute_psnr(rgb_gt, rgb_pred).mean()
        
        self.benchmarker.record_resource("psnr", psnr.item())
        self.log(f"val/psnr", psnr)
        lpips = compute_lpips(rgb_gt, rgb_pred).mean()
        self.log(f"val/lpips", lpips)
        self.benchmarker.record_resource("lpips", lpips.item())
        ssim = compute_ssim(rgb_gt, rgb_pred).mean()
        self.log(f"val/ssim", ssim)
        self.benchmarker.record_resource("ssim", ssim.item())
        
        
        depth = batch["context"]["depth"][0].squeeze(-1)
        diff_map = torch.abs(output.depth - depth)
        
        colored_diff_map, _, _ = vis_depth_map(diff_map[0], near_lin=torch.tensor(1e-4, device=diff_map.device), far_lin=torch.tensor(1.0, device=diff_map.device))
        
        vis_depth, near_lin, far_lin = vis_depth_map(depth*valid_mask[0,...,0].float(), batch["context"]["near"][0,0], batch["context"]["far"][0,0])
        
        vis_depth_pred, _, _ = vis_depth_map(output.depth[0], batch["context"]["near"][0,0], batch["context"]["far"][0,0])
        
        
        render_normal = (get_normal_map(output.depth.flatten(0, 1), batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.
        normal = (get_normal_map(depth, batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.

        alpha_pred = output.alpha[0].float().unsqueeze(1).repeat(1,3,1,1)
        
        self.log("val/consis_mse", diff_map[valid_mask.squeeze(-1)].mean())
            
        comparison = hcat(
            add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
            add_label(vcat(*rgb_pred_unmasked), "Target (Prediction)"),
            add_label(vcat(*alpha_pred), "Target (Prediction)"),
            add_label(vcat(*render_normal), "Normal (Prediction)"),
            add_label(vcat(*normal), "Normal (Ground Truth)"),
            add_label(vcat(*vis_depth_pred), "Depth (Prediction)"),
            add_label(vcat(*vis_depth), "Depth (Ground Truth)"),
            add_label(vcat(*colored_diff_map), "Diff Map"), 
        )

        comparison = torch.nn.functional.interpolate(
            comparison.unsqueeze(0), 
            scale_factor=0.5, 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        
        self.logger.log_image(
            "comparison context",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )
        
        
        if self.test_cfg.write_feats3d:
            test_feats3d_path = self.train_cfg.output_path/ "test_feats3d" / f"{batch['scene'][0]}"
            test_feats3d_path.mkdir(exist_ok=True, parents=True)
            torch.save(encoder_output.attrib_3d_dict["feats_3d"], test_feats3d_path /"feats3d.pth" )
            torch.save(encoder_output.attrib_3d_dict["out_attribs_3d"], test_feats3d_path /"pred_sdf.pth" )
        
        
                    
        test_mesh_path = self.train_cfg.output_path / "test_meshes" / f"{batch['scene'][0]}"
        test_mesh_path.mkdir(exist_ok=True, parents=True)
        test_ctxt_imgs_path = self.train_cfg.output_path / "input" / f"{batch['scene'][0]}"
        test_ctxt_imgs_path.mkdir(exist_ok=True, parents=True)
        
        torch.save(pred_context_pose['extrinsic'], test_ctxt_imgs_path/f'pred_poses.pth')
        torch.save([pred_context_pose['intrinsic'], h_img, w_img], test_ctxt_imgs_path/f'pred_intrins.pth')
        torch.save(batch["context"]['extrinsics'], test_ctxt_imgs_path/f'gt_poses.pth')
        torch.save([batch["context"]['intrinsics'], h_img, w_img], test_ctxt_imgs_path/f'gt_intrins.pth')
        
        for vi in range(vctx):

            image_filename = f"{test_ctxt_imgs_path}/{vi:04d}.png"
            rgb = batch["context"]["image"][bidx, vi].permute(1, 2, 0).cpu().numpy()
            alpha = batch["context"]["valid_mask"][bidx, vi].cpu().numpy()
            
            if rgb.max() < 10.:
                rgb = np.clip(rgb, 0, 1) * 255.0
            rgba = np.dstack((rgb, alpha * 255.0))  # Concatenate alpha channel
            img = save_image(rgba.astype(dtype=np.uint8), image_filename)
        
        
        df_infos = infos["df_infos"]
        query_3d_vox = encoder_output.attrib_3d_dict["query_3d"]
        pred_df = encoder_output.attrib_3d_dict["out_attribs_3d"][...,0:1]
        color_grid = None 
        if "color3d" in encoder_output.attrib_3d_dict:
            color_grid = encoder_output.attrib_3d_dict["color3d"]
            color_grid = color_grid.detach()[bidx]        
            
        b, d_vox, h_vox, w_vox, c = query_3d_vox.shape
        vox_size = df_infos.query_vox_sizes[0,0].item()
        bias_vox_factor = 0.5 
        bias = bias_vox_factor* vox_size * d_vox/64
        
        if self.test_cfg.poisson_reco_of_pcd: 
            
            with self.benchmarker.time("poisson"):
                bb_depth_maps = depth_dict['depth'].squeeze(-1)
                bb_intrinsics = pred_context_pose['intrinsic']
                bb_extrinsics = pred_context_pose['extrinsic']
                bb_images = batch["context"]["image"]
                
                bb_intrinsics_px = bb_intrinsics.clone()
                bb_intrinsics_px[:,:, 0] = bb_intrinsics_px[:,:, 0] * w_img
                bb_intrinsics_px[:,:, 1] = bb_intrinsics_px[:,:, 1] * h_img
                
                bb_points = batchify_unproject_depth_map_to_point_map(
                        bb_depth_maps, bb_extrinsics.inverse(), bb_intrinsics_px
                    )
                
                bb_normals = calc_normals(rearrange(bb_points, "b v h w c -> (b v) c h w"), fall_back=None)
                bb_normals = rearrange(bb_normals, "(b v) c h w -> b v h w c", b=b, v=vctx)
                
                bb_edge_masked_depth, bb_edge_map = self.edge_filter_depth(bb_depth_maps, edge_filter_threshold=0.8)
                bb_edge_masked_depth  = torch.where(batch["context"]["valid_mask"].squeeze(-1), bb_edge_masked_depth, torch.zeros_like(bb_edge_masked_depth))

                for bidxc in range(bb_points.shape[0]):
                    #remove invalids
                    valid_mask = bb_edge_masked_depth[bidxc] > 1e-4
                    pts = bb_points[bidxc][valid_mask].detach().float().cpu().numpy()
                    norms = bb_normals[bidxc][valid_mask].detach().float().cpu().numpy()
                    pts = np.ascontiguousarray(pts, dtype=np.float64)
                    norms = np.ascontiguousarray(norms, dtype=np.float64)

                    max_points = 1_000_000
                    num_points = pts.shape[0]
                    if num_points > max_points:
                        with pinned_numpy_rng():
                            sampled_idx = np.random.choice(num_points, size=max_points, replace=False)
                        pts = pts[sampled_idx]
                        norms = norms[sampled_idx]
                    print("num_points before poisson",  num_points)

                    pcd = o3d.geometry.PointCloud()
                    pcd.points = o3d.utility.Vector3dVector(pts)
                    pcd.normals = o3d.utility.Vector3dVector(norms)
                    # Do not call pcd.orient_normals_consistent_tangent_plane(): it never returns.
                                
                    print('run Poisson surface reconstruction')
                    try:
                        with o3d.utility.VerbosityContextManager(
                            o3d.utility.VerbosityLevel.Debug) as cm:
                            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                                pcd, width=vox_size, n_threads=1)
                            print("poisson done")
                            # Convert to trimesh, fix normals, convert back to open3d
                            mesh_trimesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles))

                            print("fix normals")
                            mesh_trimesh.fix_normals()
                            mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(mesh_trimesh.vertices), o3d.utility.Vector3iVector(mesh_trimesh.faces))
                            mesh.compute_vertex_normals()
                            if batch_idx % write_meshes_every == 0:
                                o3d.io.write_triangle_mesh(str(test_mesh_path/"poisson_vggtbb_0.ply"), mesh)
                        outputs["pts_0_poisson_vggtbb"] = MeshOutput(vertices=np.asarray(mesh.vertices), triangles=np.asarray(mesh.triangles))
                    except Exception as e:
                        print('Poisson FAILED')
                        print(e)
                        outputs["pts_0_poisson_vggtbb"] = MeshOutput(vertices=np.full_like(pts[:100], np.nan), triangles=None)

            self.benchmarker.record_allocated_memory("test_step/after_poisson")
                    
         

        # create sdf from gt
        if self.test_cfg.eval_sdfs:
            self.benchmarker.record_allocated_memory("test_step/eval_sdfs/start")
            chamLoss = dist_chamfer_3D.chamfer_3DDist()
            
            
            outputs["sdf_pred"] = pred_df             
            outputs["pts_0_pred"] = extract_mesh_from_tsdf_grid(pred_df.detach()[bidx],   
                                                                            color_grid=color_grid,  
                                                                            bbox=(df_infos.bbox_mins, df_infos.bbox_maxs), 
                                                                            out_path=(test_mesh_path/f"sdf_vals_pred-{w_vox}_0.ply") if batch_idx % write_meshes_every == 0 else None, 
                                                                            bias=0.)             
            outputs["pts_1_pred"] = extract_mesh_from_tsdf_grid(pred_df.detach()[bidx],     
                                                                            color_grid=color_grid,
                                                                            bbox=(df_infos.bbox_mins, df_infos.bbox_maxs), 
                                                                            out_path=(test_mesh_path/f"sdf_vals_pred-{w_vox}_1.ply") if batch_idx % write_meshes_every == 0 else None, 
                                                                            bias=bias)             

            
            # -----------------------------------------------------------------
            # sdf from mesh directly
            if "mesh" in batch:
                sdf_vals_from_mesh_gt = []
                
                with pinned_numpy_rng():
                    for m, p in zip(batch["mesh"], query_3d_vox.flatten(1,3)):

                        sdf_vals_from_mesh_gt += [query_3d_vox.new_tensor(calc_somewhat_robust_sdf_from_mesh(m, p.detach().cpu().numpy()))]

                sdf_vals_from_mesh_gt = torch.stack(sdf_vals_from_mesh_gt, dim=0).view(*pred_df.shape)
                df_impl = "mesh"  
                outputs["sdf_from_mesh_gt"] = sdf_vals_from_mesh_gt
                outputs["pts_0_mc_from_mesh_gt"] = extract_mesh_from_tsdf_grid(sdf_vals_from_mesh_gt.detach()[bidx],  
                                                                                bbox=(df_infos.bbox_mins, df_infos.bbox_maxs), 
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_mesh_gt-{w_vox}_0.ply") if batch_idx % write_meshes_every == 0 else None, 
                                                                                bias=0.)             
                outputs["pts_1_mc_from_mesh_gt"] = extract_mesh_from_tsdf_grid(sdf_vals_from_mesh_gt.detach()[bidx],  
                                                                                bbox=(df_infos.bbox_mins, df_infos.bbox_maxs), 
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_mesh_gt-{w_vox}_1.ply") if batch_idx % write_meshes_every == 0 else None, 
                                                                                bias=bias)             
                print("num eval points", outputs["pts_0_mc_from_mesh_gt"].vertices.shape[0])
                
                with pinned_numpy_rng():
                    sampled = batch["mesh"][bidx].sample(max(6000,outputs["pts_1_mc_from_mesh_gt"].vertices.shape[0]))   # TODO add minimum of ~ 1000 pts
                
                bbox_mins = df_infos.bbox_mins[bidx].detach().cpu().numpy()
                bbox_maxs = df_infos.bbox_maxs[bidx].detach().cpu().numpy()
                sampled = sampled[np.all((sampled >= bbox_mins) & (sampled <= bbox_maxs), axis=-1)]
                   
                outputs["pts_0_sampled_from_mesh_gt"] = MeshOutput(vertices=sampled, triangles=None)
                outputs["pts_0_mesh_gt"] = MeshOutput(vertices=batch["mesh"][bidx].vertices, triangles=batch["mesh"][bidx].faces)

                if batch_idx % write_meshes_every == 0:
                    pcd_sampled = o3d.geometry.PointCloud()
                    pcd_sampled.points = o3d.utility.Vector3dVector(sampled)
                    o3d.io.write_point_cloud(str(test_mesh_path/f"sampled_from_mesh_gt_0.ply"), pcd_sampled)
                

            if self.test_cfg.nvblox_enabled:
                # -----------------------------------------------------------------
                # TSDF from all available ground-truth depth maps.
                depth_maps = torch.cat([batch["context"]["depth"], batch["target"]["depth"]], dim=1)
                images = torch.cat([batch["context"]["image"], batch["target"]["image"]], dim=1)
                extrinsics = torch.cat([batch["context"]["extrinsics"], batch["target"]["extrinsics"]], dim=1)
                gt_intrinsics = torch.cat([batch["context"]["intrinsics"],batch["target"]["intrinsics"]], dim=1).clone()
                gt_edge_masked_depth, gt_edge_map = self.edge_filter_depth(depth_maps, edge_filter_threshold=self.train_cfg.edge_filter_threshold_gt)
                sdf_from_depthmap_gt_ctxt_tgt = self.build_tsdf_from_rgbd(
                    gt_intrinsics, extrinsics, images, gt_edge_masked_depth,
                    resolution=self.train_cfg.df_fusion_resolution,
                    bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs),
                    trunc_dm_threshold=batch["depth_range"][:,1]
                )
                self.record_tdf_mapper_memory("sdf_from_depthmap_gt_ctxt_tgt", sdf_from_depthmap_gt_ctxt_tgt)
                self.benchmarker.record_allocated_memory("test_step/after_sdf_from_depthmap_gt_ctxt_tgt")
                sdf_vals_from_depthmap_gt_ctxt_tgt = sdf_from_depthmap_gt_ctxt_tgt.query(query_3d_vox.flatten(1,3)).reshape(*query_3d_vox.shape[:4], -1)
                df_infos_from_depthmap_gt_ctxt_tgt = sdf_from_depthmap_gt_ctxt_tgt.get_query_infos(sdf_vals_from_depthmap_gt_ctxt_tgt.shape[1])
                outputs["sdf_from_depthmap_gt_ctxt_tgt"] = sdf_vals_from_depthmap_gt_ctxt_tgt
                outputs["pts_0_from_depthmap_gt_ctxt_tgt"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_gt_ctxt_tgt.detach()[bidx], bbox=(df_infos_from_depthmap_gt_ctxt_tgt.bbox_mins, df_infos.bbox_maxs), out_path=(test_mesh_path/f"sdf_vals_from_depthmap_gt_ctxt_tgt-{w_vox}_0.ply") if batch_idx % write_meshes_every == 0 else None, bias=0.)
                outputs["pts_1_from_depthmap_gt_ctxt_tgt"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_gt_ctxt_tgt.detach()[bidx], bbox=(df_infos_from_depthmap_gt_ctxt_tgt.bbox_mins, df_infos.bbox_maxs), out_path=(test_mesh_path/f"sdf_vals_from_depthmap_gt_ctxt_tgt-{w_vox}_1.ply") if batch_idx % write_meshes_every == 0 else None, bias=bias)

            

        
            
            
            if self.test_cfg.nvblox_enabled:
                # -----------------------------------------------------------------
                # TSDF from ground-truth context depth maps.
                gt_edge_masked_depth, gt_edge_map = self.edge_filter_depth(batch["context"]["depth"], edge_filter_threshold=self.train_cfg.edge_filter_threshold_gt)
                with self.benchmarker.time("build tsdf gt"):
                    sdf_from_depthmap_gt_ctxt_only = self.build_tsdf_from_rgbd(batch["context"]["intrinsics"],
                        batch["context"]["extrinsics"],
                        batch["context"]["image"],
                        gt_edge_masked_depth,
                        resolution=self.train_cfg.df_fusion_resolution,
                        bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs),
                        trunc_dm_threshold=batch["depth_range"][:,1]
                    )
                self.record_tdf_mapper_memory("sdf_from_depthmap_gt_ctxt_only", sdf_from_depthmap_gt_ctxt_only)
                self.benchmarker.record_allocated_memory("test_step/after_sdf_from_depthmap_gt_ctxt_only")

                sdf_vals_from_depthmap_gt_ctxt_only = sdf_from_depthmap_gt_ctxt_only.query(query_3d_vox.flatten(1,3)).reshape(*query_3d_vox.shape[:4], -1)
                df_infos_from_depthmap_gt_ctxt_only = sdf_from_depthmap_gt_ctxt_only.get_query_infos(sdf_vals_from_depthmap_gt_ctxt_only.shape[1])
                outputs["sdf_from_depthmap_gt_ctxt_only"] = sdf_vals_from_depthmap_gt_ctxt_only
                outputs["pts_0_from_depthmap_gt_ctxt_only"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_gt_ctxt_only.detach()[bidx],
                                                                                bbox=(df_infos_from_depthmap_gt_ctxt_only.bbox_mins, df_infos.bbox_maxs),
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_depthmap_gt_ctxt_only-{w_vox}_0.ply") if batch_idx % write_meshes_every == 0 else None,
                                                                                bias=0.)
                outputs["pts_1_from_depthmap_gt_ctxt_only"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_gt_ctxt_only.detach()[bidx],
                                                                                bbox=(df_infos_from_depthmap_gt_ctxt_only.bbox_mins, df_infos.bbox_maxs),
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_depthmap_gt_ctxt_only-{w_vox}_1.ply") if batch_idx % write_meshes_every == 0 else None,
                                                                                bias=bias)

            
            ##############################################################
            
            if self.test_cfg.nvblox_enabled:
                # -----------------------------------------------------------------
                # TSDF from VGGT depth and pose predictions.
                pred_edge_masked_depth, pred_edge_map = self.edge_filter_depth(depth_dict['depth'].squeeze(-1), edge_filter_threshold=self.train_cfg.edge_filter_threshold_vggtbb)
                pred_edge_masked_depth = torch.where(batch["context"]["valid_mask"].squeeze(-1), pred_edge_masked_depth, torch.zeros_like(pred_edge_map))
                vggtbb_sdf = self.build_tsdf_from_rgbd(pred_context_pose['intrinsic'],
                    pred_context_pose['extrinsic'],
                    batch["context"]["image"],
                    pred_edge_masked_depth,
                    resolution=self.train_cfg.df_fusion_resolution,
                    bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs),
                    trunc_dm_threshold=batch["depth_range"][:,1]
                )
                self.record_tdf_mapper_memory("sdf_from_depthmap_vggtbb_ctxt_only", vggtbb_sdf)
                self.benchmarker.record_allocated_memory("test_step/after_sdf_from_depthmap_vggtbb_ctxt_only")

                sdf_vals_from_depthmap_vggtbb_ctxt_only = vggtbb_sdf.query(query_3d_vox.flatten(1,3)).reshape(*query_3d_vox.shape[:4], -1)
                df_infos_from_depthmap_vggtbb_ctxt_only = vggtbb_sdf.get_query_infos(sdf_vals_from_depthmap_vggtbb_ctxt_only.shape[1])
                outputs["sdf_from_depthmap_vggtbb_ctxt_only"] = sdf_vals_from_depthmap_vggtbb_ctxt_only
                outputs["pts_0_from_depthmap_vggtbb_ctxt_only"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_vggtbb_ctxt_only.detach()[bidx],
                                                                                bbox=(df_infos_from_depthmap_vggtbb_ctxt_only.bbox_mins, df_infos.bbox_maxs),
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_depthmap_vggtbb_ctxt_only-{w_vox}_0.ply") if batch_idx % write_meshes_every == 0 else None,
                                                                                bias=0.)
                outputs["pts_1_from_depthmap_vggtbb_ctxt_only"] = extract_mesh_from_tsdf_grid(sdf_vals_from_depthmap_vggtbb_ctxt_only.detach()[bidx],
                                                                                bbox=(df_infos_from_depthmap_vggtbb_ctxt_only.bbox_mins, df_infos.bbox_maxs),
                                                                                out_path=(test_mesh_path/f"sdf_vals_from_depthmap_vggtbb_ctxt_only-{w_vox}_1.ply") if batch_idx % write_meshes_every == 0 else None,
                                                                                bias=bias)

            
            ##############################################################
            # calc metrics
            
            # The metric sheet names are prefixed with this list's index (see the
            # `enumerate` below), so the ORDER is part of the stored reference
            # sets - keep it stable. Entries flagged True need a fused TSDF and
            # are dropped when nvblox is disabled.
            _comparisons = [
                (("sdf_from_mesh_gt", "sdf_from_depthmap_vggtbb_ctxt_only"), True),
                (("sdf_from_mesh_gt", "sdf_from_depthmap_gt_ctxt_only"), True),
                (("sdf_from_mesh_gt", "sdf_from_depthmap_gt_ctxt_tgt"), True),
                (("sdf_from_mesh_gt", "sdf_pred"), False),
                (("pts_0_sampled_from_mesh_gt","pts_0_mc_from_mesh_gt"), False),
                (("pts_0_sampled_from_mesh_gt", "pts_0_from_depthmap_vggtbb_ctxt_only"), True),
                (("pts_0_mc_from_mesh_gt", "pts_0_from_depthmap_vggtbb_ctxt_only"), True),
                (("pts_1_mc_from_mesh_gt", "pts_1_from_depthmap_vggtbb_ctxt_only"), True),
                (("pts_0_sampled_from_mesh_gt", "pts_0_pred"), False),
                (("pts_0_mc_from_mesh_gt", "pts_0_pred"), False),
                (("pts_1_mc_from_mesh_gt", "pts_1_pred"), False),
                (("pts_0_sampled_from_mesh_gt", "pts_0_from_depthmap_gt_ctxt_only"), True),
                (("pts_0_mc_from_mesh_gt", "pts_0_from_depthmap_gt_ctxt_only"), True),
                (("pts_1_mc_from_mesh_gt", "pts_1_from_depthmap_gt_ctxt_only"), True),
                (("pts_0_from_depthmap_gt_ctxt_tgt", "pts_0_pred"), True),
                (("pts_1_from_depthmap_gt_ctxt_tgt", "pts_1_pred"), True),
                (("pts_0_sampled_from_mesh_gt", "pts_0_from_depthmap_gt_ctxt_tgt"), True),
                (("pts_0_mc_from_mesh_gt", "pts_0_from_depthmap_gt_ctxt_tgt"), True),
                (("pts_1_mc_from_mesh_gt", "pts_1_from_depthmap_gt_ctxt_tgt"), True),
            ]
            valid_comparisons = [
                c for c, needs_nvblox in _comparisons
                if self.test_cfg.nvblox_enabled or not needs_nvblox
            ]
            if self.test_cfg.poisson_reco_of_pcd:
                valid_comparisons += [
                    ("pts_0_sampled_from_mesh_gt","pts_0_poisson_vggtbb")
                ]
                
                
            # construct mask where all sdfs are valid
            all_valid_mask = None
            all_valid_and_trunc = None
            trunc_dist = 3.*bias
            for i, (b_name, p_name) in enumerate(valid_comparisons):
                if p_name.startswith("sdf") and b_name.startswith("sdf"): 
                    p = torch.tensor(outputs[p_name], device=device, dtype=torch.float32)                    
                    b = torch.tensor(outputs[b_name], device=device, dtype=torch.float32)  
                    
                    abs_b = torch.abs(b)
                    abs_p = torch.abs(p)
                    
                    valid = abs_p < ESDF_UNKNOWN_DISTANCE-1.
                    if not torch.any(valid): continue # skip stuff that doesn't have any valids
                    within_trunc_d = abs_b < trunc_dist
                    all_valid_mask = all_valid_mask & valid if not all_valid_mask is None else valid
                    all_valid_and_trunc = all_valid_and_trunc & (valid & within_trunc_d) if not all_valid_and_trunc is None else (valid & within_trunc_d)
            
           
                   
            # calc sdf metrics
            for i, (b_name, p_name) in enumerate(valid_comparisons):
                if p_name.startswith("sdf") and b_name.startswith("sdf"): 
                    p = torch.tensor(outputs[p_name], device=device, dtype=torch.float32)                    
                    b = torch.tensor(outputs[b_name], device=device, dtype=torch.float32)  
                    
                    abs_b = torch.abs(b)
                    abs_p = torch.abs(p)
                    
                    # NOTE: `b` is shadowed by the baseline SDF tensor above, so the
                    # batch size is not available here; this is the batch-of-one form.
                    _, _, loss_eik, _, _, _, _, _ = self.loss_df(b, p, query_3d_vox, batch["context"], df_infos.impl, df_infos.query_vox_sizes.view(1,1,1,1))
                    loss_eik = torch.tensor([torch.nan]) if loss_eik is None else loss_eik
                    
                    p_valid = (abs_p < ESDF_UNKNOWN_DISTANCE-1.).float().mean()
                    sdf_trunc_diff = (p[all_valid_and_trunc]-b[all_valid_and_trunc])
                    udf_trunc_diff = (abs_p[all_valid_and_trunc]-abs_b[all_valid_and_trunc])
                    sdf_all_diff = (p[all_valid_mask]-b[all_valid_mask])
                    udf_all_diff = (abs_p[all_valid_mask]-abs_b[all_valid_mask])
                    
                    sdf_trunc_diff_mae  = sdf_trunc_diff.abs().mean()
                    udf_trunc_diff_mae  = udf_trunc_diff.abs().mean()
                    sdf_all_diff_mae    = sdf_all_diff.abs().mean()
                    udf_all_diff_mae    = udf_all_diff.abs().mean() 

                    sdf_trunc_diff_mse  = (sdf_trunc_diff**2).mean()
                    udf_trunc_diff_mse  = (udf_trunc_diff**2).mean()
                    sdf_all_diff_mse    = (sdf_all_diff**2).mean()
                    udf_all_diff_mse    = (udf_all_diff**2).mean() 

                    metrics = {
                        "scene":                batch["scene"][0],
                        "p_valid":              p_valid.item(),
                        "all_valid":            all_valid_mask.float().mean().item() if not all_valid_mask is None else 0.,
                        "all_valid_and_trunc":  all_valid_and_trunc.float().mean().item() if not all_valid_and_trunc is None else 0.,
                        f"sdf mae within {trunc_dist:.3f}":sdf_trunc_diff_mae.item(),
                        f"udf mae within {trunc_dist:.3f}":udf_trunc_diff_mae.item(),
                        f"sdf all mae":             sdf_all_diff_mae.item(),
                        f"udf all mae":             udf_all_diff_mae.item(),
                        f"sdf mse within {trunc_dist:.3f}":sdf_trunc_diff_mse.item(),
                        f"udf mse within {trunc_dist:.3f}":udf_trunc_diff_mse.item(),
                        f"sdf mse":             sdf_all_diff_mse.item(),
                        f"udf mse":             udf_all_diff_mse.item(),
                        "loss_eik":             loss_eik.item(),
                        "vox_size":             vox_size
                     }

                    sheet_name = f'{i}_{b_name}_VS_{p_name}'[:31]
                    if batch_idx == 0:
                        self.rp.append_row_to_sheet(sheet_name, [f'{b_name}_VS_{p_name}'], header=True)
                        self.rp.append_row_to_sheet(sheet_name, metrics.keys(), header=True)
                    print(20*"-")
                    print(b_name,"  VS  ", p_name)
                    print(metrics.keys())
                    print(metrics.values())
                    self.rp.append_row_to_sheet(sheet_name, metrics.values())
                   

                    
                    
            # calc pts metrics
            for i, (b_name, p_name) in enumerate(valid_comparisons):
                if p_name.startswith("pts") and b_name.startswith("pts"):
                    p = torch.tensor(outputs[p_name].vertices, device=device, dtype=torch.float32).unsqueeze(0)
                    b = torch.tensor(outputs[b_name].vertices, device=device, dtype=torch.float32).unsqueeze(0)

                    p_valid = torch.isfinite(p).all(dim=-1)
                    b_valid = torch.isfinite(b).all(dim=-1)
                    p = p[:, p_valid[0]]
                    b = b[:, b_valid[0]]

                    nan_metric = torch.tensor(float("nan"), device=device)
                    if p.shape[1] == 0 or b.shape[1] == 0:
                        print(f"Skipping point metrics for {b_name} VS {p_name}: empty or non-finite point cloud.")
                        emd_dist = nan_metric
                        f_score = nan_metric
                        precision = nan_metric
                        recall = nan_metric
                        f_score_half_vox = nan_metric
                        precision_half_vox = nan_metric
                        recall_half_vox = nan_metric
                        dist_p_to_b = nan_metric
                        dist_b_to_p = nan_metric
                        chamfer = nan_metric
                    else:
                        dist_p_to_b, dist_b_to_p, idx1, idx2 = chamLoss(b, p) # TODO check direction

                        dist_p_to_b = torch.sqrt(dist_p_to_b)
                        dist_b_to_p = torch.sqrt(dist_b_to_p)

                        f_score, precision, recall = fscore(dist_p_to_b, dist_b_to_p, threshold=vox_size * d_vox/64)
                        f_score_half_vox, precision_half_vox, recall_half_vox = fscore(
                            dist_p_to_b, dist_b_to_p, threshold=0.5 * vox_size * d_vox/64
                        )
                        dist_p_to_b = dist_p_to_b.mean()
                        dist_b_to_p = dist_b_to_p.mean()
                        chamfer  = 0.5 * (dist_p_to_b+dist_b_to_p)

                        emd_dist = earth_mover_distance(
                            b.contiguous(),
                            p.contiguous(),
                            transpose=False,
                            point_limit=2048,
                        )
                    
                    sheet_name = f'{i}_{b_name}_VS_{p_name}'[:31]
                    m_labels = [
                                "scene",
                                "emd_dist",
                                "fscore",
                                "precision",
                                "recall",
                                "fscore_half_vox",
                                "precision_half_vox",
                                "recall_half_vox",
                                "dist_p_to_b",
                                "dist_b_to_p",
                                "chamfer",
                            ]
                    m_values = [
                            batch["scene"][0],
                            emd_dist.item(),
                            f_score.item(),
                            precision.item(),
                            recall.item(),
                            f_score_half_vox.item(),
                            precision_half_vox.item(),
                            recall_half_vox.item(),
                            dist_p_to_b.item(),
                            dist_b_to_p.item(),
                            chamfer.item(),
                        ]
                    if batch_idx == 0:
                        self.rp.append_row_to_sheet(sheet_name, [f'{b_name}_VS_{p_name}'], header=True)
                        self.rp.append_row_to_sheet(
                            sheet_name,
                            m_labels,
                            header=True,
                        )
                    self.rp.append_row_to_sheet(
                        sheet_name, m_values)
                    
                    print(20*"-")
                    print(b_name,"  VS  ", p_name)
                    print(m_labels)
                    print(m_values)
                   

                    
                    
            
            test_mesh_path = self.train_cfg.output_path / "target_renderings" / f"{batch['scene'][0]}"
            test_mesh_path.mkdir(exist_ok=True, parents=True)    
            mesh_renderer.init_renderer(512, 512)
            try:
                for vi in range(vtgt):
                    for name, mesh in outputs.items():
                        print(name)
                        if isinstance(mesh, MeshOutput) and (not mesh.triangles is None):
                            # print("tgt pose", batch["target"]["extrinsics"][0,vi])
                            use_pose = batch["target"]["extrinsics"][0,vi]
                            cam = mesh_renderer.make_camera(300, 300, 256, 256)
                            pose = mesh_renderer.make_gl_pose(use_pose.cpu().numpy())
                            # pose = np.linalg.inv(pose)
                            pose[:3, 3] = pose[:3, 3]+ pose[:3, 2]
                            pose[-1, :] = 0. # very strict handling of non affine matrices in pyrender...
                            pose[-1, -1] = 1.
                            # pose = np.linalg.inv(pose)
                            print("gl_pose", pose)

                            if ("vggt" in name) or ("pred" in name):
                                vis_poses = torch.cat([batch["context"]["extrinsics"][0], pred_context_pose['extrinsic'][0]],dim=0)
                                vis_intrs = torch.cat([batch["context"]["intrinsics"][0], pred_context_pose['intrinsic'][0]],dim=0)
                                colors = len(batch["context"]["extrinsics"][0])*[((20, 80, 6, 255))] + len(batch["context"]["extrinsics"][0])*[((80, 20, 6, 255))]
                            else:
                                vis_poses = batch["context"]["extrinsics"][0]
                                vis_intrs = batch["context"]["intrinsics"][0]
                                colors = len(vis_poses)*[((20, 80, 6, 255))]

                            rgb, depth = mesh_renderer.render_mesh_and_cams(mesh.vertices, mesh.triangles, cam, pose,
                                                                            vis_poses.cpu().numpy(),
                                                                            vis_intrs.cpu().numpy(), frustum_colors =colors)
                            image_filename = f"{test_mesh_path}/{vi:04d}_camvis_{name}.png"
                            if rgb.max() < 10.:
                                rgb = np.clip(rgb,0,1)*255.0
                            img = save_image(rgb.astype(dtype=np.uint8), image_filename)
                            print(f"Saved {image_filename}")


                            cam = mesh_renderer.make_camera(700, 700, 256, 256)
                            pose = mesh_renderer.make_gl_pose(use_pose.cpu().numpy())
                            pose[-1, :] = 0. # very strict handling of non affine matrices in pyrender...
                            pose[-1, -1] = 1.
                            rgb, depth = mesh_renderer.render_mesh(mesh.vertices, mesh.triangles, cam, pose)
                            print(rgb.shape)
                            image_filename = f"{test_mesh_path}/{vi:04d}_{name}.png"
                            if rgb.max() < 10.:
                                rgb = np.clip(rgb,0,1)*255.0
                            img = save_image(rgb.astype(dtype=np.uint8), image_filename)
                            print(f"Saved {image_filename}")
                    if vi >= 3: break
            finally:
                mesh_renderer.deinit_renderer()
            
            out_name_to_label = {
                "sdf_from_mesh_gt": "GT from Mesh",
                "sdf_from_depthmap_gt_ctxt_tgt": "GT from Depth (24)",
                "sdf_pred": "FF3D",
                "sdf_from_depthmap_vggtbb_ctxt_only": "VGGT",
                "sdf_from_depthmap_gt_ctxt_only": "GT from Depth (ctxt)"
            }
            
            def plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, name, slice_ratio, vals, df_infos, vmin=None, vmax=None, is_signed=True):
                center_sdf_slice = torch.select(vals, dim=dim_idx, index=int(slice_ratio*dim_size)).squeeze()
                extent = [float(df_infos.bbox_mins[bidx,idx_0]), float(df_infos.bbox_maxs[bidx,idx_0]), float(df_infos.bbox_mins[bidx,idx_1]), float(df_infos.bbox_maxs[bidx,idx_1])]
                plt_img, vmin, vmax = plot_udf_slice(center_sdf_slice, extent, title=f"{name} {dim_name} slice", vmin=vmin, vmax=vmax, is_signed=is_signed)
                return plt_img, vmin, vmax
                
            bidx = 0
            b, d_vox, h_vox, w_vox, c = query_3d_vox.shape
            for gt_name in ["sdf_from_mesh_gt"]:
                for pred_name in ["sdf_pred"]:
                    pred_df_vals = outputs[pred_name]
                    pred_label = out_name_to_label[pred_name]
                    gt_df_vals =  outputs[gt_name]
                    gt_label = out_name_to_label[gt_name]
                    synth_gt_plots = []
                    gt_plots = []
                    pred_plots = []
                    diff_plots = []
                        
                    
                    for dim_name, idx_0, idx_1, dim_size, dim_idx in [ ("x", 2, 1, w_vox, 3), ("y", 2, 0, h_vox, 2), ("z", 1 ,0, d_vox, 1) ]:
                        plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, gt_label, 0.5, gt_df_vals, df_infos, -0.5, 0.5)
                        gt_plots += [plt_img]
                        
                        plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, pred_label, 0.5, pred_df_vals, df_infos, -0.5, 0.5)
                        pred_plots += [plt_img]

                        plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "Abs. Diff.", 0.5,torch.abs(gt_df_vals- pred_df_vals), df_infos, 0., 0.1, False)
                        diff_plots += [plt_img]

                        
                    
                    min_h = min( img.shape[0] for img in synth_gt_plots+gt_plots+pred_plots+diff_plots)
                    min_w = min( img.shape[1] for img in synth_gt_plots+gt_plots+pred_plots+diff_plots)
                    synth_gt_plots  = [img[:min_h, :min_w] for img in synth_gt_plots]
                    gt_plots    = [img[:min_h, :min_w] for img in gt_plots]
                    pred_plots  = [img[:min_h, :min_w] for img in pred_plots]
                    diff_plots  = [img[:min_h, :min_w] for img in diff_plots]
                    plot_list = [ np.concatenate(gt_plots,axis=0), np.concatenate(pred_plots,axis=0), np.concatenate(diff_plots,axis=0)]
                    comparison = np.concatenate(plot_list, axis=1)
                    
                            
                    self.logger.log_image(
                        f"comparison sdf slices {batch['scene'][0][:20]} {gt_name}-vs-{pred_name}",
                        [comparison],
                        step=self.global_step,
                        caption=batch["scene"],
                )
            
            if self.train_cfg.df_loss_eikonal_weight > 0. and self.test_cfg.nvblox_enabled:
                vggt_plots = []
                pred_plots = []
                _, _, _, _, gt_df_vals, loss_eik_full, _, loss_eik_gt_vggt = self.loss_df(outputs["sdf_from_depthmap_vggtbb_ctxt_only"], outputs["sdf_pred"], query_3d_vox, batch["context"], df_infos.impl, df_infos.query_vox_sizes.view(1,1,1,1))
                for dim_name, idx_0, idx_1, dim_size, dim_idx in [ ("x", 2, 1, w_vox, 3), ("y", 2, 0, h_vox, 2), ("z", 1 ,0, d_vox, 1) ]:
                    plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "VGGTft TSDF", 0.5, loss_eik_gt_vggt, df_infos, 0., 2.5, False)
                    vggt_plots += [plt_img]
                    
                    plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "Fus3D", 0.5, loss_eik_full, df_infos, 0., 2.5, False)
                    pred_plots += [plt_img]

                min_h = min( img.shape[0] for img in vggt_plots+pred_plots)
                min_w = min( img.shape[1] for img in vggt_plots+pred_plots)
                vggt_plots    = [img[:min_h, :min_w] for img in vggt_plots]
                pred_plots  = [img[:min_h, :min_w] for img in pred_plots]
                plot_list = [ np.concatenate(vggt_plots,axis=0), np.concatenate(pred_plots,axis=0)]
                comparison = np.concatenate(plot_list, axis=1)
                
                        
                self.logger.log_image(
                    f"comparison eikonal slices {batch['scene'][0][:20]} VGGT-vs-Ours",
                    [comparison],
                    step=self.global_step,
                    caption=batch["scene"],
                )
                
            self.benchmarker.record_allocated_memory("test_step/eval_sdfs/end")
                
        self.benchmarker.summarize()
        self.benchmarker.record_allocated_memory("test_step/end")
                
    def test_step_align(self, batch, scene):
        self.model.encoder.eval()
        # freeze all parameters
        for param in self.model.encoder.parameters():
            param.requires_grad = False

        b, v, _, h, w = batch["target"]["image"].shape
        output_c2ws = batch["target"]["extrinsics"]
        with torch.set_grad_enabled(True):
            cam_rot_delta = nn.Parameter(torch.zeros([b, v, 6], requires_grad=True, device=output_c2ws.device))
            cam_trans_delta = nn.Parameter(torch.zeros([b, v, 3], requires_grad=True, device=output_c2ws.device))
            opt_params = []
            self.register_buffer("identity", torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).to(output_c2ws))
            opt_params.append(
                {
                    "params": [cam_rot_delta],
                    "lr": 0.005,
                }
            )
            opt_params.append(
                {
                    "params": [cam_trans_delta],
                    "lr": 0.005,
                }
            )
            pose_optimizer = torch.optim.Adam(opt_params)
            extrinsics = output_c2ws.clone()
            with self.benchmarker.time("optimize"):
                for i in range(self.test_cfg.pose_align_steps):
                    pose_optimizer.zero_grad()
                    dx, drot = cam_trans_delta, cam_rot_delta
                    rot = rotation_6d_to_matrix(
                        drot + self.identity.expand(b, v, -1)
                    )  # (..., 3, 3)

                    transform = torch.eye(4, device=extrinsics.device).repeat((b, v, 1, 1))
                    transform[..., :3, :3] = rot
                    transform[..., :3, 3] = dx

                    new_extrinsics = torch.matmul(extrinsics, transform)
                    output = self.model.decoder.forward(
                        scene,
                        new_extrinsics,
                        batch["target"]["intrinsics"],
                        batch["target"]["near"],
                        batch["target"]["far"],
                        (h, w),
                    )

                    # Compute and log loss.
                    total_loss = 0
                    for loss_fn in self.losses:
                        loss = loss_fn.forward(output, batch["target"], scene, self.global_step, mode="target")
                        total_loss = total_loss + loss

                    total_loss.backward()
                    pose_optimizer.step()
                    
        # Render the current scene representation.
        output = self.model.decoder.forward(
            scene,
            new_extrinsics,
            batch["target"]["intrinsics"],
            batch["target"]["near"],
            batch["target"]["far"],
            (h, w),
        )

        return output

    def on_test_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.test_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_peak_memory(
            self.test_cfg.output_path / name / "peak_memory.json"
        ) 
        self.benchmarker.dump_allocated_memory(
            self.test_cfg.output_path / name / "allocated_memory.json"
        )
        self.benchmarker.dump_misc_resources(
            self.test_cfg.output_path / name / "misc_resources.json"
        )
        self.benchmarker.summarize()
        
    def on_validation_epoch_end(self) -> None:
        name = get_cfg()["wandb"]["name"]
        self.benchmarker.dump(self.train_cfg.output_path / name / "benchmark.json")
        self.benchmarker.dump_peak_memory(
            self.train_cfg.output_path / name / "peak_memory.json"
        ) 
        self.benchmarker.summarize()

    def edge_filter_depth(self, depths, edge_filter_threshold):
        b, v, h_img, w_img = depths.shape[:4]       

        # remove edge areas from depth map
        edge_map = calc_edge_map(depths.view(b*v,h_img,w_img,1).permute(0,3,1,2), weight_scale=1.).permute(0,2,3,1).view(b,v,h_img,w_img)
        edge_map = edge_map > edge_filter_threshold
        edge_masked_depth  = torch.where(edge_map, depths, torch.zeros_like(depths))
        
        return edge_masked_depth, edge_map
                            

    def build_tsdf_from_rgbd(self, norm_intrinsics, extrinsics_w2c, images, depths, resolution, bbox=(-2,2), trunc_dm_threshold=2.8):
        b, v, _, h_img, w_img = images.shape        
        intrinsics = norm_intrinsics.clone()
        intrinsics[:,:, 0] = intrinsics[:,:, 0] * w_img
        intrinsics[:,:, 1] = intrinsics[:,:, 1] * h_img
        
        if bbox is None:
            pass
        elif isinstance(bbox[0], int):
            bbox = (images.new_tensor(b*[3*[(bbox[0]+bbox[1])*0.5]]), images.new_tensor(b*[3*[bbox[0]]]), images.new_tensor(b*[3*[bbox[1]]]))
        elif isinstance(bbox[0], torch.Tensor):
            bbox = ((bbox[0]+bbox[1])*0.5, bbox[0], bbox[1])
            
            
        if isinstance(trunc_dm_threshold, float):
            trunc_dm_threshold = images.new_tensor(b*[trunc_dm_threshold])

        tsdf_wrapper = TDFWrapper(bbox=bbox,
                                depths=depths.contiguous(), extrinsics=extrinsics_w2c.inverse(), intrinsics=intrinsics, images=images, 
                                resolution=resolution, # for params nvblox
                                trunc_dm_thresholds= trunc_dm_threshold, # one per batch
                                normals=None) 
        return tsdf_wrapper
    
    def validation_step(self, batch, batch_idx, dataloader_idx=0):        
        print("batch id:", batch_idx, dataloader_idx, len(batch))
            
        bidx = 0
        if batch_idx == 0:
            os.system("nvidia-smi")

        if True: #self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {batch['scene']}; "
                f"context = {batch['context']['index'].tolist()}"
            )
            
        # Render the current scene representation.
        b, v, _, h_img, w_img = batch["context"]["image"].shape
        assert b == 1
        visualization_dump = {}
        
        with self.benchmarker.time("forward"):
            encoder_output, output = self.model(batch["context"]["image"], batch["target"]["image"], batch["context"]["valid_mask"], batch["target"]["valid_mask"], batch.get("bbox", None), self.global_step, visualization_dump=visualization_dump, near=batch["context"]["near"], far=batch["context"]["far"])
        scene, pred_pose_enc_list, depth_dict = encoder_output.scene, encoder_output.pred_pose_enc_list, encoder_output.depth_dict
        pred_context_pose = encoder_output.pred_context_pose
        infos = encoder_output.infos
        
        num_context_views = pred_context_pose['extrinsic'].shape[1]
        num_target_views = batch["target"]["extrinsics"].shape[1]

        val_mesh_path = self.train_cfg.output_path / "val_meshes" /  f"{batch['scene'][bidx]}" # f"{batch_idx % 20}"
        val_mesh_path.mkdir(exist_ok=True, parents=True)
        
       
        if self.test_cfg.write_sdfs and self.test_cfg.nvblox_enabled and self.global_rank == 0:
            torch.cuda.empty_cache()

            # create sdf from gt
            gt_edge_masked_depth, gt_edge_map = self.edge_filter_depth(batch["context"]["depth"], edge_filter_threshold=self.train_cfg.edge_filter_threshold_gt)
            gt_sdf_from_depth = self.build_tsdf_from_rgbd(batch["context"]["intrinsics"], batch["context"]["extrinsics"], batch["context"]["image"], gt_edge_masked_depth, resolution=self.train_cfg.df_fusion_resolution, bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs), trunc_dm_threshold=batch["depth_range"][:,1])
            
            gt_edge_map, _, _ = vis_depth_map(gt_edge_map[0].float())

            depth_gt, _, _ = vis_depth_map(batch["context"]["depth"][0].float(), batch["depth_range"][:,0], batch["depth_range"][:,1])
            gt_depth_sdf, _, _ = vis_depth_map(gt_sdf_from_depth.rendered_depth[0].float(), batch["depth_range"][:,0], batch["depth_range"][:,1] ) # , batch["context"]["image"].new_tensor(b*[0.]), batch["depth_range"][:,1]
            gt_rgb_sdf = gt_sdf_from_depth.rendered_color[0]
            
            gt_sdf_from_depth.export_mesh_nvblox(0, out_dir=val_mesh_path, base_name="sdf_from_gt")
            
            del gt_sdf_from_depth
                    
            # create sdf from vggt backbone
            pred_edge_masked_depth, pred_edge_map = self.edge_filter_depth(depth_dict['depth'].squeeze(-1), edge_filter_threshold=self.train_cfg.edge_filter_threshold_vggtbb)
            pred_edge_masked_depth  = torch.where(batch["context"]["valid_mask"].squeeze(-1), pred_edge_masked_depth, torch.zeros_like(pred_edge_map))
            debug_sdf = self.build_tsdf_from_rgbd(pred_context_pose['intrinsic'], pred_context_pose['extrinsic'], batch["context"]["image"], pred_edge_masked_depth, resolution=self.train_cfg.df_fusion_resolution, bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs), trunc_dm_threshold=batch["depth_range"][:,1])

            pred_edge_map, _, _ = vis_depth_map(pred_edge_map[0].float())
            pred_depth_sdf, _, _ = vis_depth_map(debug_sdf.rendered_depth[0].float(), batch["depth_range"][:,0], batch["depth_range"][:,1] ) # , batch["context"]["image"].new_tensor(b*[0.]), batch["depth_range"][:,1]
            pred_rgb_sdf = debug_sdf.rendered_color[0]

            
            debug_sdf.export_mesh_nvblox(0, out_dir=val_mesh_path, base_name="sdf_from_vggtbb")
            del debug_sdf

            comparison = hcat(
                add_label(vcat(*gt_rgb_sdf), "Rendered SDF GT"),
                add_label(vcat(*pred_rgb_sdf), "Rendered SDF VGGTBB"),
                add_label(vcat(*depth_gt), "GT Depth"),
                add_label(vcat(*gt_edge_map), "GT Edges"),
                add_label(vcat(*gt_depth_sdf), "Rendered Depth SDF GT"),
                add_label(vcat(*pred_depth_sdf), "Rendered Depth SDF VGGTBB"),
                add_label(vcat(*pred_edge_map), "Pred Edges VGGTBB"),
            )
                    
            self.logger.log_image(
                "debug_gt",
                [comparison],
                step=self.global_step,
                caption=batch["scene"],
            )
        
        # ###############
        # Compute validation metrics.
        
        
        
        
        gt_df: TDFWrapper = encoder_output.attrib_3d_dict["gt_df"]
        if self.train_cfg.df_loss:
            query_3d_vox = encoder_output.attrib_3d_dict["query_3d"]
            pred_df = encoder_output.attrib_3d_dict["out_attribs_3d"][...,0:1]
            if self.train_cfg.df_loss_from == "depth_gt":
                # create sdf from gt
                # concat context and target inputs
                gt_depth_maps = torch.cat([batch["context"]["depth"], batch["target"]["depth"]], dim=1)
                gt_images = torch.cat([batch["context"]["image"], batch["target"]["image"]], dim=1)
                gt_extrinsics = torch.cat([batch["context"]["extrinsics"], batch["target"]["extrinsics"]], dim=1)
                gt_intrinsics = torch.cat([batch["context"]["intrinsics"],batch["target"]["intrinsics"]], dim=1).clone()
                
                gt_edge_masked_depth, gt_edge_map = self.edge_filter_depth(gt_depth_maps, edge_filter_threshold=self.train_cfg.edge_filter_threshold_gt)
                gt_df = self.build_tsdf_from_rgbd(
                    gt_intrinsics,
                    gt_extrinsics,
                    gt_images,
                    gt_edge_masked_depth,
                    resolution=self.train_cfg.df_fusion_resolution,
                    bbox=(infos["df_infos"].bbox_mins,infos["df_infos"].bbox_maxs),
                    trunc_dm_threshold=batch["depth_range"][:,1]
                )
                
            
                gt_df.export_mesh_nvblox(0, out_dir=val_mesh_path, base_name="sdf_from_gt_ctxt_tgt")
                
                # unpack
                pseudo_gt_df_vals = gt_df.query(query_3d_vox.flatten(1,3)).reshape(*query_3d_vox.shape[:4], -1)
                df_infos = gt_df.get_query_infos(pseudo_gt_df_vals.shape[1])
                
                assert torch.allclose(df_infos.query_vox_sizes, infos["df_infos"].query_vox_sizes), f"{df_infos.query_vox_sizes} != {infos['df_infos'].query_vox_sizes}"
                

            elif self.train_cfg.df_loss_from == "mesh_gt":
                assert "mesh" in batch
                pseudo_gt_df_vals = []
                
                with pinned_numpy_rng():
                    for m, p in zip(batch["mesh"], query_3d_vox.flatten(1,3)):

                        pseudo_gt_df_vals += [query_3d_vox.new_tensor(calc_somewhat_robust_sdf_from_mesh(m, p.detach().cpu().numpy()))]

                pseudo_gt_df_vals = torch.stack(pseudo_gt_df_vals, dim=0).view(*pred_df.shape)
                df_infos = infos["df_infos"]
                df_infos.impl = "mesh"
                    
            else: assert False, " unkonw df loss from"           
            del gt_df
            
                
            
            loss_df, loss_curv_reco, loss_eik, loss_curv_smooth, gt_df_vals, loss_eik_full, loss_eik_gt_full, loss_eik_gt_full_orig = self.loss_df(pseudo_gt_df_vals, pred_df, query_3d_vox, batch["context"], df_infos.impl, df_infos.query_vox_sizes.view(b,1,1,1))
            self.log("val/df", loss_df)
            if not loss_eik is None:
                self.log("val/eikonal", loss_eik)
            if not loss_curv_smooth is None:
                self.log("val/curvature_smooth", loss_curv_smooth)
            if not loss_curv_reco is None:
                self.log("val/curvature_reco", loss_curv_reco)
            
            occ = None            
            if "occupancy" in encoder_output.attrib_3d_dict:
                occ = encoder_output.attrib_3d_dict["occupancy"]
                
                  
                assert "mesh" in batch
                pseudo_gt_df_vals_occ = []
                with pinned_numpy_rng():
                    for m, p in zip(batch["mesh"], query_3d_vox.flatten(1,3)):

                        pseudo_gt_df_vals_occ += [query_3d_vox.new_tensor(calc_somewhat_robust_sdf_from_mesh(m, p.detach().cpu().numpy()))]

                pseudo_gt_df_vals_occ = torch.stack(pseudo_gt_df_vals_occ, dim=0).view(*pred_df.shape)
                
                gt_occ = (pseudo_gt_df_vals_occ.abs() < (df_infos.bbox_ranges[0,0].item()/32)).float()
                
                loss_occ = torch.mean((occ- gt_occ)**2)
                print("occupancy loss", loss_occ)
                self.log("val/occupany_mse", loss_occ)
                
            
            if self.train_cfg.surface_loss != "none":
                if (occ is not None) and ("mesh" in batch):
                    loss_eik = loss_eik_gt_full if self.train_cfg.df_loss_from == "mesh_gt" else torch.full_like(pred_df[..., :1], float("inf"))
                    # SampleSurfaceLoss reaches calc_somewhat_robust_sdf_from_mesh
                    # internally, so the pin has to wrap the whole call.
                    with pinned_numpy_rng():
                        loss_surface = self.loss_surface(
                            batch["mesh"],
                            occ,
                            pred_df,
                            query_3d_vox,
                            (infos["df_infos"].bbox_mins, infos["df_infos"].bbox_maxs),
                            loss_eik,
                            df_infos.impl,
                            df_infos.query_vox_sizes.view(b, 1, 1, 1),
                        )
                    print("surface loss", loss_surface)
                    self.log("val/surface", loss_surface)

        valid_mask = batch["context"]["valid_mask"]

        rgb_pred_unmasked = output.color[0].float()
        rgb_pred = rgb_pred_unmasked*valid_mask[0].permute(0,3,1,2).float()
            
        rgb_gt = batch["context"]["image"][0].float()*valid_mask[0].permute(0,3,1,2).float()
        psnr = compute_psnr(rgb_gt, rgb_pred).mean()
        self.log(f"val/psnr", psnr)
        lpips = compute_lpips(rgb_gt, rgb_pred).mean()
        self.log(f"val/lpips", lpips)
        ssim = compute_ssim(rgb_gt, rgb_pred).mean()
        self.log(f"val/ssim", ssim)

        # depth metrics
        gt_absrel = abs_relative_difference(
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            rearrange(batch["context"]["depth"], "b v h w -> (b v) h w"),
        )
        self.log("val/gt_absrel_pred", gt_absrel.mean())       
        
        gt_absrel = abs_relative_difference(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(batch["context"]["depth"], "b v h w -> (b v) h w"),
        )
        self.log("val/gt_absrel_rend", gt_absrel.mean())

        # depth metrics
        consis_absrel = abs_relative_difference(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
        )
        self.log("val/consis_absrel", consis_absrel.mean())
        
        consis_delta1 = delta1_acc(
            rearrange(output.depth, "b v h w -> (b v) h w"),
            rearrange(depth_dict['depth'].squeeze(-1), "b v h w -> (b v) h w"),
            valid_mask=rearrange(torch.ones_like(output.depth, device=output.depth.device, dtype=torch.bool), "b v h w -> (b v) h w"),
        )
        self.log("val/consis_delta1", consis_delta1.mean())

        diff_map = torch.abs(output.depth - depth_dict['depth'].squeeze(-1))
        self.log("val/consis_mse", diff_map[valid_mask.squeeze(-1)].mean())

        ############
        # visualizations
        

        if self.train_cfg.df_loss:            # df vis
            
            
            b, d_vox, h_vox, w_vox, c = query_3d_vox.shape
            synth_gt_plots = []
            gt_plots = []
            pred_plots = []
            diff_plots = []
            
            def plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, name, slice_ratio, vals, df_infos, vmin=None, vmax=None, is_signed=True):
                center_sdf_slice = torch.select(vals, dim=dim_idx, index=int(slice_ratio*dim_size)).squeeze()
                extent = [float(df_infos.bbox_mins[bidx,idx_0]), float(df_infos.bbox_maxs[bidx,idx_0]), float(df_infos.bbox_mins[bidx,idx_1]), float(df_infos.bbox_maxs[bidx,idx_1])]
                plt_img, vmin, vmax = plot_udf_slice(center_sdf_slice, extent, title=f"{name} {dim_name} slice", vmin=vmin, vmax=vmax, is_signed=is_signed)
                return plt_img, vmin, vmax
                
                
            
            for dim_name, idx_0, idx_1, dim_size, dim_idx in [ ("x", 2, 1, w_vox, 3), ("y", 2, 0, h_vox, 2), ("z", 1 ,0, d_vox, 1) ]:
                plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "gt", 0.5, gt_df_vals, df_infos, -0.5, 0.5)
                gt_plots += [plt_img]
                
                plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "pred", 0.5, pred_df, df_infos, -0.5, 0.5)
                pred_plots += [plt_img]

                plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "abs diff", 0.5,torch.abs(gt_df_vals- pred_df), df_infos, 0., 0.1, False)
                diff_plots += [plt_img]

                if loss_eik_gt_full is None: 
                    gt_plots += [255*np.ones_like(plt_img)]
                else:
                    plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "gt eikonal", 0.5, loss_eik_gt_full.unsqueeze(-1), df_infos, 0., 2.5, False)
                    gt_plots += [plt_img]
                    
                if loss_eik_full is None:
                    pred_plots += [255*np.ones_like(plt_img)]
                else:
                    plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "pred eikonal", 0.5, loss_eik_full.unsqueeze(-1), df_infos, 0., 2.5, False)
                    pred_plots += [plt_img]
                
                if occ is None:
                    diff_plots += [255*np.ones_like(plt_img)]
                else:
                    plt_img, vmin, vmax = plot_slice(dim_name, idx_0, idx_1, dim_size, dim_idx, "pred occupancy", 0.5, occ.unsqueeze(-1), df_infos, 0., 1., False)
                    diff_plots += [plt_img]

                
                
            
            min_h = min( img.shape[0] for img in synth_gt_plots+gt_plots+pred_plots+diff_plots)
            min_w = min( img.shape[1] for img in synth_gt_plots+gt_plots+pred_plots+diff_plots)
            synth_gt_plots  = [img[:min_h, :min_w] for img in synth_gt_plots]
            gt_plots    = [img[:min_h, :min_w] for img in gt_plots]
            pred_plots  = [img[:min_h, :min_w] for img in pred_plots]
            diff_plots  = [img[:min_h, :min_w] for img in diff_plots]
            plot_list = [ np.concatenate(gt_plots,axis=0), np.concatenate(pred_plots,axis=0), np.concatenate(diff_plots,axis=0)]
            comparison = np.concatenate(plot_list, axis=1)
            
        
            
            # sdf as mesh export
            color_grid = None    
            for bidx in range(b):
                bbox_mima = (df_infos.bbox_mins[bidx:bidx+1], df_infos.bbox_maxs[bidx:bidx+1])
                output_transform = None
                if "scale_mat" in batch:
                    output_transform = batch["scale_mat"][bidx] @ batch["extrinsics0"][bidx]
                    output_transform = output_transform.float()
                if "color3d" in encoder_output.attrib_3d_dict:
                    color_grid = encoder_output.attrib_3d_dict["color3d"]
                    color_grid = color_grid.detach()[bidx]
                extract_mesh_from_tsdf_grid(pred_df.detach()[bidx],     
                                            color_grid=color_grid,
                                            bbox=bbox_mima, 
                                            output_transform=output_transform,
                                            out_path=val_mesh_path/f"pred_mesh_samplingres-{w_vox}_{bidx}.ply")
                
                if "occupancy" in encoder_output.attrib_3d_dict:
                    occ = encoder_output.attrib_3d_dict["occupancy"]
                    occ_masked_pred = pred_df.detach()[bidx]
                    occ_masked_pred[occ[bidx] < 0.2] = ESDF_UNKNOWN_DISTANCE  
                    extract_mesh_from_tsdf_grid(occ_masked_pred,     
                                            color_grid=color_grid,
                                            bbox=bbox_mima, 
                                            output_transform=output_transform,
                                            out_path=val_mesh_path/f"pred_occ_mesh_samplingres-{w_vox}_{bidx}.ply")
                extract_mesh_from_tsdf_grid(gt_df_vals.detach()[bidx],  
                                            bbox=bbox_mima, 
                                            output_transform=output_transform,
                                            out_path=val_mesh_path/f"gt_mesh_samplingres-{w_vox}_{bidx}.ply")
                    
            self.logger.log_image(
                "comparison distance function slices",
                [comparison],
                step=self.global_step,
                caption=batch["scene"],
            )
        
        # per img
        
        colored_diff_map, _, _ = vis_depth_map(diff_map[0], near_lin=torch.tensor(1e-4, device=diff_map.device), far_lin=torch.tensor(1.0, device=diff_map.device))
        
        model_depth_pred = depth_dict["depth"].squeeze(-1)[0]
        model_depth_pred, near_lin, far_lin = vis_depth_map(model_depth_pred*valid_mask[0,...,0].float())
        
        depth_pred, _, _ = vis_depth_map(output.depth[0]*valid_mask[0,...,0].float(), near_lin, far_lin) #
        
        render_normal = (get_normal_map(output.depth.flatten(0, 1), batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.
        pred_normal = (get_normal_map(depth_dict['depth'].flatten(0, 1).squeeze(-1), batch["context"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.

        alpha_pred = output.alpha[0].float().unsqueeze(1).repeat(1,3,1,1)
        
            
        comparison = hcat(
            add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
            add_label(vcat(*rgb_pred_unmasked), "Target (Prediction)"),
            add_label(vcat(*alpha_pred), "Target (Prediction)"),
            add_label(vcat(*depth_pred), "Depth (Prediction)"),
            add_label(vcat(*model_depth_pred), "Depth (VGGT Prediction)"),
            add_label(vcat(*render_normal), "Normal (Prediction)"),
            add_label(vcat(*pred_normal), "Normal (VGGT Prediction)"),
            add_label(vcat(*colored_diff_map), "Diff Map"), 
        )

        comparison = torch.nn.functional.interpolate(
            comparison.unsqueeze(0), 
            scale_factor=0.5, 
            mode='bicubic', 
            align_corners=False
        ).squeeze(0)
        
        self.logger.log_image(
            "comparison context",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )
        
                
        if self.train_cfg.supervise_via_nvs:
            
            # calculate scale in order to map the gt cam positions to the prediction scale
            scaled_tgt_extrinsics = batch["target"]["extrinsics"]
            # if there is only one view, we don't want to scale as first view should ~0^3 anyways
            if num_context_views >= 2:
                pose_scale, scale_error = roe_scale_only(batch["context"]["extrinsics"][...,:3,3], pred_context_pose['extrinsic'][...,:3,3])
                scaled_tgt_extrinsics[...,:3,3] = scaled_tgt_extrinsics[...,:3,3]*pose_scale.view(-1, 1, 1)        
                assert not torch.any(torch.isnan(scaled_tgt_extrinsics))
            
            output_target_views_using_gt_poses = self.model.decoder.forward(
                            scene,
                            scaled_tgt_extrinsics,
                            batch["target"]["intrinsics"],
                            batch["target"]["near"],
                            batch["target"]["far"],
                            (h_img, w_img),
                        )            
            
            rgb_pred = output_target_views_using_gt_poses.color[0].float()
            depth_pred, _, _ = vis_depth_map(output_target_views_using_gt_poses.depth[0], near_lin, far_lin)

            # Compute validation metrics.
            rgb_gt = batch["target"]["image"][0].float() 
            assert rgb_pred.min() >= 0., f"Min of rgb_gt {rgb_gt.min()} but color output is {rgb_pred.min()}"

            psnr = compute_psnr(rgb_gt, rgb_pred).mean()
            self.log(f"val_nvs/psnr", psnr)
            lpips = compute_lpips(rgb_gt, rgb_pred).mean()
            self.log(f"val_nvs/lpips", lpips)
            ssim = compute_ssim(rgb_gt, rgb_pred).mean()
            self.log(f"val_nvs/ssim", ssim)

            
            render_normal = (get_normal_map(output_target_views_using_gt_poses.depth.flatten(0, 1), batch["target"]["intrinsics"].flatten(0, 1)).permute(0, 3, 1, 2) + 1) / 2.
            comparison = hcat(
                add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
                add_label(vcat(*rgb_pred), "Target (Prediction)"),
                add_label(vcat(*depth_pred), "Depth (Prediction)"),
                add_label(vcat(*render_normal), "Normal (Prediction)"),
            )

            comparison = torch.nn.functional.interpolate(
                comparison.unsqueeze(0), 
                scale_factor=0.5, 
                mode='bicubic', 
                align_corners=False
            ).squeeze(0)
            
            self.logger.log_image(
                "comparison nvs",
                [prep_image(add_border(comparison))],
                step=self.global_step,
                caption=batch["scene"],
            )
            
            

        if self.encoder_visualizer is not None:
            for k, image in self.encoder_visualizer.visualize(
                batch["context"], self.global_step
            ).items():
                self.logger.log_image(k, [prep_image(image)], step=self.global_step)
       

    def print_preview_metrics(self, metrics: dict[str, float | Tensor], methods: list[str] | None = None, overlap_tag: str | None = None) -> None:
        if getattr(self, "running_metrics", None) is None:
            self.running_metrics = metrics
            self.running_metric_steps = 1
        else:
            s = self.running_metric_steps
            self.running_metrics = {
                k: ((s * v) + metrics[k]) / (s + 1)
                for k, v in self.running_metrics.items()
            }
            self.running_metric_steps += 1

        if overlap_tag is not None:
            if getattr(self, "running_metrics_sub", None) is None:
                self.running_metrics_sub = {overlap_tag: metrics}
                self.running_metric_steps_sub = {overlap_tag: 1}
            elif overlap_tag not in self.running_metrics_sub:
                self.running_metrics_sub[overlap_tag] = metrics
                self.running_metric_steps_sub[overlap_tag] = 1
            else:
                s = self.running_metric_steps_sub[overlap_tag]
                self.running_metrics_sub[overlap_tag] = {k: ((s * v) + metrics[k]) / (s + 1)
                                                         for k, v in self.running_metrics_sub[overlap_tag].items()}
                self.running_metric_steps_sub[overlap_tag] += 1

        metric_list = ["psnr", "lpips", "ssim"]

        def print_metrics(runing_metric, methods=None):
            table = []
            if methods is None:
                methods = ['ours']

            for method in methods:
                row = [
                    f"{runing_metric[f'{metric}_{method}']:.3f}"
                    for metric in metric_list
                ]
                table.append((method, *row))

            headers = ["Method"] + metric_list
            table = tabulate(table, headers)
            print(table)

        print("All Pairs:")
        print_metrics(self.running_metrics, methods)
        if overlap_tag is not None:
            for k, v in self.running_metrics_sub.items():
                print(f"Overlap: {k}")
                print_metrics(v, methods)

    def configure_optimizers(self):
        new_params, new_param_names = [], []
        pretrained_params, pretrained_param_names = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            
            if "interm" in name:
                new_params.append(param)
                new_param_names.append(name)
            else:
                pretrained_params.append(param)
                pretrained_param_names.append(name)
        
        param_dicts = [
            {
                "params": new_params,
                "lr": self.optimizer_cfg.lr,
             },
            {
                "params": pretrained_params,
                "lr": self.optimizer_cfg.lr * self.optimizer_cfg.backbone_lr_multiplier,
            },
        ]
        optimizer = torch.optim.AdamW(param_dicts, lr=self.optimizer_cfg.lr, weight_decay=0.05, betas=(0.9, 0.95))
        warm_up_steps = self.optimizer_cfg.warm_up_steps
        warm_up = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            1 / warm_up_steps,
            1,
            total_iters=warm_up_steps,
        )
        
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=get_cfg()["trainer"]["max_steps"], eta_min=self.optimizer_cfg.lr * 0.1)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warm_up, lr_scheduler], milestones=[warm_up_steps])

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
