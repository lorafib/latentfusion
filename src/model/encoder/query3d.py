import copy

# VGGT parts
import os
import sys
from dataclasses import dataclass
from typing import List, Literal, Optional
import math
import timeit
import torch
import torch.nn.functional as F
from einops import rearrange
from huggingface_hub import PyTorchModelHubMixin, hf_hub_download
from jaxtyping import Float
from safetensors.torch import load_file as load_safetensors_file
from src.dataset.shims.normalize_shim import apply_normalize_shim
from src.dataset.types import BatchedExample, DataShim

from src.model.encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.utils.geometry import get_rel_pos  # used for model hub
from torch import nn, Tensor

from src.utils.render_sdf import position_to_rgb
from src.utils.sdf_grid import SdfScene, VoxelGrid
from src.model.sdf_nvblox_wrapper import ESDF_UNKNOWN_DISTANCE

from ..utils import get_ray_map, sample_dense_volume, fuzzy_load_state_dict, catch_invalids_and_set_to_eye


from .encoder import Encoder, EncoderOutput

root_path = os.path.abspath(".")
sys.path.append(root_path)
from src.model.encoder.heads.head_modules import TransformerBlockCrossAttn, TransformerBlockSelfAttn
from src.model.encoder.vggt.models.vggt import VGGT
os.environ['ATTN_BACKEND'] = 'xformers' 
os.environ['SPCONV_ALGO'] = 'native'  
from src.model.upsampler.sparse_structure_decoder import SparseStructureDecoder
from src.model.upsampler.sparse_cross_decoder import ElasticCrossSLatMeshDecoder
from src.model.upsampler import sparse as sp
from src.model.upsampler.elastic_utils import LinearMemoryController

from src.model.sdf_nvblox_wrapper import _get_voxel_grid, DFQuery_Infos
inf = float("inf")


def _voxel_grid_scene_from_sdf(
    pred_sdf: Tensor,
    query_3d_vox: Tensor,
    world_min: Tensor,
    world_max: Tensor,
    color_3d: Tensor | None = None,
) -> SdfScene:
    pred_sdf = pred_sdf.float()
    if pred_sdf.ndim == 4:
        pred_sdf = pred_sdf[..., None]
    sdf_volume = pred_sdf[..., 0].unsqueeze(1).contiguous()

    world_min = world_min.to(device=pred_sdf.device, dtype=pred_sdf.dtype)
    world_max = world_max.to(device=pred_sdf.device, dtype=pred_sdf.dtype)
    if world_min.ndim == 1:
        world_min = world_min[None]
    if world_max.ndim == 1:
        world_max = world_max[None]

    if color_3d is None:
        denom = (world_max - world_min).clamp_min(1e-8)
        pos01 = (query_3d_vox.float() - world_min[:, None, None, None, :]) / denom[:, None, None, None, :]
        rgb_dhw3 = position_to_rgb(pos01.clamp(0.0, 1.0))
    else:
        rgb_dhw3 = color_3d.float()[..., :3].clamp(0.0, 1.0)

    rgb_volume = rgb_dhw3.permute(0, 4, 1, 2, 3).contiguous()
    return SdfScene(
        sdf=VoxelGrid(volume=sdf_volume, world_min=world_min, world_max=world_max),
        rgb=VoxelGrid(volume=rgb_volume, world_min=world_min, world_max=world_max),
        # No colour head means the rendered rgb is the positional debug colormap.
        color_is_positional_debug=color_3d is None,
    )





@dataclass
class EncoderQuery3DCfg:
    name: Literal["query3d"] # name must match the config file name!
    backbone_only: bool = False
    input_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    input_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    # Hugging Face repo id of the VGGT backbone. A local snapshot directory is
    # also accepted, but the offline path is meant to be served by the Hugging
    # Face cache (`HF_HOME` + `HF_HUB_OFFLINE=1`), not by editing this default.
    # The revision is pinned so an upstream re-upload cannot silently change the
    # weights the reference results were produced with.
    vggt_repo_id: str = "facebook/VGGT-1B"
    vggt_revision: str = "860abec7937da0a4c03c41d3c269c366e82abdf9"
    pred_head_type: Literal["depth", "point", "none"] = "depth"
    freeze_backbone: bool = True
    freeze_module: Literal[
        "all",
        "global",
        "frame",
        "patch_embed",
        "patch_embed+frame",
        "patch_embed+global",
        "global+frame",
        "None",
    ] = "None"
    lora: bool = False
    lora_all_blocks: bool = False
    intermediate_layer_idx: Optional[List[int]] = None
    
    # coord based 3d sampling-based model
    query_origin_mode: Literal["center", "lower_left_bottom", "bbox"] = "center"
    num_blocks:                 int = 8
    out_voxel_upsample:         int = 4 # 1 means no upsample, 3 means output of 3^3,...
    use_conv_upsample:          bool = False
    use_conv_color_upsample:    bool = False
    pretrained_voxel_upsample_repo: str = "microsoft/TRELLIS-image-large"
    pretrained_voxel_upsample_file: str = "ckpts/ss_dec_conv3d_16l8_fp16.safetensors"
    pretrained_voxel_upsample_revision: str = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
    num_attrib_3d_features:     int = 1
    learned_query_embedding:          bool =  True

    # voxelized structure
    tdf_query_grid_resolution: int = 16 # 22**3 ~~ 16 imgs 
    
    # decode to SDF grids or sparse SDF grids
    decode_to: Literal["sdf_only", "sdf_sparse", "sdf_sparse_multires"] = "sdf_only"
    sparsification_mode: Literal["sdf_quantile", "occ_quantile", "all"] | None = "sdf_quantile"
    sparsification_quantile: float = 0.20

    # decode to sparse sdf
    pretrained_trellis_sdf_decoder_repo: str = "microsoft/TRELLIS-image-large"
    pretrained_trellis_sdf_decoder_file: str = "ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16.safetensors"
    pretrained_trellis_sdf_decoder_revision: str = "25e0d31ffbebe4b5a97464dd851910efc3002d96"


def load_hub_state_dict(repo_id: str, filename: str, revision: str) -> dict:
    """Load a third-party weight file addressed by Hugging Face repo id.

    Downloads on first use and reads from the Hugging Face cache afterwards.
    On a cluster without internet, populate the cache from a login node and set
    `HF_HOME` plus `HF_HUB_OFFLINE=1`; see INSTALL.md. A local directory is not
    a separate code path here: point `HF_HOME` at the mirrored cache instead.

    `revision` is a required commit hash rather than an optional argument
    defaulting to `main`, so adding a weight without pinning it is a visible
    omission instead of a silent source of drift.
    """
    path = hf_hub_download(repo_id, filename, revision=revision)
    if path.endswith(".safetensors"):
        return load_safetensors_file(path)
    return torch.load(path, map_location="cpu")


def rearrange_head(feat, patch_size, H, W):
    B = feat.shape[0]
    feat = feat.transpose(-1, -2).view(B, -1, H // patch_size, W // patch_size)
    feat = F.pixel_shuffle(feat, patch_size)  # B,D,H,W
    feat = rearrange(feat, "b d h w -> b (h w) d")
    return feat


class EncoderQuery3D(Encoder[EncoderQuery3DCfg]):
    embed_dim: int = 2048 # from vggt backbone
    patch_size: int = 14 # from vggt backbone

    def __init__(self, cfg: EncoderQuery3DCfg) -> None:
        super().__init__(cfg)
        ''' Importantly, like in DUSt3R [129], the point
            maps are viewpoint invariant, meaning that the 3D points
            Pi(y) are defined in the coordinate system of the first 
            camera g1, which we take as the world reference frame.
            (from the VGGt paper)
        ''' 
        
        model_full = VGGT.from_pretrained(cfg.vggt_repo_id, revision=cfg.vggt_revision)
        
        self.aggregator = model_full.aggregator.to(torch.bfloat16)
        print("num blocks vggt", self.aggregator.depth)
        print("aa block size",  self.aggregator.aa_block_num)
        print("aa block nums",  self.aggregator.aa_block_size)
        print("get intermediate layers", model_full.depth_head.intermediate_layer_idx)
        print("get intermediate layers", model_full.point_head.intermediate_layer_idx)
        
        self.freeze_backbone = cfg.freeze_backbone

        self.camera_head = model_full.camera_head
        if self.cfg.pred_head_type == "depth":
            self.depth_head = model_full.depth_head
        else:
            self.point_head = model_full.point_head

        if self.cfg.lora:
            model_full.apply_lora(lora_all_blocks=self.cfg.lora_all_blocks)

        if self.freeze_backbone:
            # Freeze backbone components
            if self.cfg.pred_head_type == "depth":
                for module in [self.aggregator, self.camera_head, self.depth_head]:
                    for param in module.parameters():
                        param.requires_grad = False
            else:
                for module in [self.aggregator, self.camera_head, self.point_head]:
                    for param in module.parameters():
                        param.requires_grad = False
        else:
            # aggregator freeze
            freeze_module = self.cfg.freeze_module
            if freeze_module == "None":
                pass

            elif freeze_module == "all":
                for param in self.aggregator.parameters():
                    param.requires_grad = False

            else:
                module_pairs = {
                    "patch_embed+frame": ["patch_embed", "frame"],
                    "patch_embed+global": ["patch_embed", "global"],
                    "global+frame": ["global", "frame"],
                }

                if freeze_module in module_pairs:
                    for name, param in self.aggregator.named_parameters():
                        if any(m in name for m in module_pairs[freeze_module]):
                            param.requires_grad = False
                else:
                    for name, param in self.named_parameters():
                        param.requires_grad = freeze_module not in name

        self.backbone_dec_blocks = torch.nn.ModuleList([
            TransformerBlockCrossAttn(
                dim=EncoderQuery3D.embed_dim, # from vggt,
                head_dim=64 # default according to crossattn block
            ) for _ in range(self.cfg.num_blocks)
        ])
        self.volume_dec_blocks = torch.nn.ModuleList([
            TransformerBlockSelfAttn(
                dim=EncoderQuery3D.embed_dim, # from vggt,
                head_dim=64 # default according to crossattn block
            ) for _ in range(self.cfg.num_blocks)
        ])
        
        self.coord_embed = torch.nn.Linear(
            in_features=6 if self.cfg.query_origin_mode == "bbox" else 3, 
            out_features=EncoderQuery3D.embed_dim
        )
        
        # projections for skip connection from first pass through aggregated_tokens_list to second pass
        attrib_3d_heads_list = [ # extract intermediate results
            torch.nn.Linear(
                in_features=EncoderQuery3D.embed_dim,
                out_features=EncoderQuery3D.embed_dim
            ) for _ in range(2)
        ]
        
        
        # final head
        self.last_embed_dim = EncoderQuery3D.embed_dim
        if (self.cfg.use_conv_upsample and self.cfg.out_voxel_upsample == 4) or (self.cfg.use_conv_upsample and self.cfg.decode_to == "sdf_sparse_multires"):
            conv_upsampler = SparseStructureDecoder( # this is a conv upsampler
                out_channels=self.cfg.num_attrib_3d_features,
                num_res_blocks=2,
                latent_channels=self.last_embed_dim,
                channels=[512,128,32]
            )
            fuzzy_load_state_dict(conv_upsampler, load_hub_state_dict(
                self.cfg.pretrained_voxel_upsample_repo,
                self.cfg.pretrained_voxel_upsample_file,
                self.cfg.pretrained_voxel_upsample_revision,
            ))
            conv_upsampler.use_fp16 = False
            attrib_3d_heads_list = attrib_3d_heads_list + [conv_upsampler]
            if self.cfg.use_conv_color_upsample:
                self.conv_color_upsampler = SparseStructureDecoder( # this is a conv upsampler
                    out_channels=3,
                    num_res_blocks=2,
                    latent_channels=self.last_embed_dim,
                    channels=[512,128,32]
                )  
            
        else:
            attrib_3d_heads_list = attrib_3d_heads_list + [
                torch.nn.Linear(
                    in_features=self.last_embed_dim,
                    out_features=self.cfg.num_attrib_3d_features*self.cfg.out_voxel_upsample**3
                )
            ]
        
        self.attrib_3d_heads = torch.nn.ModuleList(attrib_3d_heads_list)
        
        self.learned_query = torch.nn.ModuleDict()
        # hack to get checkpoint that's trained on 16 using an upsampled version
        self.learned_query[f"16"] = torch.nn.Embedding(16**3, EncoderQuery3D.embed_dim)
        self.learned_query[f"{self.cfg.tdf_query_grid_resolution}"] = torch.nn.Embedding(
                self.cfg.tdf_query_grid_resolution**3,
                EncoderQuery3D.embed_dim
            )
        
        self.low_res_occupancy = nn.Sequential(
            nn.Linear(EncoderQuery3D.embed_dim, 1),
            nn.Sigmoid()
        )
        
        
        if "sdf_sparse" in self.cfg.decode_to:
            assert self.cfg.out_voxel_upsample == 4 or self.cfg.out_voxel_upsample == 8, f"this branch is not implemented for {self.cfg.out_voxel_upsample}"
            self.embed_size_appearance_decoding = 32
            sparse_sdf_decoder = ElasticCrossSLatMeshDecoder(
                latent_channels= EncoderQuery3D.embed_dim, # input channels
                context_latent_channels = 2048, # 128 + self.embed_size_appearance_decoding, #128 from pts3d out_channtels
                resolution=16,
                out_channels=self.embed_size_appearance_decoding,
                model_channels=256,
                num_blocks=4,
                num_heads= 8,
                mlp_ratio= 4,
                attn_mode= "swin",
                window_size= 8,
            )
            
            # The pretrained TRELLIS SDF decoder weights are deliberately not loaded:
            # they only fit the original attention blocks (model_channels==7xx and the
            # "blocks" naming), not this configuration.
            self.sparse_sdf_decoder = sparse_sdf_decoder
            self.sparse_sdf_decoder.use_fp16 = True # as in train configs  
            
            if isinstance(sparse_sdf_decoder, ElasticCrossSLatMeshDecoder):
                self.sparse_sdf_decoder.register_memory_controller(LinearMemoryController(target_ratio=0.25)) 
                
            if "multires" in self.cfg.decode_to:
                # combine pointmap head features with img features to infuse appearance         
                # recycled dpt head to get "near" 3d infos per image patch 
                self.pts3d_feat_head = copy.deepcopy(model_full.point_head).to(torch.bfloat16)
                self.pts3d_feat_head.feature_only = True
                for param in self.pts3d_feat_head.parameters():
                    param.requires_grad = True
            
                self.appearance_embed = nn.Sequential(
                    nn.Conv2d(3, self.embed_size_appearance_decoding, EncoderQuery3D.patch_size, EncoderQuery3D.patch_size), # per pixel dense features
                    nn.ReLU(),
                    nn.Conv2d(self.embed_size_appearance_decoding, self.embed_size_appearance_decoding, 1, 1, 0), # per pixel dense features
                )
                self.geom_feat_upsampler = SparseStructureDecoder(
                    out_channels=self.embed_size_appearance_decoding,
                    num_res_blocks_middle=1,
                    num_res_blocks=1, #int(math.log2(self.cfg.out_voxel_upsample)),
                    latent_channels=self.last_embed_dim,
                    channels=[512,128,64]
                )
                mutlti_res_to_out_list = [
                        nn.Conv3d(
                                2*self.embed_size_appearance_decoding,
                                out_channels=self.embed_size_appearance_decoding//2,
                                kernel_size=1),
                ]
                
                if self.cfg.out_voxel_upsample == 8:
                    mutlti_res_to_out_list += [ 
                        nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False),
                        nn.ReLU(),
                        nn.Conv3d(
                                self.embed_size_appearance_decoding//2,
                                self.embed_size_appearance_decoding//2,
                                kernel_size=3, 
                                padding=1, 
                                padding_mode="reflect"),
                        
                    ] 
                mutlti_res_to_out_list += [ 
                    nn.ReLU(),
                    nn.Conv3d(
                            self.embed_size_appearance_decoding//2,
                            out_channels=4, # HACK for now
                            kernel_size=3, 
                            padding=1, 
                            padding_mode="reflect")
                ]
                self.mutlti_res_to_out = nn.Sequential(*mutlti_res_to_out_list)


    def init_learned_query_from_pretrainedlowerres(self, device):
        # hack for eval purposes
        if not hasattr(self, "loaded_chkpt"): # model.loaded_chkpt is set in fuzzy_load_state_dict, utils.py
            q = self.learned_query[f"16"](torch.arange(16**3, device=device))
            scale_by = self.cfg.tdf_query_grid_resolution / 16.0

            # Rearrange q to voxel grid
            q = rearrange(q, "(b d h w) c -> b d h w c", b=1, d=16, h=16, w=16)

            # Rescale to self.cfg.tdf_query_grid_resolution^3
            q = F.interpolate(
                q.permute(0, 4, 1, 2, 3),  # Rearrange to (B, C, D, H, W) for interpolation
                size=self.cfg.tdf_query_grid_resolution,
                mode="trilinear",
                align_corners=False,
            ).permute(0, 2, 3, 4, 1)  # Rearrange back to (B, D, H, W, C)

            # Rearrange back to flat tensor
            self.learned_query[f"{self.cfg.tdf_query_grid_resolution}"] = torch.nn.Embedding(
                self.cfg.tdf_query_grid_resolution**3,
                EncoderQuery3D.embed_dim,
                device=device,
            )
            q = q.detach()
            q = rearrange(q, "b d h w c -> (b d h w) c")
            self.learned_query[f"{self.cfg.tdf_query_grid_resolution}"].weight.data.copy_(q)

    def normalize_pts3d(self, pts3ds, valid_masks, original_extrinsics=None):
        # normalize pts_all
        B = pts3ds.shape[0]
        pts3d_norms = []
        scale_factors = []
        for bs in range(B):
            pts3d, valid_mask = pts3ds[bs], valid_masks[bs]
            if original_extrinsics is not None:
                camera_c2w = original_extrinsics[bs]
                first_camera_w2c = (
                    camera_c2w[0].inverse().unsqueeze(0).repeat(pts3d.shape[0], 1, 1)
                )

                pts3d_homo = torch.cat(
                    [pts3d, torch.ones_like(pts3d[:, :, :, :1])], dim=-1
                )
                transformed_pts3d = torch.bmm(
                    first_camera_w2c, pts3d_homo.flatten(1, 2).transpose(1, 2)
                ).transpose(1, 2)[..., :3]
                scene_scale = torch.norm(
                    transformed_pts3d.flatten(0, 1)[valid_mask.flatten(0, 2).bool()],
                    dim=-1,
                ).mean()
            else:
                transformed_pts3d = pts3d[valid_mask]
                dis = transformed_pts3d.norm(dim=-1)
                scene_scale = dis.mean().clip(min=1e-8)
            # pts3d_norm[bs] = pts3d[bs] / scene_scale
            pts3d_norms.append(pts3d / scene_scale)
            scale_factors.append(scene_scale)
        return torch.stack(pts3d_norms, dim=0), torch.stack(scale_factors, dim=0)

    def align_pts_all_with_pts3d(
        self, pts_all, pts3d, valid_mask, original_extrinsics=None
    ):
        # align pts_all with pts3d
        B = pts_all.shape[0]

        # follow vggt's normalization implementation
        pts3d_norm, scale_factor = self.normalize_pts3d(
            pts3d, valid_mask, original_extrinsics
        )  # check if this is correct
        pts_all = pts_all * scale_factor.view(B, 1, 1, 1, 1)

        return pts_all

    def pad_tensor_list(self, tensor_list, pad_shape, value=0.0):
        padded = []
        for t in tensor_list:
            pad_len = pad_shape[0] - t.shape[0]
            if pad_len > 0:
                padding = torch.full(
                    (pad_len, *t.shape[1:]), value, device=t.device, dtype=t.dtype
                )
                t = torch.cat([t, padding], dim=0)
            padded.append(t)
        return torch.stack(padded)

        # img_feat: B*V, C, H, W
        # pts3d: B*V, 3, H, W
        V, C, H, W = img_feat.shape
        pts3d_flatten = pts3d.permute(0, 2, 3, 1).flatten(0, 2)

        unique_voxels, inverse_indices, counts = torch.unique(
            voxel_indices, dim=0, return_inverse=True, return_counts=True
        )

        # Flatten confidence scores and features
        conf_flat = conf.flatten()  # [B*V*N]
        anchor_feats_flat = img_feat.permute(0, 2, 3, 1).flatten(0, 2)  # [B*V*N, ...]

        # Compute softmax weights per voxel
        conf_voxel_max, _ = scatter_max(conf_flat, inverse_indices, dim=0)
        conf_exp = torch.exp(conf_flat - conf_voxel_max[inverse_indices])
        voxel_weights = scatter_add(
            conf_exp, inverse_indices, dim=0
        )  # [num_unique_voxels]
        weights = (conf_exp / (voxel_weights[inverse_indices] + 1e-6)).unsqueeze(
            -1
        )  # [B*V*N, 1]

        # Compute weighted average of positions and features
        weighted_pts = pts3d_flatten * weights
        weighted_feats = anchor_feats_flat.squeeze(1) * weights

        # Aggregate per voxel
        voxel_pts = scatter_add(
            weighted_pts, inverse_indices, dim=0
        )  # [num_unique_voxels, 3]
        voxel_feats = scatter_add(
            weighted_feats, inverse_indices, dim=0
        )  # [num_unique_voxels, feat_dim]

        return voxel_pts, voxel_feats
    
    def sample_dense_feat_cache(self,     
                bbox_mins, bbox_maxs,
                pts_world: torch.Tensor,  # [B,N,3]
            ) -> torch.Tensor:
        
        sampled_feats =  sample_dense_volume(
                bbox_mins, bbox_maxs,
                self.dense_feat_cache,    # [B,C,D,H,W]
                pts_world)              # [B,N,3]
                # -> returns # [B,N,C]
        
        sampled_vals = self.multi_res_final_out(sampled_feats) #-> b, d,h,w,c
        
        sampled_vals = sampled_vals[...,:self.cfg.num_attrib_3d_features]
        
        return sampled_vals


    def forward(
        self,
        image: torch.Tensor,
        image_valid_mask: torch.Tensor | None,
        bbox: dict | None, 
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
    ) -> EncoderOutput:
        device = image.device
        b, v, _, h, w = image.shape
        # set the query params from the dataset bbox
        df_resolution = self.cfg.tdf_query_grid_resolution*self.cfg.out_voxel_upsample
        df_infos = DFQuery_Infos(
            bbox["mins"], bbox["maxs"], bbox["ranges"], 
            df_resolution,
            (bbox["ranges"][:,0]/df_resolution).view(b,1),
            "not_defined"
        )

        query_3d_vox_base = _get_voxel_grid(device, b, self.cfg.tdf_query_grid_resolution, df_infos.bbox_mins, df_infos.bbox_maxs, coords_at_center=True)
        query_3d_vox_upsampled = _get_voxel_grid(device, b, df_infos.query_vox_resolution, df_infos.bbox_mins, df_infos.bbox_maxs, coords_at_center=True)


        self.init_learned_query_from_pretrainedlowerres(device)
        start = timeit.default_timer()
        if self.freeze_backbone: 
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    aggregated_tokens_list, patch_start_idx = self.aggregator(
                        image.to(torch.bfloat16),
                        intermediate_layer_idx=self.cfg.intermediate_layer_idx,
                    )
        else:
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                start = timeit.default_timer()
                aggregated_tokens_list, patch_start_idx = self.aggregator(
                    image.to(torch.bfloat16),
                    intermediate_layer_idx=self.cfg.intermediate_layer_idx,
                )
        print("aggregator time:", timeit.default_timer() -start, "freeze backbone", self.freeze_backbone)

        with torch.amp.autocast("cuda", enabled=False):
            pred_pose_enc_list = self.camera_head(aggregated_tokens_list)
            last_pred_pose_enc = pred_pose_enc_list[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(
                last_pred_pose_enc, image.shape[-2:]
            )  # only for debug

            
            if self.cfg.pred_head_type == "point":
                pts_all, pts_conf = self.point_head(
                    aggregated_tokens_list,
                    images=image,
                    patch_start_idx=patch_start_idx,
                )
            elif self.cfg.pred_head_type == "depth":
                depth_map, depth_conf = self.depth_head(
                    aggregated_tokens_list,
                    images=image,
                    patch_start_idx=patch_start_idx,
                )
                pts_all = batchify_unproject_depth_map_to_point_map(
                    depth_map, extrinsic, intrinsic
                )
            elif self.cfg.pred_head_type == "none":
                depth_map, depth_conf = torch.ones(b,v,h,w, device=device), torch.ones(b,v,h,w, device=device)
            else:
                raise ValueError(f"Invalid pred_head_type: {self.cfg.pred_head_type}")

            conf_valid_mask = torch.ones_like(depth_conf, dtype=torch.bool)

        extrinsic_padding = (
            torch.tensor([0, 0, 0, 1], device=device, dtype=extrinsic.dtype)
            .view(1, 1, 1, 4)
            .repeat(b, v, 1, 1)
        )
        intrinsic_normalized = intrinsic.clone()  # Create a new tensor
        intrinsic_normalized = torch.stack(
            [intrinsic[:, :, 0] / w, intrinsic[:, :, 1] / h, intrinsic[:, :, 2]], dim=2
        )
        
        if self.cfg.backbone_only:
            c2w = torch.cat([extrinsic, extrinsic_padding], dim=2)
            c2w = catch_invalids_and_set_to_eye(c2w)
            c2w = c2w.inverse()
            
            placeholder = torch.full((b,df_resolution, df_resolution, df_resolution, self.cfg.num_attrib_3d_features), ESDF_UNKNOWN_DISTANCE, device=device)
            
            return EncoderOutput(
                scene=aggregated_tokens_list,
                pred_pose_enc_list=pred_pose_enc_list, # WARNING: this is w2c 
                pred_context_pose=dict(
                    extrinsic=c2w,# WARNING: this is c2w
                    intrinsic=intrinsic_normalized,
                ),
                attrib_3d_dict=dict(out_attribs_3d=placeholder, query_3d=query_3d_vox_upsampled, gt_df=None),
                depth_dict=dict(depth=depth_map, conf_valid_mask=conf_valid_mask, pred_pose_enc_list=pred_pose_enc_list),
                infos={"df_infos": df_infos},
            )
        
        
        # actual 3d query net execution
        query_3d = query_3d_vox_base.flatten(1,3) # (B, D, H, W, 3|6) --> (B, Q, 3|6)
        
        # encode to quer tokens
        x = self.coord_embed(query_3d)  # (B, Q, 3|6) -> (B, Q, embed_dim)
        
        
        # get agnostic query    
        if self.cfg.learned_query_embedding:
            # if training
            q = self.learned_query[f"{self.cfg.tdf_query_grid_resolution}"](
                torch.arange(self.cfg.tdf_query_grid_resolution**3, device=x.device))
                
            
            x = x + q
        
        # apply cross attetntion blocks
        assert self.cfg.num_blocks % len(aggregated_tokens_list) == 0, f"Number of blocks {self.cfg.num_blocks} must be divisible by the number of scenes {len(aggregated_tokens_list)}"
        list_x: list[torch.Tensor] = []
        for i, (cross_block, self_block) in enumerate(zip(self.backbone_dec_blocks, self.volume_dec_blocks)):
            scene_tokens = rearrange(aggregated_tokens_list[i%len(aggregated_tokens_list)], "b v p c -> b (v p) c", b=b, v=v)
            x = torch.utils.checkpoint.checkpoint(cross_block, (x, scene_tokens), use_reentrant=False)
            x = torch.utils.checkpoint.checkpoint(self_block, x, use_reentrant=False)
            list_x.append(x)
        
        # skip connection from first pass through aggregated_tokens_list to second pass
        for xi, attrib_head in zip([list_x[len(aggregated_tokens_list)//2], list_x[-1]] , self.attrib_3d_heads[:2]):
            x = x + attrib_head(xi)
        
        feats_before_sdf_head = x.clone()  
        feats_before_sdf_head = feats_before_sdf_head.permute(0,2,1) # b, n, c -> b, c, n 
        feats_before_sdf_head = rearrange(feats_before_sdf_head, "b c (d h w) -> b c d h w",
                        d=self.cfg.tdf_query_grid_resolution, h=self.cfg.tdf_query_grid_resolution, w=self.cfg.tdf_query_grid_resolution,
                        c=self.last_embed_dim
                ) 
        
        occ = self.low_res_occupancy(feats_before_sdf_head.permute(0,2,3,4,1))
        occ = occ.float()
        # upsample occ for loss
        highres_occ = F.interpolate(
            occ.permute(0, 4, 1, 2, 3),  # Rearrange to (B, C, D, H, W) for interpolation
            scale_factor=self.cfg.out_voxel_upsample,
            mode="trilinear",
            align_corners=False,
        ).permute(0, 2, 3, 4, 1)  # Rearrange back to (B, D, H, W, C)
        

        out_color_3d = None
        if self.cfg.out_voxel_upsample > 1:
            if (self.cfg.use_conv_upsample and self.cfg.out_voxel_upsample == 4) or (self.cfg.use_conv_upsample and self.cfg.decode_to == "sdf_sparse_multires"):
                # conv upsampler
                out_attribs_3d = self.attrib_3d_heads[-1](feats_before_sdf_head)
                out_attribs_3d = out_attribs_3d.permute(0,2,3,4,1) # "b c (d u1) (h u2) (w u3) -> b (d u1) (h u2) (w u3) c"

                if self.cfg.use_conv_color_upsample:
                    out_color_3d = self.conv_color_upsampler(feats_before_sdf_head)                
                    out_color_3d = out_color_3d.permute(0,2,3,4,1) # "b c (d u1) (h u2) (w u3) -> b (d u1) (h u2) (w u3) c"
            else:
                
                x = self.attrib_3d_heads[-1](x)
                out_attribs_3d = rearrange(x, "b (d h w) (c u1 u2 u3) -> b (d u1) (h u2) (w u3) c",
                                        d=self.cfg.tdf_query_grid_resolution, h=self.cfg.tdf_query_grid_resolution, w=self.cfg.tdf_query_grid_resolution,
                    u1=self.cfg.out_voxel_upsample, u2=self.cfg.out_voxel_upsample, u3=self.cfg.out_voxel_upsample,
                    c=self.cfg.num_attrib_3d_features
                )
        else:
            x = self.attrib_3d_heads[-1](x)
            out_attribs_3d = x.reshape(*query_3d_vox_base.shape[:-1],self.cfg.num_attrib_3d_features)
            
        out_attribs_3d = out_attribs_3d.to(torch.float32) # no activation needed, but seems to be output in fp16?
        
        if self.cfg.decode_to == "sdf_only":
            c2w = torch.cat([extrinsic, extrinsic_padding], dim=2)
            c2w = catch_invalids_and_set_to_eye(c2w)
            c2w = c2w.inverse()

            if self.cfg.num_attrib_3d_features == 4: # we also have color
                out_color_3d = torch.sigmoid(out_attribs_3d[...,1:])
                out_attribs_3d = out_attribs_3d[...,:1]
                
            out_attribs_3d = out_attribs_3d.to(torch.float32)
        

            attrib_3d_dict=dict(out_attribs_3d=out_attribs_3d, query_3d=query_3d_vox_upsampled, gt_df=None, feats_3d=feats_before_sdf_head, occupancy=highres_occ)
            if not out_color_3d is None:
                attrib_3d_dict["color3d"] = out_color_3d.to(torch.float32)
                
            
            scene = _voxel_grid_scene_from_sdf(
                out_attribs_3d,
                query_3d_vox_upsampled,
                df_infos.bbox_mins,
                df_infos.bbox_maxs,
                attrib_3d_dict.get("color3d"),
            )

            return EncoderOutput(
                scene=scene,
                pred_pose_enc_list=pred_pose_enc_list, # WARNING: this is w2c 
                pred_context_pose=dict(
                    extrinsic=c2w,# WARNING: this is c2w
                    intrinsic=intrinsic_normalized,
                ),
                attrib_3d_dict=attrib_3d_dict,
                depth_dict=dict(depth=depth_map, conf_valid_mask=conf_valid_mask, pred_pose_enc_list=pred_pose_enc_list),
                infos={"df_infos": df_infos},
            )
        
        elif "sdf_sparse" in self.cfg.decode_to:
            
            
            x = feats_before_sdf_head.permute(0,2,3,4,1)
            cur_vox_size = x.shape[1]
            # TODO x = reshaped version of feats_before_sdf_head
            
            # -----------
            # sparsify
            if self.cfg.sparsification_mode == "sdf_quantile":
                
                if out_attribs_3d.shape[1:4] != x.shape[1:4]:
                    out_attribs_3d = F.interpolate(
                        out_attribs_3d.permute(0, 4, 1, 2, 3),
                        size=x.shape[1:4],
                        mode="trilinear",
                        align_corners=False,
                    ).permute(0, 2, 3, 4, 1)
                
                # quantile based sdf thresholding
                sdf_threshold = torch.quantile(out_attribs_3d.abs().flatten(1,-1), self.cfg.sparsification_quantile, dim=-1, keepdim=True) # [b,1]
                coords = torch.argwhere(out_attribs_3d[...,0].abs() < sdf_threshold.view(b,1,1,1)).int()
                x = x[coords[:,0], coords[:,1], coords[:,2], coords[:,3]]
            elif self.cfg.sparsification_mode == "occ_quantile":

                 # quantile based sdf thresholding
                occ_threshold = torch.quantile(occ.flatten(1,-1), 1.-self.cfg.sparsification_quantile, dim=-1, keepdim=True) # [b,1]
                coords = torch.argwhere(occ[...,0] > occ_threshold.view(b,1,1,1)).int()
                x = x[coords[:,0], coords[:,1], coords[:,2], coords[:,3]]
            
            elif self.cfg.sparsification_mode == "all":
                
                x = x.reshape(-1, x.shape[-1])
                total = b * cur_vox_size**3 
                idx = torch.arange(total, device=x.device, dtype=torch.int64)
                hw = cur_vox_size**2
                dhw = cur_vox_size * hw
                b_idx = idx // dhw
                d_idx = (idx // hw) % cur_vox_size
                h_idx = (idx // cur_vox_size) % cur_vox_size
                w_idx = idx % cur_vox_size
                coords = torch.stack((b_idx, d_idx, h_idx, w_idx), dim=1).int()
                
            structured_sparse_x = sp.SparseTensor(
                feats=x,
                coords=coords,
            )
            bb_feats = torch.cat(aggregated_tokens_list, dim=1) # b v p c
            bb_feats = rearrange(bb_feats, "b v p c -> b (v p) c")
            
            args = [structured_sparse_x, bb_feats] if isinstance(self.sparse_sdf_decoder, ElasticCrossSLatMeshDecoder) else [ structured_sparse_x] 
            sparse_sdf_tensor = self.sparse_sdf_decoder(*args)
            
            if "multires" in self.cfg.decode_to:
                lowres_feats = self.geom_feat_upsampler(feats_before_sdf_head)
                highres_feats = out_attribs_3d.new_zeros(b, lowres_feats.shape[2], lowres_feats.shape[2], lowres_feats.shape[2], self.embed_size_appearance_decoding, dtype=torch.bfloat16)
                highres_feats[sparse_sdf_tensor.coords[:,0], sparse_sdf_tensor.coords[:,1], sparse_sdf_tensor.coords[:,2], sparse_sdf_tensor.coords[:,3]] = sparse_sdf_tensor.feats
                highres_feats = highres_feats.permute(0,4,1,2,3)# -> [b,c,d,h,w]

                dense_out_attribs = self.mutlti_res_to_out(torch.cat([lowres_feats, highres_feats], dim=1))
                dense_out_attribs = dense_out_attribs.permute(0,2,3,4,1)# -> [b,d,h,w,c]
                dense_out_attribs = dense_out_attribs[...,0:self.cfg.num_attrib_3d_features]
                
                assert (sparse_sdf_tensor.feats.shape[0] / (b*df_resolution**3) < self.cfg.sparsification_quantile+0.03), f"{sparse_sdf_tensor.feats.shape[0] / (b*df_resolution**3)} vs {self.cfg.sparsification_quantile}"
            
            else:
                if self.cfg.sparsification_mode == "all":
                    dense_out_attribs = sparse_sdf_tensor.dense()
                    # for now simply grab first channel and call it a day 
                    dense_out_attribs = dense_out_attribs[...,0:self.cfg.num_attrib_3d_features]
                else:
                    dense_out_attribs = out_attribs_3d.new_full((b, df_resolution, df_resolution, df_resolution, self.cfg.num_attrib_3d_features), 
                                                fill_value=ESDF_UNKNOWN_DISTANCE, dtype=torch.bfloat16)
                    dense_out_attribs[sparse_sdf_tensor.coords[:,0], sparse_sdf_tensor.coords[:,1], sparse_sdf_tensor.coords[:,2], sparse_sdf_tensor.coords[:,3]] = sparse_sdf_tensor.feats[:,0:1]

            if self.cfg.num_attrib_3d_features == 4: # we also have color
                dense_out_color = torch.sigmoid(dense_out_attribs[...,1:])
                dense_out_attribs = dense_out_attribs[...,:1]
            out_attribs_3d = dense_out_attribs.to(torch.float32)
            
            c2w = torch.cat([extrinsic, extrinsic_padding], dim=2)
            c2w = catch_invalids_and_set_to_eye(c2w)
            c2w = c2w.inverse()
                
            
            attrib_3d_dict=dict(out_attribs_3d=out_attribs_3d, query_3d=query_3d_vox_upsampled, gt_df=None, feats_3d=feats_before_sdf_head, occupancy=highres_occ)
            if self.cfg.num_attrib_3d_features == 4:  # we also have color
                attrib_3d_dict["color3d"] = dense_out_color 
            scene = _voxel_grid_scene_from_sdf(
                out_attribs_3d,
                query_3d_vox_upsampled,
                df_infos.bbox_mins,
                df_infos.bbox_maxs,
                attrib_3d_dict.get("color3d"),
            )

            return EncoderOutput(
                scene=scene,
                pred_pose_enc_list=pred_pose_enc_list, # WARNING: this is w2c 
                pred_context_pose=dict(
                    extrinsic=c2w,# WARNING: this is c2w
                    intrinsic=intrinsic_normalized,
                ),
                attrib_3d_dict=attrib_3d_dict,
                depth_dict=dict(depth=depth_map, conf_valid_mask=conf_valid_mask, pred_pose_enc_list=pred_pose_enc_list),
                infos={"df_infos": df_infos},
            )
            
        raise ValueError(f"Unsupported decode_to value: {self.cfg.decode_to}")

    def get_data_shim(self) -> DataShim:
        def data_shim(batch: BatchedExample) -> BatchedExample:
            batch = apply_normalize_shim(
                batch,
                self.cfg.input_mean,
                self.cfg.input_std,
            )

            return batch

        return data_shim
