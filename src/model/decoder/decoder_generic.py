from dataclasses import dataclass
from typing import Literal

import torch
from jaxtyping import Float
from torch import Tensor

from ..utils import print_shape
from .decoder import Decoder, DecoderOutput

DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]


@dataclass
class NoDecoderCfg:
    name: Literal["no_decoder"]


class NoDecoder(Decoder[NoDecoderCfg]):
    
    def __init__(
        self,
        cfg: NoDecoderCfg,
    ) -> None:
        super().__init__(cfg)
        

    def forward(
        self,
        scene,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics_norm: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        
        print("no decoder")        
                
        b_tgt, v_tgt, _, _ = extrinsics.shape
        # b_src, v_src, _, _ = scene[0].shape
        # assert (scene[0].shape[0] == b) and (scene[0].shape[1] == v), f"Scene tokens shape {scene[0].shape} does not match batch or view dimensions {b}, {v}"
        
        
        out_color = extrinsics.new_ones(b_tgt, v_tgt, 3, *image_shape) # (B, V, C, H, W)
        out_depth = extrinsics.new_ones(b_tgt, v_tgt,    *image_shape) # (B, V,    H, W)
        print_shape(out_depth, "out_depth")
        print_shape(out_color, "out_color")
        
        output = DecoderOutput(
            depth=out_depth, 
            color=out_color,
            alpha=torch.ones_like(out_depth),
            lod_rendering=None
        )
        
        return output
