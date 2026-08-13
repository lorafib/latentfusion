from dataclasses import dataclass
from typing import Literal, Any
from jaxtyping import Float
from torch import Tensor
import torch
from src.dataset.types import BatchedExample, BatchedViews
from src.model.decoder.decoder import DecoderOutput
from .loss import Loss


@dataclass
class LossMseCfg:
    weight: float
    data_mask: bool = True
    alpha_mask: bool = False
    alpha_should_be_out_of_volume_mask_and_sky_mask: bool = True


@dataclass
class LossMseCfgWrapper:
    mse: LossMseCfg


class LossMse(Loss[LossMseCfg, LossMseCfgWrapper]):
    def forward(
        self,
        prediction: DecoderOutput,
        batched_views: BatchedViews,
        scene,
        depth_dict: dict[str, Any] | None,
        global_step: int,
        mode: Literal["context", "target"]
    ) -> Float[Tensor, ""]:
        # Get alpha and valid mask from inputs
        alpha = prediction.alpha
        
        valid_mask = None
        if torch.any(batched_views['valid_mask']):
            valid_mask = batched_views['valid_mask']  #sky, bool
        else:
            valid_mask = torch.ones_like(alpha, device=alpha.device).bool()

        # # only for objaverse
        # if batched_views['valid_mask'].sum() > 0:
        #     valid_mask = batched_views['valid_mask']

        # Determine which mask to use based on config
        mask = torch.ones_like(alpha, device=alpha.device).bool()
        alpha_mask = torch.ones_like(alpha, device=alpha.device).bool()
        print(mask.shape, "mask")
        if self.cfg.data_mask:
            print("valid_mask_mse active", valid_mask.float().mean())
            mask = mask & valid_mask.squeeze(-1)
            alpha_mask = alpha_mask * valid_mask.squeeze(-1).float()
        elif self.cfg.alpha_mask:
            mask = mask & alpha 
            print(alpha, "alpha") 
        
        alpha_diff = 0.
        if self.cfg.alpha_should_be_out_of_volume_mask_and_sky_mask:
            alpha_diff = ((alpha - alpha_mask)**2).mean()
        
        # Rearrange and mask predicted and ground truth images
        pred_img = prediction.color.permute(0, 1, 3, 4, 2)[mask] 
        gt_img = batched_views["image"][:, batched_views["using_index"]].permute(0, 1, 3, 4, 2)[mask]

        delta = pred_img - gt_img

        return self.cfg.weight * torch.nan_to_num((delta**2).mean(), nan=0.0, posinf=0.0, neginf=0.0) + self.cfg.weight * alpha_diff
