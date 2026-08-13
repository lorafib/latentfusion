from typing import Optional

import huggingface_hub
import torch
import torch.nn as nn

from src.model.decoder.decoder_generic import NoDecoder, NoDecoderCfg
from src.model.decoder.decoder_volsdf import DecoderVolSDF, DecoderVolSDFCfg
from src.model.encoder.query3d import EncoderQuery3D, EncoderQuery3DCfg


class Query3DNet(nn.Module, huggingface_hub.PyTorchModelHubMixin):
    def __init__(
        self,
        encoder_cfg: EncoderQuery3DCfg,
        decoder_cfg: DecoderVolSDFCfg | NoDecoderCfg,
    ):
        super(Query3DNet, self).__init__()
        self.encoder_cfg = encoder_cfg
        self.decoder_cfg = decoder_cfg
        self.build_encoder(encoder_cfg)
        self.build_decoder(decoder_cfg)

    def build_encoder(self, encoder_cfg: EncoderQuery3DCfg):
        self.encoder = EncoderQuery3D(encoder_cfg)

    def build_decoder(self, decoder_cfg: DecoderVolSDFCfg | NoDecoderCfg):
        if decoder_cfg.name == "no_decoder":
            self.decoder = NoDecoder(decoder_cfg)
        elif decoder_cfg.name == "decoder_volsdf":
            self.decoder = DecoderVolSDF(decoder_cfg)
        else:
            raise ValueError(f"Unsupported decoder: {decoder_cfg.name}")

    @torch.no_grad()
    def inference(self, context_image: torch.Tensor):
        encoder_output = self.encoder(context_image, global_step=0, visualization_dump=None)
        return encoder_output.scene, encoder_output.pred_context_pose

    def forward(
        self,
        context_image: torch.Tensor,
        target_image: torch.Tensor | None,
        image_valid_mask: torch.Tensor | None,
        target_image_valid_mask: torch.Tensor | None,
        bbox: torch.Tensor | None,
        global_step: int = 0,
        visualization_dump: Optional[dict] = None,
        near: float = 0.01,
        far: float = 10.0,
    ):
        b, v, c, h, w = context_image.shape
        device = context_image.device
        encoder_output = self.encoder(
            context_image,
            image_valid_mask,
            bbox,
            global_step,
            visualization_dump=visualization_dump,
        )
        scene, pred_context_pose = encoder_output.scene, encoder_output.pred_context_pose
        output = self.decoder.forward(
            scene,
            pred_context_pose["extrinsic"],
            pred_context_pose["intrinsic"],
            torch.ones(1, v, device=device) * near,
            torch.ones(1, v, device=device) * far,
            (h, w),
            "depth",
        )
        return encoder_output, output
