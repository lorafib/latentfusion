from ..decoder.decoder_volsdf import DecoderVolSDFCfg
from ..encoder.query3d import EncoderQuery3DCfg
from ..decoder.decoder_generic import NoDecoderCfg

from torch import nn
from .query3dnet import Query3DNet

MODELS = {
    "query3d": Query3DNet,
}

EncoderCfg = EncoderQuery3DCfg
DecoderCfg = DecoderVolSDFCfg | NoDecoderCfg


def get_model(encoder_cfg: EncoderCfg, decoder_cfg: DecoderCfg) -> nn.Module:
    return MODELS[encoder_cfg.name](encoder_cfg, decoder_cfg)
