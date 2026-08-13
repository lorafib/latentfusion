# From TRELLIS, modified. MIT - see src/model/upsampler/LICENSE.
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from .module_utils import zero_module, convert_module_to_f16, convert_module_to_f32
from . import sparse as sp
from .sparse_transformer_base import SparseTransformerBase, block_attn_config
from .sparse_elastic_mixin import SparseTransformerElasticMixin
from .sparse.transformer import SparseTransformerCrossBlock



class SparseSubdivideBlock3d(nn.Module):
    """
    A 3D subdivide block that can subdivide the sparse tensor.

    Args:
        channels: channels in the inputs and outputs.
        out_channels: if specified, the number of output channels.
        num_groups: the number of groups for the group norm.
    """
    def __init__(
        self,
        channels: int,
        resolution: int,
        out_channels: Optional[int] = None,
        num_groups: int = 32
    ):
        super().__init__()
        self.channels = channels
        self.resolution = resolution
        self.out_resolution = resolution * 2
        self.out_channels = out_channels or channels

        self.act_layers = nn.Sequential(
            sp.SparseGroupNorm32(num_groups, channels),
            sp.SparseSiLU()
        )

        self.sub = sp.SparseSubdivide()

        self.out_layers = nn.Sequential(
            sp.SparseConv3d(channels, self.out_channels, 3, indice_key=f"res_{self.out_resolution}"),
            sp.SparseGroupNorm32(num_groups, self.out_channels),
            sp.SparseSiLU(),
            zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3, indice_key=f"res_{self.out_resolution}")),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = sp.SparseConv3d(channels, self.out_channels, 1, indice_key=f"res_{self.out_resolution}")

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        """
        Apply the block to a Tensor, conditioned on a timestep embedding.

        Args:
            x: an [N x C x ...] Tensor of features.
        Returns:
            an [N x C x ...] Tensor of outputs.
        """
        h = self.act_layers(x)
        h = self.sub(h)
        x = self.sub(x)
        h = self.out_layers(h)
        h = h + self.skip_connection(x)
        return h


class SLatMeshDecoder(SparseTransformerBase):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        out_channels: Optional[int] = 101, # 101 is from default trellis
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
    ):
        super().__init__(
            in_channels=latent_channels,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.rep_config = representation_config
        self.out_channels = out_channels #? #self.mesh_extractor.feats_channels
        self.upsample = nn.ModuleList([
            SparseSubdivideBlock3d(
                channels=model_channels,
                resolution=resolution,
                out_channels=model_channels // 4
            ),
            SparseSubdivideBlock3d(
                channels=model_channels // 4,
                resolution=resolution * 2,
                out_channels=model_channels // 8
            )
        ])
        self.out_layer = sp.SparseLinear(model_channels // 8, self.out_channels)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        super().convert_to_fp16()
        self.upsample.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        super().convert_to_fp32()
        self.upsample.apply(convert_module_to_f32)

    def to_representation(self, x: sp.SparseTensor): # -> List[MeshExtractResult]:
        """
        Convert a batch of network outputs to 3D representations.

        Args:
            x: The [N x * x C] sparse tensor output by the network.

        Returns:
            list of representations
        """
        ret = []
        for i in range(x.shape[0]):
            mesh = self.mesh_extractor(x[i], training=self.training)
            ret.append(mesh)
        return ret

    def forward(self, x: sp.SparseTensor):# -> List[MeshExtractResult]:
        h = super().forward(x)
        for block in self.upsample:
            h = block(h)
        h = h.type(x.dtype)
        h = self.out_layer(h)
        return h #self.to_representation(h)


class CrossSLatMeshDecoder(SLatMeshDecoder):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        context_latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        out_channels: Optional[int] = 101, # 101 is from default trellis
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
    ):
        super().__init__(
            resolution = resolution,
            model_channels = model_channels,
            latent_channels = latent_channels,
            num_blocks = num_blocks,
            num_heads = num_heads,
            num_head_channels = num_head_channels,
            out_channels = out_channels,
            mlp_ratio = mlp_ratio,
            attn_mode = attn_mode,
            window_size = window_size,
            pe_mode = pe_mode,
            use_fp16 = use_fp16,
            use_checkpoint = use_checkpoint,
            qk_rms_norm = qk_rms_norm,
            representation_config = representation_config,
        )

        self.upsample = nn.ModuleList([
            SparseSubdivideBlock3d(
                channels=model_channels,
                resolution=resolution,
                out_channels=model_channels
            ),
            SparseSubdivideBlock3d(
                channels=model_channels,
                resolution=resolution * 2,
                out_channels=model_channels // 8
            )
        ])

        self.cross_blocks = nn.ModuleList([
            SparseTransformerCrossBlock(
                model_channels,
                context_latent_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode=attn_mode,
                window_size=window_size,
                shift_sequence=shift_sequence,
                shift_window=shift_window,
                serialize_mode=serialize_mode,
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                qk_rms_norm=self.qk_rms_norm,
            )
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in block_attn_config(self)
        ])

        self.proj_context_to_model_channels = nn.ModuleList([
            nn.Linear(context_latent_channels, model_channels)
            for _ in range(num_blocks)
        ])

        # self.resolution = resolution
        # self.rep_config = representation_config
        # self.out_channels = out_channels #? #self.mesh_extractor.feats_channels
        # self.upsample = nn.ModuleList([
        #     SparseSubdivideBlock3d(
        #         channels=model_channels,
        #         resolution=resolution,
        #         out_channels=model_channels // 4
        #     ),
        #     SparseSubdivideBlock3d(
        #         channels=model_channels // 4,
        #         resolution=resolution * 2,
        #         out_channels=model_channels // 8
        #     )
        # ])
        # self.out_layer = sp.SparseLinear(model_channels // 8, self.out_channels)



        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        super().convert_to_fp16()
        self.upsample.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        super().convert_to_fp32()
        self.upsample.apply(convert_module_to_f32)

    def to_representation(self, x: sp.SparseTensor): # -> List[MeshExtractResult]:
        """
        Convert a batch of network outputs to 3D representations.

        Args:
            x: The [N x * x C] sparse tensor output by the network.

        Returns:
            list of representations
        """
        ret = []
        for i in range(x.shape[0]):
            mesh = self.mesh_extractor(x[i], training=self.training)
            ret.append(mesh)
        return ret

    def forward(self, x: sp.SparseTensor, context: torch.Tensor):# -> List[MeshExtractResult]:
        # base forward but now with interleaved cross attn
        h = self.input_layer(x)
        h = self.upsample[0](h)
        if self.pe_mode == "ape":
            print("h", h.shape)
            print("x", x.shape)
            print("self.pos_embedder(h.coords[:, 1:])", self.pos_embedder(h.coords[:, 1:]).shape)
            h = h + self.pos_embedder(h.coords[:, 1:])
        h = h.type(self.dtype)
        for bi, (proj_context, cross_block, self_block) in enumerate(zip(self.proj_context_to_model_channels, self.cross_blocks, self.blocks)):
            # pc = proj_context(context)
            # context [b,n,c]
            pc = context
            max_context_limit = 10240
            if context.shape[1] > max_context_limit:
                if self.training:
                    indices = torch.randperm(context.size(1))[:max_context_limit]
                    pc = context[:, indices, :]
                else:
                    o = bi % len(self.blocks)
                    k = max(1, context.size(1) // max_context_limit)
                    pc = context[:, o::k, :][:,:max_context_limit]
            print(h.shape,h.feats.shape, pc.shape)
            h = cross_block(h, pc)
            # h = self_block(h) # we don't need this a sthe cross block contains also a self attention block

        for block in self.upsample[1:]:
            h = block(h)
        h = h.type(x.dtype)
        h = self.out_layer(h)

        return h #self.to_representation(h)


class ElasticSLatMeshDecoder(SparseTransformerElasticMixin, SLatMeshDecoder):
    """
    Slat VAE Mesh decoder with elastic memory management.
    Used for training with low VRAM.
    """
    pass


class ElasticCrossSLatMeshDecoder(SparseTransformerElasticMixin, CrossSLatMeshDecoder):
    """
    Slat VAE Mesh decoder with elastic memory management.
    Used for training with low VRAM.
    """
    pass
