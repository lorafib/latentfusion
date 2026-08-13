from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from .decoder import Decoder, DecoderOutput
from ...utils.render_sdf import RenderConfig, render_view
from ...utils.sdf_grid import SdfScene

DepthRenderingMode = Literal["depth", "disparity", "relative_disparity", "log"]


@dataclass
class DecoderVolSDFCfg:
    name: Literal["decoder_volsdf"]
    background_color: list[float]
    n_samples: int = 192
    progress: float = 0.75 # NOTE these can only be set here! :(
    inv_s: float = 80.0 # NOTE these can only be set here! :(
    downsample: int = 4
    # Opt in to rendering `position_to_rgb` of the voxel centres as if it were appearance.
    # Only meaningful for deliberate debug runs: with `num_attrib_3d_features: 1` the
    # encoder has no colour head, so a photometric loss would compare a positional
    # colormap against photographs and back-propagate that through the geometry alone.
    allow_positional_debug_color: bool = False
    # Narrow near/far to the SDF grid's bounding box before sampling. Off by default: the
    # released weights were not trained with it and it visibly changes the render.
    clip_to_bbox: bool = False


class DecoderVolSDF(Decoder[DecoderVolSDFCfg]):
    background_color: Float[Tensor, "3"]

    def __init__(
        self,
        cfg: DecoderVolSDFCfg,
    ) -> None:
        super().__init__(cfg)
        self.register_buffer(
            "background_color",
            torch.tensor(cfg.background_color, dtype=torch.float32),
            persistent=False,
        )
        # DEPTECATED:
        # self.progress = torch.nn.Parameter(torch.tensor(float(cfg.progress), dtype=torch.float32))
        # self.inv_s = torch.nn.Parameter(torch.tensor(float(cfg.inv_s), dtype=torch.float32))
        
        self.progress_scale = torch.nn.Parameter(torch.tensor(float(1.), dtype=torch.float32))
        self.inv_s_scale = torch.nn.Parameter(torch.tensor(float(1.), dtype=torch.float32))

    def _progress(self) -> torch.Tensor:
        return torch.clamp(self.cfg.progress*self.progress_scale, 0., 1.)
    
    def _inv_s(self) -> torch.Tensor:
        return torch.clamp(self.cfg.inv_s*self.inv_s_scale, 5., 100.)

    def _render_config(self) -> RenderConfig:
        return RenderConfig(
            n_samples=self.cfg.n_samples,
            inv_s=self._inv_s(),
            downsample=self.cfg.downsample,
            white_bg=False,
            clip_to_bbox=self.cfg.clip_to_bbox,
        )

    def _build_scene(self, scene) -> SdfScene:
        if isinstance(scene, SdfScene):
            built = scene
        elif all(hasattr(scene, attr) for attr in ("sdf", "rgb")):
            # Same shape, different class identity - e.g. after a module reload.
            built = SdfScene(
                sdf=scene.sdf,
                rgb=scene.rgb,
                color_is_positional_debug=getattr(scene, "color_is_positional_debug", False),
            )
        else:
            built = None

        if built is not None:
            if built.color_is_positional_debug and not self.cfg.allow_positional_debug_color:
                raise ValueError(
                    "DecoderVolSDF is about to render `position_to_rgb` of the voxel "
                    "centres as if it were appearance: the encoder produced no colour "
                    "grid, which happens when `encoder.num_attrib_3d_features` is not 4. "
                    "A photometric loss on this render compares a positional colormap "
                    "against photographs. Set `encoder.num_attrib_3d_features: 4` to "
                    "predict colour, or set "
                    "`decoder.allow_positional_debug_color: true` if that is the intent."
                )
            return built

        raise ValueError(
            "DecoderVolSDF needs the SdfScene that the encoder builds in "
            "`_voxel_grid_scene_from_sdf`, but `scene` is a "
            f"{type(scene).__name__}. `encoder.backbone_only: true` returns the raw "
            "aggregated token list instead and cannot be rendered; select "
            "`model/decoder: no_decoder` for that configuration."
        )

    @staticmethod
    def _view_value(values: Tensor, batch_index: int, view_index: int) -> Tensor:
        if values.ndim == 0:
            return values
        if values.ndim == 1:
            return values[min(view_index, values.shape[0] - 1)]
        batch_index = min(batch_index, values.shape[0] - 1)
        view_index = min(view_index, values.shape[1] - 1)
        return values[batch_index, view_index]

    @staticmethod
    def _resize_to_image_shape(rgb: Tensor, depth: Tensor, alpha: Tensor, image_shape: tuple[int, int]):
        if rgb.shape[-2:] == image_shape:
            return rgb, depth, alpha

        rgb = F.interpolate(
            rgb[None],
            size=image_shape,
            mode="bilinear",
            align_corners=False,
        )[0]
        depth = F.interpolate(
            depth[None, None],
            size=image_shape,
            mode="nearest",
        )[0, 0]
        alpha = F.interpolate(
            alpha[None, None],
            size=image_shape,
            mode="bilinear",
            align_corners=False,
        )[0, 0].clamp(0.0, 1.0)
        return rgb, depth, alpha

    def rendering_fn(
        self,
        scene,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        del depth_mode, cam_rot_delta, cam_trans_delta

        batch_size, num_views, _, _ = intrinsics.shape
        height, width = image_shape
        scene = self._build_scene(scene)
        render_cfg = self._render_config()

        rendered_imgs, rendered_depths, rendered_alphas = [], [], []
        background = self.background_color.to(device=intrinsics.device, dtype=torch.float32).view(3, 1, 1)

        for batch_index in range(batch_size):
            scene_i = scene.batch_slice(batch_index)
            view_imgs, view_depths, view_alphas = [], [], []
            for view_index in range(num_views):
                renders = render_view(
                    progress=self._progress(),
                    scene=scene_i,
                    c2w=extrinsics[batch_index, view_index].float(),
                    K_norm=intrinsics[batch_index, view_index].float(),
                    H=height,
                    W=width,
                    near=self._view_value(near, batch_index, view_index).float(),
                    far=self._view_value(far, batch_index, view_index).float(),
                    cfg=render_cfg,
                )

                rgb = renders["rgb"]
                depth = renders["depth"]
                alpha = renders["acc"].clamp(0.0, 1.0)
                rgb = rgb + (1.0 - alpha)[None] * background.to(rgb.device, rgb.dtype)
                rgb = rgb.clamp(0.0, 1.0)
                rgb, depth, alpha = self._resize_to_image_shape(rgb, depth, alpha, image_shape)
                # print("DEBUG depth range", batch_index, view_index, depth.min(), depth.max() )

                view_imgs.append(rgb)
                view_depths.append(depth)
                view_alphas.append(alpha)

            rendered_imgs.append(torch.stack(view_imgs, dim=0))
            rendered_depths.append(torch.stack(view_depths, dim=0))
            rendered_alphas.append(torch.stack(view_alphas, dim=0))

        return DecoderOutput(
            color=torch.stack(rendered_imgs, dim=0),
            depth=torch.stack(rendered_depths, dim=0),
            alpha=torch.stack(rendered_alphas, dim=0),
            lod_rendering=None,
        )

    def forward(
        self,
        scene,
        extrinsics: Float[Tensor, "batch view 4 4"],
        intrinsics: Float[Tensor, "batch view 3 3"],
        near: Float[Tensor, "batch view"],
        far: Float[Tensor, "batch view"],
        image_shape: tuple[int, int],
        depth_mode: DepthRenderingMode | None = None,
        cam_rot_delta: Float[Tensor, "batch view 3"] | None = None,
        cam_trans_delta: Float[Tensor, "batch view 3"] | None = None,
    ) -> DecoderOutput:
        return self.rendering_fn(
            scene,
            extrinsics,
            intrinsics,
            near,
            far,
            image_shape,
            depth_mode,
            cam_rot_delta,
            cam_trans_delta,
        )
