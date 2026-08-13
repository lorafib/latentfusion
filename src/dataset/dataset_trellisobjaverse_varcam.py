from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from dataclasses import dataclass
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Literal
import os
import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
import torch.nn.functional as F

from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler
from ..misc.cam_utils import camera_normalization
from collections import OrderedDict
import trimesh
import math
import hashlib

OBJAVERSE_VIEW_BBOX_HALF_EXTENT = math.sqrt(3.0) / 2.0


@dataclass
class DatasetObjaverseVarCamCfg(DatasetCfgCommon):
    name: str
    roots: list[Path]
    baseline_min: float
    baseline_max: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    relative_pose: bool
    skip_bad_shape: bool
    intr_augment: bool
    jitter_bbox: bool = False


@dataclass
class DatasetObjaverseVarCamCfgWrapper:
    objaverse_varcam: DatasetObjaverseVarCamCfg
# 
class DatasetObjaverseVarCam(Dataset):
    cfg: DatasetObjaverseVarCamCfg
    stage: Stage
    view_sampler: ViewSampler

    to_tensor: tf.ToTensor
    chunks: list[Path]
    near: float = 0.1
    far: float = 2.8
    
    def __init__(
        self,
        cfg: DatasetObjaverseVarCamCfg,
        stage: Stage,
        view_sampler: ViewSampler,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler
        self.to_tensor = tf.ToTensor()
        
        # load data
        self.data_root = cfg.roots[0]
        self.data_list = []
        split_file_stage = self.data_stage
        
        # only keep overfitting scene and adapt which split file to load
        if not self.cfg.overfit_to_scene is None:
            # data_index.index(self.cfg.overfit_to_scene)
            data_index = [self.cfg.overfit_to_scene]
        else:        
            # load split file with scene list
            with open(f"{self.data_root}/splits/{split_file_stage}_index.json", "r") as file:
                data_index = json.load(file)
                
        
        self.data_list = [
            os.path.join(self.data_root, item) for item in data_index
        ]  # train: ~160000 test: ~169
        
        self.scene_ids = {}
        self.scenes = {}
        self.broken_scenes = []
        with ThreadPoolExecutor(max_workers=32) as executor:
            futures = [executor.submit(self.load_jsons, scene_path) for scene_path in self.data_list]
            for future in as_completed(futures):
                scene_data, scene_id = future.result()
                if scene_data is None:
                    self.broken_scenes.append(scene_id)
                    continue
                self.scenes[scene_id] = scene_data
        for index, scene_id in enumerate(sorted(self.scenes.keys())):
            self.scene_ids[index] = scene_id
            
            
        self.meshes:dict[str, int] = {}

       
        print(f"Objaverse: {self.stage}: loaded {len(self.scene_ids)} scenes")
        print(f"Broken scenes: {len(self.broken_scenes)}\n {self.broken_scenes}")

    def _get_camera_value(self, frame, meta_data, key, default=None):
        if key in frame:
            return frame[key]
        return meta_data.get(key, default)

    def _float_or_default(self, value, default=float("nan")):
        if value is None:
            return default
        return float(value)

    def convert_intrinsics(self, meta_data, frame):
        width = self._get_camera_value(frame, meta_data, "w", meta_data.get("width"))
        height = self._get_camera_value(frame, meta_data, "h", meta_data.get("height"))
        fl_x = self._get_camera_value(frame, meta_data, "fl_x")
        fl_y = self._get_camera_value(frame, meta_data, "fl_y")
        cx = self._get_camera_value(frame, meta_data, "cx")
        cy = self._get_camera_value(frame, meta_data, "cy")

        intrinsics = torch.eye(3, dtype=torch.float32)
        if fl_x is not None and width is not None and height is not None:
            fl_y = fl_x if fl_y is None else fl_y
            intrinsics[0, 0] = float(fl_x) / float(width)
            intrinsics[1, 1] = float(fl_y) / float(height)
            intrinsics[0, 2] = 0.5 if cx is None else float(cx) / float(width)
            intrinsics[1, 2] = 0.5 if cy is None else float(cy) / float(height)
            return intrinsics

        camera_angle_x = self._get_camera_value(frame, meta_data, "camera_angle_x")
        camera_angle_y = self._get_camera_value(frame, meta_data, "camera_angle_y")
        if camera_angle_x is None:
            raise KeyError("Missing camera intrinsics in transforms.json")

        fx = 0.5 / math.tan(float(camera_angle_x) * 0.5)
        if camera_angle_y is not None:
            fy = 0.5 / math.tan(float(camera_angle_y) * 0.5)
        elif width is not None and height is not None:
            fy = fx * float(width) / float(height)
        else:
            fy = fx

        intrinsics[0, 0] = fx
        intrinsics[1, 1] = fy
        intrinsics[0, 2] = 0.5
        intrinsics[1, 2] = 0.5
        return intrinsics
        
    def blender2opencv_c2w(self, pose):
        blender2opencv = np.array(
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        )
        opencv_c2w = np.array(pose) @ blender2opencv
        return opencv_c2w.tolist()

    def load_jsons(self, scene_path):
        json_path = os.path.join(scene_path, "transforms.json")
        scene_id = scene_path.split("/")[-1]
        if "nerfstudio" == scene_id:
            scene_id = scene_path.split("/")[-2]
            
        try:
            with open(json_path, "r") as f:
                data = json.load(f)
        except:
            print(f"Failed to load {json_path}. Skipping scene.")
            return None, scene_path.split("/")[-1]

        frames = data.get("frames", [])
        if len(frames) == 0:
            print(f"No frames found in {json_path}. Skipping scene.")
            return None, scene_id
        
        scene_frames = []
        for frame in frames:
            frame_tmp = {}
            frame_tmp["file_path"] = os.path.join(scene_path, frame["file_path"])
            frame_tmp["intrinsics"] = self.convert_intrinsics(data, frame).tolist()
            frame_tmp["extrinsics"] = self.blender2opencv_c2w(frame["transform_matrix"])
            frame_tmp["camera_angle_x"] = self._get_camera_value(frame, data, "camera_angle_x")
            frame_tmp["position"] = frame.get("position")
            frame_tmp["look_at"] = frame.get("look_at")
            frame_tmp["trajectory_type"] = frame.get("trajectory_type", "uniform")
            frame_tmp["depth"] = frame.get("depth") or {}
            scene_frames.append(frame_tmp)

        scene_data = {
            "frames": scene_frames,
            "aabb": data.get("aabb"),
            "scale": data.get("scale"),
            "offset": data.get("offset"),
            "camera_angle_x": data.get("camera_angle_x") or scene_frames[0]["camera_angle_x"],
        }
            
        return scene_data, scene_id

    def load_frames(self, frames):

        # from dataset_toolkits/extract_feature.py
            # image = image.resize((518, 518), Image.Resampling.LANCZOS)
            # image = np.array(image).astype(np.float32) / 255
            # image = image[:, :, :3] * image[:, :, 3:]
            # image = torch.from_numpy(image).permute(2, 0, 1).float()
        def process_frame(p):
            image = Image.open(p).convert("RGBA")
            image = self.to_tensor(image)
            return image
        
        with ThreadPoolExecutor(max_workers=16) as executor:
            # Create a list to store futures with their original indices
            futures_with_idx = []
            
            for idx, file_path in enumerate(frames):
                file_path = file_path["file_path"]
                futures_with_idx.append(
                    (
                        idx,
                        executor.submit(
                            process_frame,
                            file_path,
                        ),
                        
                    )
                )
            
            # Pre-allocate list with correct size to maintain order
            torch_images = [None] * len(frames)
            for idx, future in futures_with_idx:
                torch_images[idx] = future.result()
            # Check if all images have the same size
            sizes = set(img.shape for img in torch_images)
            if len(sizes) == 1:
                torch_images = torch.stack(torch_images)
        # Return as list if images have different sizes
        return torch_images

    def load_depth(self, frames, default_min=1.1339745962155614, default_max=2.8660254037844384):
        depth_list = []
        for frame in frames:
            file_path = frame["file_path"]
            depth_path = file_path.replace(".png", "_depth.png")
            depth = np.array(Image.open(depth_path), dtype=np.uint16).astype(np.float32)
            depth = torch.from_numpy(depth) / (2**16-1)
            depth_meta = frame.get("depth") or {}
            mini = self._float_or_default(depth_meta.get("min"), default_min)
            maxi = self._float_or_default(depth_meta.get("max"), default_max)
            if maxi <= mini:
                mini, maxi = default_min, default_max
            depth = depth * (maxi - mini) + mini
            
            depth_list.append(depth)

        return torch.stack(depth_list)

    def get_scene_depth_range(self, frames, default_min=1.3, default_max=2.8):
        mins = []
        maxs = []
        for frame in frames:
            depth_meta = frame.get("depth") or {}
            if "min" in depth_meta and depth_meta["min"] is not None:
                mins.append(float(depth_meta["min"]))
            if "max" in depth_meta and depth_meta["max"] is not None:
                maxs.append(float(depth_meta["max"]))
        if mins and maxs:
            return torch.tensor([min(mins), max(maxs)], dtype=torch.float32)
        return torch.tensor([default_min, default_max], dtype=torch.float32)

    def get_scene_bbox(self, first_view_extrinsics):
        world_to_first_view = torch.inverse(first_view_extrinsics)
        scene_center = (
            world_to_first_view
            @ torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=first_view_extrinsics.dtype)
        )[:3]
        bbox_half_extent = torch.full(
            (3,),
            OBJAVERSE_VIEW_BBOX_HALF_EXTENT,
            dtype=first_view_extrinsics.dtype,
        )
        bbox_mins = scene_center - bbox_half_extent
        bbox_maxs = scene_center + bbox_half_extent
        bbox_ranges = bbox_maxs - bbox_mins
        assert torch.isclose(bbox_ranges[0], bbox_ranges[1]) and torch.isclose(bbox_ranges[0], bbox_ranges[2]), "Bounding box is not a cube, which is unexpected for Objaverse. Got mins {}, maxs {}, ranges {}".format(bbox_mins, bbox_maxs, bbox_ranges)
        return bbox_mins, bbox_maxs, bbox_ranges
        
    def shuffle(self, lst: list) -> list:
        indices = torch.randperm(len(lst))
        return [lst[x] for x in indices]
        
    def getitem(self, index: int, num_context_views: int, patchsize: tuple) -> dict:
        print("getitem start")
        scene = self.scene_ids[index%len(self.scene_ids)]
        
        scene_data = self.scenes[scene]
        scene_frames = scene_data["frames"]
        # load poses
        extrinsics = []
        intrinsics = []
        for frame in scene_frames:
            extrinsic = frame["extrinsics"]
            intrinsic = frame["intrinsics"]
            extrinsics.append(extrinsic)
            intrinsics.append(intrinsic)
        
        extrinsics = np.array(extrinsics)
        intrinsics = np.array(intrinsics)
        extrinsics = torch.tensor(extrinsics, dtype=torch.float32)
        intrinsics = torch.tensor(intrinsics, dtype=torch.float32)
        
        print("getitem sample")
        try:
            context_indices, target_indices, overlap = self.view_sampler.sample(
                scene,
                num_context_views,
                extrinsics,
                intrinsics,
            )
        except ValueError:
            # Skip because the example doesn't have enough frames.
            raise Exception("Not enough frames")
        print("done")

        # Skip the example if the field of view is too wide.
        if (get_fov(intrinsics).rad2deg() > self.cfg.max_fov).any():
            raise Exception("Field of view too wide")
        
        # Load the images.
        
        print("getitem load images")
        input_frames = [scene_frames[i] for i in context_indices]
        target_frame = [scene_frames[i] for i in target_indices]
        if self.stage == "train":
            print("context_images", context_indices)
            print("target_images", target_indices)
        
        # print(input_frames)
        context_images = self.load_frames(input_frames)
        target_images = self.load_frames(target_frame)
        print("color done")
        
        sky_masks_context   = context_images[:,3:] # alpha channel is mask
        sky_masks_target    = target_images[:,3:]
        context_images      = context_images[:,:3]  # remove alpha
        target_images       = target_images[:,:3]

        if self.cfg.jitter_bbox:
            
            kwargs = {}
            if self.stage != "train":     
                gen = torch.Generator()
                seed = int(hashlib.md5(scene.encode()).hexdigest(), 16) % (2**32)
                gen.manual_seed(seed)
                kwargs["generator"] = gen
                print(seed)
            
            
            scene_center = ( torch.inverse(extrinsics[0]) @ torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=extrinsics.dtype))[:3]
            # objaverse in -0.5'0.5 --> diagonal of box to cover everything
            # we set the mean sacle to 0.5 to have a smaller bbox on average, as many objects are smaller than the whole box
            bbox_min_range = torch.tensor([0.2])
            bbox_max_range = torch.tensor([2.])
            bbox_range = torch.randn(1,**kwargs)*0.5 + 0.5*torch.sqrt(torch.tensor([3.]))
            bbox_center = scene_center + torch.randn(3,**kwargs)*0.3
            bbox_half_range = 0.5*torch.clamp(bbox_range, min=bbox_min_range, max=bbox_max_range)[0]
            bbox_mins = bbox_center - bbox_half_range
            bbox_maxs = bbox_center + bbox_half_range
            bbox_ranges = bbox_maxs - bbox_mins
            depth_min_max = torch.stack((bbox_mins[2], bbox_maxs[2]))


        else:
            bbox_mins, bbox_maxs, bbox_ranges = self.get_scene_bbox(extrinsics[0])
            depth_min_max = self.get_scene_depth_range(input_frames + target_frame)
            
        assert torch.allclose(bbox_ranges[0], bbox_ranges[1]) and torch.allclose(bbox_ranges[0], bbox_ranges[2])

        print("load depth")
        context_depth = self.load_depth(input_frames)
        target_depth = self.load_depth(target_frame)
        print("depth done")
        
        # context_depth = context_depth * sky_masks_context.squeeze(1)
        context_depth[context_depth > self.far] = 0
        target_depth[target_depth > self.far] = 0
        
        
        # context_depth = torch.ones_like(context_images)[:, 0]
        # target_depth = torch.ones_like(target_images)[:, 0]
        
        # Skip the example if the images don't have the right shape.
        
        print("getitemskip bad shape")
        context_image_invalid = context_images.shape[1:] != (3, *self.cfg.original_image_shape)
        target_image_invalid = target_images.shape[1:] != (3, *self.cfg.original_image_shape)
        if self.cfg.skip_bad_shape and (context_image_invalid or target_image_invalid):
            print(
                f"Skipped bad example {scene}. Context shape was "
                f"{context_images.shape} and target shape was "
                f"{target_images.shape}."
            )
            raise Exception("Bad example image shape")
        
        # Resize the world to make the baseline 1.
        context_extrinsics = extrinsics[context_indices]
        
        assert not self.cfg.make_baseline_1
        print("done")
        
        print("getitem load mesh")
        mesh = trimesh.load(str(Path(input_frames[0]["file_path"]).parent/"mesh_only_visible.ply"))
        if self.cfg.relative_pose:
            vertices = mesh.vertices
            
            # print("mesh points before mappting", mesh.vertices[:,0].min(), mesh.vertices[:,0].max(), mesh.vertices[:,0].mean())
            # print("mesh points before mappting", mesh.vertices[:,1].min(), mesh.vertices[:,1].max(), mesh.vertices[:,1].mean())
            # print("mesh points before mappting", mesh.vertices[:,2].min(), mesh.vertices[:,2].max(), mesh.vertices[:,2].mean())
            # print("extrinsics", extrinsics[context_indices][0])
            # print("in extrinsics", torch.inverse(extrinsics[context_indices][0]).numpy())
            vertices =  np.concatenate([vertices, np.ones((vertices.shape[0],1))], axis=-1)
            vertices =  vertices @ torch.inverse(extrinsics[context_indices][0]).numpy().T
            mesh = trimesh.Trimesh(vertices[:, :3], mesh.faces)
            
            # print("mesh points after mappting", mesh.vertices[:,0].min(), mesh.vertices[:,0].max(), mesh.vertices[:,0].mean())
            # print("mesh points after mappting", mesh.vertices[:,1].min(), mesh.vertices[:,1].max(), mesh.vertices[:,1].mean())
            # print("mesh points after mappting", mesh.vertices[:,2].min(), mesh.vertices[:,2].max(), mesh.vertices[:,2].mean())
            
            extrinsics = camera_normalization(extrinsics[context_indices][0:1], extrinsics)
        
        print("done")
        
        print("getitem setup example")
        if torch.isnan(extrinsics).any() or torch.isinf(extrinsics).any():
            raise Exception("encounter nan or inf in input poses")

        scene_aabb = torch.full((2, 3), float("nan"), dtype=torch.float32)
        if scene_data.get("aabb") is not None:
            scene_aabb = torch.tensor(scene_data["aabb"], dtype=torch.float32)
        scene_scale = torch.tensor(self._float_or_default(scene_data.get("scale")), dtype=torch.float32)
        scene_offset = torch.full((3,), float("nan"), dtype=torch.float32)
        if scene_data.get("offset") is not None:
            scene_offset = torch.tensor(scene_data["offset"], dtype=torch.float32)
        scene_camera_angle_x = torch.tensor(self._float_or_default(scene_data.get("camera_angle_x")), dtype=torch.float32)

        example = {
            "context": {
                "extrinsics": extrinsics[context_indices],
                "intrinsics": intrinsics[context_indices],
                "image": context_images,
                "depth": context_depth,
                "near": self.get_bound("near", len(context_indices)),
                "far": self.get_bound("far", len(context_indices)),
                "index": context_indices,
                "valid_mask": sky_masks_context,
                # "overlap": overlap,
            },
            "target": {
                "extrinsics": extrinsics[target_indices],
                "intrinsics": intrinsics[target_indices],
                "image": target_images,
                "depth": target_depth,
                "near": self.get_bound("near", len(target_indices)),
                "far": self.get_bound("far", len(target_indices)),
                "index": target_indices,
                "valid_mask": sky_masks_target,
            },
            "scene": "Objaverse_"+scene,
            "mesh" : mesh,
            "bbox": {
                "mins": bbox_mins,
                "maxs": bbox_maxs,
                "ranges": bbox_ranges,
            },
            "depth_range": depth_min_max,
            "scene_metadata": {
                "aabb": scene_aabb,
                "scale": scene_scale,
                "offset": scene_offset,
                "camera_angle_x": scene_camera_angle_x,
            },
        }
        print("done")
        
        print("getitem aug")
        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example)

        if self.stage == "train" and self.cfg.intr_augment:
            intr_aug = True
        else:
            intr_aug = False
        
    
        
        # we only sample divisibles by 28, as nvblox needs divisiblity by 4 and VGGT 14
        example = apply_crop_shim(example, (patchsize[0]//2 * 28, patchsize[1]//2 * 28), intr_aug=intr_aug)

        image_size = example["context"]["image"].shape[2:]
        context_intrinsics = example["context"]["intrinsics"].clone().detach().numpy()
        context_intrinsics[:, 0] = context_intrinsics[:, 0] * image_size[1]
        context_intrinsics[:, 1] = context_intrinsics[:, 1] * image_size[0]

        target_intrinsics = example["target"]["intrinsics"].clone().detach().numpy()
        target_intrinsics[:, 0] = target_intrinsics[:, 0] * image_size[1]
        target_intrinsics[:, 1] = target_intrinsics[:, 1] * image_size[0]


        # for i in range(len(example["context"]["depth"])):
        #     context_pts3d, context_valid_mask = depthmap_to_absolute_camera_coordinates(example["context"]["depth"][i].numpy(), context_intrinsics[i], example["context"]["extrinsics"][i].numpy())
        #     context_pts3d_list.append(torch.from_numpy(context_pts3d).to(torch.float32))
        #     context_valid_mask_list.append(torch.from_numpy(context_valid_mask))

        # context_pts3d = torch.stack(context_pts3d_list, dim=0)
        # context_valid_mask = torch.stack(context_valid_mask_list, dim=0)


        print("sky_masks_context befor", sky_masks_context.shape)

        # sky_masks_context = segment_sky(self.skyseg_session, example["context"]["image"], input_frames)
        # sky_masks_target = segment_sky(self.skyseg_session, example["target"]["image"], target_frame)

        print("sky_masks_context after", sky_masks_context.shape)
        
        example["context"]["valid_mask"] = example["context"]["valid_mask"].unsqueeze(-1) > 0.33 #.bool() # [N, H, W, C]
        example["target"]["valid_mask"] = example["target"]["valid_mask"].unsqueeze(-1)  > 0.33 #.bool() # [N, H, W, C]



        context_pts3d = torch.ones_like(example["context"]["image"]).permute(0, 2, 3, 1) # [N, H, W, 3]
        target_pts3d = torch.ones_like(example["target"]["image"]).permute(0, 2, 3, 1) # [N, H, W, 3]
        
        
        example["context"]["pts3d"] = context_pts3d
        example["target"]["pts3d"] = target_pts3d
        # example["context"]["valid_mask"] = context_valid_mask
        # example["target"]["valid_mask"] = target_valid_mask
      

        print("getitem return")
        return example
        
    def __getitem__(self, index_tuple: tuple) -> dict:
        index, num_context_views, patchsize_h = index_tuple
        patchsize_w = (self.cfg.input_height_range[1] // 14)
        try:
            return self.getitem(index, num_context_views, (patchsize_h, patchsize_w))
        except Exception as e:
            print(f"Error: {e}")
            index = np.random.randint(len(self))
            return self.__getitem__((index, num_context_views, patchsize_h))

    def get_bound(
        self,
        bound: Literal["near", "far"],
        num_views: int,
    ) -> Float[Tensor, " view"]:
        value = torch.tensor(getattr(self, bound), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    @property
    def data_stage(self) -> Stage:
        if self.cfg.overfit_to_scene is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    def __len__(self) -> int:
        return len(self.scene_ids) if self.cfg.overfit_to_scene is None else 100
