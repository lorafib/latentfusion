# DatasetDTUTrain: combines the DTU (SparseNeuS-style processed DTU) loader logic
# with your current project’s dataset interface/outputs (Objaverse-style dict).

from __future__ import annotations

import os, re, json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional
import random


import cv2
import numpy as np
import torch
import torchvision.transforms as tf
from einops import repeat
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from ..geometry.projection import get_fov
from .dataset import DatasetCfgCommon
from .shims.augmentation_shim import apply_augmentation_shim
from .shims.crop_shim import apply_crop_shim
from .types import Stage
from .view_sampler import ViewSampler
from ..misc.cam_utils import camera_normalization
import trimesh

# # you already have this in the DTU project
# from .scene_transform import get_boundingbox

import numpy as np
import torch

def rigid_transform(xyz, transform):
    """Applies a rigid transform (c2w) to an (N, 3) pointcloud.
    """
    device = xyz.device
    xyz_h = torch.cat([xyz, torch.ones((len(xyz), 1)).to(device)], dim=1)  # (N, 4)
    xyz_t_h = (transform @ xyz_h.T).T  # * checked: the same with the below

    return xyz_t_h[:, :3]


def get_view_frustum(min_depth, max_depth, size, cam_intr, c2w):
    """Get corners of 3D camera view frustum of depth image
    -----------------------------
    Params:
        min_depth, max_depth in mm, i.e., 425.0, 905.0
        size: image size, i.e., 512, 640
        cam_intr: camera intrinsics
        c2w: extrinsics
    
    Return:
        8 corner point in the camera frustum in the world space
    """
    device = cam_intr.device
    im_h, im_w = size
    im_h = int(im_h)
    im_w = int(im_w)
    
    # get point 3D coordinate in the camera coordinate
    # pixel (0~im_w, 0~im_h) -> camera
    view_frust_pts = torch.stack([
        (torch.tensor([0, 0, im_w, im_w, 0, 0, im_w, im_w]).to(device) - cam_intr[0, 2]) * torch.tensor(
            [min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(device) /
        cam_intr[0, 0],
        (torch.tensor([0, im_h, 0, im_h, 0, im_h, 0, im_h]).to(device) - cam_intr[1, 2]) * torch.tensor(
            [min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(device) /
        cam_intr[1, 1],
        torch.tensor([min_depth, min_depth, min_depth, min_depth, max_depth, max_depth, max_depth, max_depth]).to(
            device)
    ])

    view_frust_pts = view_frust_pts.type(torch.float32)
    view_frust_pts = rigid_transform(view_frust_pts.T, c2w).T
    return view_frust_pts


def set_pixel_coords(h, w):
    i_range = torch.arange(0, h).view(1, h, 1).expand(1, h, w).type(torch.float32)  # [1, H, W]
    j_range = torch.arange(0, w).view(1, 1, w).expand(1, h, w).type(torch.float32)  # [1, H, W]
    ones = torch.ones(1, h, w).type(torch.float32)

    pixel_coords = torch.stack((j_range, i_range, ones), dim=1)  # [1, 3, H, W]

    return pixel_coords


def get_boundingbox(img_hw, intrinsics, extrinsics, near_fars):
    """
    # get the minimum bounding box of all visual hulls`
    :param img_hw:
    :param intrinsics:
    :param extrinsics:
    :param near_fars:

    :return:
    ------------------
        center of 8 points (axis-wise)
        radius: half length of max length
        bnds: x,y,z bounding box
    """

    bnds = torch.zeros((3, 2))
    bnds[:, 0] = np.inf
    bnds[:, 1] = -np.inf

    if isinstance(intrinsics, list):
        num = len(intrinsics)
    else:
        num = intrinsics.shape[0]

    for i in range(num):
        if not isinstance(intrinsics[i], torch.Tensor):
            cam_intr = torch.tensor(intrinsics[i])
            w2c = torch.tensor(extrinsics[i])
            c2w = torch.inverse(w2c)
        else:
            cam_intr = intrinsics[i]
            w2c = extrinsics[i]
            c2w = torch.inverse(w2c)
        min_depth, max_depth = near_fars[i][0], near_fars[i][1]
        view_frust_pts = get_view_frustum(min_depth, max_depth, img_hw, cam_intr, c2w)
        bnds[:, 0] = torch.min(bnds[:, 0], torch.min(view_frust_pts, dim=1)[0])
        bnds[:, 1] = torch.max(bnds[:, 1], torch.max(view_frust_pts, dim=1)[0])

    center = torch.tensor(((bnds[0, 1] + bnds[0, 0]) / 2, (bnds[1, 1] + bnds[1, 0]) / 2,
                           (bnds[2, 1] + bnds[2, 0]) / 2))

    lengths = bnds[:, 1] - bnds[:, 0]

    max_length, _ = torch.max(lengths, dim=0)
    radius = max_length / 2

    return center, radius, bnds


# -------------------------
# DTU utilities (from SparseNeuS-style loader)
# -------------------------

def read_pfm(filename: str):
    with open(filename, "rb") as f:
        header = f.readline().decode("utf-8").rstrip()
        if header == "PF":
            color = True
        elif header == "Pf":
            color = False
        else:
            raise ValueError("Not a PFM file.")

        dim_match = re.match(r"^(\d+)\s(\d+)\s$", f.readline().decode("utf-8"))
        if not dim_match:
            raise ValueError("Malformed PFM header.")
        width, height = map(int, dim_match.groups())

        scale = float(f.readline().rstrip())
        endian = "<" if scale < 0 else ">"
        if scale < 0:
            scale = -scale

        data = np.fromfile(f, endian + "f")
        shape = (height, width, 3) if color else (height, width)
        data = np.reshape(data, shape)
        data = np.flipud(data)
        return data, scale


def load_K_Rt_from_P(filename=None, P=None):
    if P is None:
        lines = open(filename).read().splitlines()
        if len(lines) == 4:
            lines = lines[1:]
        lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines)]
        P = np.asarray(lines).astype(np.float32).squeeze()

    out = cv2.decomposeProjectionMatrix(P)
    K = out[0]
    R = out[1]
    t = out[2]

    K = K / K[2, 2]
    intrinsics = np.eye(4, dtype=np.float32)
    intrinsics[:3, :3] = K

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.transpose()
    pose[:3, 3] = (t[:3] / t[3])[:, 0]
    return intrinsics, pose


# -------------------------
# Config
# -------------------------

@dataclass
class DatasetDTUTrainCfg(DatasetCfgCommon):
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

    rescale_to_1cube: bool  # DTU-style scale_mat normalization


@dataclass
class DatasetDTUTrainCfgWrapper:
    dtu_train: DatasetDTUTrainCfg


# -------------------------
# Dataset
# -------------------------

class DatasetDTUTrain(Dataset):
    """
    Processed DTU layout assumed (same as your SparseNeuS-adapted loader):
      root/
        Cameras/train/{vid:08d}_cam.txt
        Rectified/{scan}_train/rect_{vid+1:03d}_{light}_r5000.png
        Depths_raw/{scan}/depth_map_{vid:04d}.pfm
        (splits file listing scan names)
        (pair file listing view pairs)

    Output format matches your current pipeline (Objaverse-style):
      example = {
        "context": {"extrinsics"(c2w), "intrinsics"(normalized), "image", "depth", "near", "far", "index", "valid_mask"},
        "target":  {...},
        "scene": str,
        "bbox": {"mins","maxs","ranges"},
        "depth_range": Tensor([near, far]),
        # optionally: "scale_mat", "trans_mat" if rescale_to_1cube
      }
    """

    cfg: DatasetDTUTrainCfg
    stage: Stage
    view_sampler: ViewSampler

    def __init__(self, cfg: DatasetDTUTrainCfg, stage: Stage, view_sampler: ViewSampler) -> None:
        super().__init__()
        self.cfg = cfg
        self.stage = stage
        self.view_sampler = view_sampler

        self.root = Path(cfg.roots[0])

        # DTU constants from the DTU loader you pasted
        self.num_all_imgs = 49
        self.img_wh = (640, 512)  # W,H (Rectified crop used by SparseNeuS pipeline)
        self.img_W, self.img_H = self.img_wh

        self.to_tensor = tf.ToTensor()
        self.near_default = 0.1
        self.far_default = 2.8

        # ---- locate split + pair files (allow overrides if your DatasetCfgCommon already has fields)
        split_stage = self.data_stage  # "train"/"test"
        split_file_stage = self.data_stage

        if self.cfg.overfit_to_scene is not None:
            data_index = [self.cfg.overfit_to_scene]
        else:
            split_path = self.root / "splits" / f"{split_file_stage}_index.json"
            if split_path.exists():
                with open(split_path, "r") as file:
                    data_index = json.load(file)
            else:
                rectified_dir = self.root / "Rectified"
                if rectified_dir.exists():
                    data_index = sorted(p.name.replace("_train","") for p in rectified_dir.glob("scan*"))
                else:
                    data_index = []

        self.scans = list(data_index)
        
        # self.split_filepath = Path(getattr(cfg, "split_filepath", self.root / "splits" / f"{split_stage}.txt"))

        # with open(self.split_filepath, "r") as f:
        #     self.scans = [line.strip() for line in f.readlines() if len(line.strip()) > 0]
            
            
            
        self.pair_filepath = Path(getattr(cfg, "pair_filepath", self.root / "Cameras" / "pair.txt"))

        # ---- build ref->src pairs and metas (scan, light, ref, srcs)
        # self.ref_src_pairs = self._read_pairs(self.pair_filepath)
        self.metas = self._build_metas()

        # ---- load camera info once (intrinsics, extrinsics(w2c), near/far)
        self.all_intrinsics: list[np.ndarray] = []
        self.all_extrinsics_w2c: list[np.ndarray] = []
        self.all_near_fars: list[list[float]] = []
        self.allview_ids = list(range(self.num_all_imgs))
        self._load_cam_info()
        
        # ---- setup bbox
        img_path = self.root / f"Rectified/{self.scans[0]}_train/rect_{0+1:03d}_{0}_r5000.png"
        img = Image.open(img_path).convert("RGB")

        self.bbox_scale=0.65
        self.dataset_scale_mat, self.dataset_scale_factor = self._cal_scale_mat(
            img_hw=[img.height, img.width],
            intrinsics=self.all_intrinsics,
            extrinsics_w2c=self.all_extrinsics_w2c,
            near_fars=self.all_near_fars,
            factor=self.bbox_scale,
        )

        print(f"DTUTrain: {self.stage}: loaded {len(self.scans)} scans, {len(self.metas)} tuples")

    # -------------------------
    # file parsing
    # -------------------------

    def _read_pairs(self, pair_path: Path) -> dict[int, list[int]]:
        ref_src_pairs: dict[int, list[int]] = {}
        with open(pair_path, "r") as f:
            num_viewpoint = int(f.readline())
            for _ in range(num_viewpoint):
                ref_view = int(f.readline().rstrip())
                src_views = [int(x) for x in f.readline().rstrip().split()[1::2]]
                ref_src_pairs[ref_view] = src_views
        return ref_src_pairs

    def _build_metas(self):
        metas = []
        # match SparseNeuS: train uses all 7 lights, val/test uses light 3
        light_idxs = list(range(7)) if self.stage == "train" else [0]
        for light_idx in light_idxs:
            for scan in self.scans:
                metas.append((scan, light_idx))
        random.shuffle(metas)
        return metas

    def _read_cam_file(self, filename: Path):
        with open(filename, "r") as f:
            lines = [line.rstrip() for line in f.readlines()]

        extrinsics = np.fromstring(" ".join(lines[1:5]), dtype=np.float32, sep=" ").reshape((4, 4))
        intrinsics = np.fromstring(" ".join(lines[7:10]), dtype=np.float32, sep=" ").reshape((3, 3))

        depth_min = float(lines[11].split()[0])
        depth_max = depth_min + float(lines[11].split()[1]) * 192

        intr4 = np.eye(4, dtype=np.float32)
        intr4[:3, :3] = intrinsics
        return intr4, extrinsics, np.array([depth_min, depth_max])

    def _load_cam_info(self):
        for vid in range(self.num_all_imgs):
            cam_path = self.root / f"Cameras/train/{vid:08d}_cam.txt"
            intrinsic, extrinsic_w2c, near_far = self._read_cam_file(cam_path)

            # SparseNeuS note: intrinsics provided are for 4x downsampled; images are full-res of that pipeline
            # so multiply fx,fy,cx,cy by 4.
            intrinsic[:2] *= 4.0

            self.all_intrinsics.append(intrinsic)
            self.all_extrinsics_w2c.append(extrinsic_w2c)
            self.all_near_fars.append(near_far)
            
        self.all_intrinsics = np.stack(self.all_intrinsics,axis=0)
        self.all_extrinsics_w2c = np.stack(self.all_extrinsics_w2c,axis=0)
        self.all_near_fars = np.stack(self.all_near_fars,axis=0)        

    def _read_depth(self, filename: Path) -> np.ndarray:
        depth_h = np.array(read_pfm(str(filename))[0], dtype=np.float32)  # (1200,1600)
        depth_h = cv2.resize(depth_h, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)  # (600,800)
        depth_h = depth_h[44:556, 80:720]  # (512,640)
        return depth_h

    # -------------------------
    # DTU normalization (scale_mat) like SparseNeuS loader
    # -------------------------

    def _cal_scale_mat(self, img_hw, intrinsics, extrinsics_w2c, near_fars, factor=1.1):
        center, radius, _ = get_boundingbox(img_hw, intrinsics, extrinsics_w2c, near_fars)
        radius = radius * factor
        scale_mat = np.diag([radius, radius, radius, 1.0]).astype(np.float32)
        scale_mat[:3, 3] = center.cpu().numpy()
        return scale_mat, float(1.0 / radius.cpu().numpy())

    # -------------------------
    # API
    # -------------------------

    @property
    def data_stage(self) -> Stage:
        if getattr(self.cfg, "overfit_to_scene", None) is not None:
            return "test"
        if self.stage == "val":
            return "test"
        return self.stage

    def __len__(self) -> int:
        return len(self.metas)
        # if self.stage == "train" or getattr(self.cfg, "overfit_to_scene", None) is None:
        #     return len(self.metas)
        # return 50

    def get_bound(self, bound: Literal["near", "far"], num_views: int) -> Tensor:
        # match your Objaverse helper
        value = torch.tensor(getattr(self, f"{bound}_default"), dtype=torch.float32)
        return repeat(value, "-> v", v=num_views)

    def __getitem__(self, index_tuple: tuple) -> dict:
        index, num_context_views, patchsize_h = index_tuple
        patchsize_w = (self.cfg.input_height_range[1] // 14)

        # robust retry wrapper like your Objaverse dataset
        try:
            return self.getitem(index, num_context_views, (patchsize_h, patchsize_w))
        except Exception as e:
            print(f"Error: {e}")
            new_index = np.random.randint(len(self))
            return self.__getitem__((new_index, num_context_views, patchsize_h))

    def getitem(self, index: int, num_context_views: int, patchsize: tuple[int, int]) -> dict:
        scan, light_idx = self.metas[index % len(self.metas)]


        try:
            context_view_ids, target_view_ids, overlap = self.view_sampler.sample(
                scan,
                num_context_views,
                self.all_extrinsics_w2c,
                self.all_intrinsics,
            )
        except ValueError:
            # Skip because the example doesn't have enough frames.
            raise Exception("Not enough frames")
        
        # # Skip the example if the field of view is too wide.
        # not needed for DTU
        # if (get_fov(self.all_intrinsics).rad2deg() > self.cfg.max_fov).any():
        #     raise Exception("Field of view too wide")

        # load frames (images/depths/intr/w2c) for all views we need
        all_view_ids = torch.cat([context_view_ids, target_view_ids])

        images = []
        depths = []
        intrs = []
        w2cs = []
        near_fars = []

        for vid in all_view_ids:
            vid = int(vid.item())
            img_path = self.root / f"Rectified/{scan}_train/rect_{vid+1:03d}_{light_idx}_r5000.png"
            depth_path = self.root / f"Depths/{scan}/depth_map_{vid:04d}.pfm"

            img = Image.open(img_path).convert("RGB")
            img_t = self.to_tensor(img)  # [3,H,W] float in [0,1]
            images.append(img_t)

            intrs.append(self.all_intrinsics[vid].copy())
            w2cs.append(self.all_extrinsics_w2c[vid].copy())
            near_fars.append(self.all_near_fars[vid])

            if depth_path.exists():
                d = self._read_depth(depth_path)
                d = torch.from_numpy(d.astype(np.float32))
                depths.append(d)
            else:
                print(depth_path,"does not exist")
                depths.append(torch.ones((img.height, img.width), dtype=torch.float32))

        images = torch.stack(images, dim=0)  # [V,3,H,W]
        depth_all = torch.stack(depths, dim=0)  # [V,H,W]
        H, W = images.shape[-2], images.shape[-1]

        intrs_np = np.stack(intrs, axis=0).astype(np.float32)          # [V,4,4]
        w2cs_np = np.stack(w2cs, axis=0).astype(np.float32)            # [V,4,4]
        near_fars_np = np.stack(near_fars, axis=0).astype(np.float32)  # [V,2]
        
        mesh_ident = int(scan.replace("scan", ""))
        mesh_path = self.root / f"Surfaces/tola/tola{mesh_ident:03d}_l3_surf_11.ply"
        mesh = trimesh.load(str(mesh_path))
        
        

        # optional: DTU SparseNeuS-like rescale to unit-ish cube
        scale_mat = np.eye(4, dtype=np.float32)
        scale_factor = 1.0

        if self.cfg.rescale_to_1cube:
            # scale_mat, scale_factor = self._cal_scale_mat(
            #     img_hw=[H, W],
            #     intrinsics=intrs_np,
            #     extrinsics_w2c=w2cs_np,
            #     near_fars=near_fars_np,
            #     factor=1.1,
            # )
            scale_mat, scale_factor = self.dataset_scale_mat.copy(), self.dataset_scale_factor

            # Recompute camera matrices in the same way as SparseNeuS loader:
            # P = K @ w2c @ scale_mat, decompose to get c2w, invert to get w2c.
            new_w2cs = []
            new_c2ws = []
            new_near_fars = []
            for K4, w2c in zip(intrs_np, w2cs_np):
                P = (K4 @ w2c @ scale_mat)[:3, :4]
                c2w = load_K_Rt_from_P(None, P)[1]
                w2c_new = np.linalg.inv(c2w)
                new_w2cs.append(w2c_new.astype(np.float32))
                new_c2ws.append(c2w.astype(np.float32))

                # cam_o = c2w[:3, 3]
                # dist = float(np.sqrt((cam_o ** 2).sum()))
                # near = dist - 1.0
                # far = dist + 1.0
                # new_near_fars.append([0.95 * near, 1.05 * far])
                
                # HACK this is approximately the correct distance for all objects
                new_near_fars.append([2.3- 2**0.333, 4.1- 2**0.333])

            w2cs_np = np.stack(new_w2cs, axis=0)
            c2ws_np = np.stack(new_c2ws, axis=0)
            near_fars_np = np.stack(new_near_fars, axis=0)
            
            depth_all = depth_all * float(scale_factor)
            
            vertices = mesh.vertices
            vertices =  np.concatenate([vertices, np.ones((vertices.shape[0],1))], axis=-1)
            vertices =  vertices @ (np.linalg.inv(scale_mat).T)
            # vertices =  vertices @ scale_mat.T
            mesh = trimesh.Trimesh(vertices[:, :3], mesh.faces)
        else:
            c2ws_np = np.linalg.inv(w2cs_np)


        # split into context/target
        Vc = len(context_view_ids)
        context_images = images[:Vc]
        target_images = images[Vc:]
        context_depth = depth_all[:Vc]
        target_depth = depth_all[Vc:]

        context_extrinsics = torch.from_numpy(c2ws_np[:Vc]).float()  # c2w
        target_extrinsics = torch.from_numpy(c2ws_np[Vc:]).float()

        # intrinsics for your pipeline are typically normalized (0..1) then scaled later:
        # Here K4 is in pixel units; convert to normalized:
        intr3 = intrs_np[:, :3, :3].copy()
        intr3[:, 0, 0] /= float(W)
        intr3[:, 1, 1] /= float(H)
        intr3[:, 0, 2] /= float(W)
        intr3[:, 1, 2] /= float(H)
        intr3_t = torch.from_numpy(intr3).float()

        context_intrinsics = intr3_t[:Vc]
        target_intrinsics = intr3_t[Vc:]

        # shape check if you want it
        if self.cfg.skip_bad_shape:
            if tuple(context_images.shape[1:]) != (3, *self.cfg.original_image_shape):
                raise Exception(f"Bad context image shape: {context_images.shape}")
            if tuple(target_images.shape[1:]) != (3, *self.cfg.original_image_shape):
                raise Exception(f"Bad target image shape: {target_images.shape}")

        # baseline normalization options
        if self.cfg.make_baseline_1:
            raise NotImplementedError("make_baseline_1 not implemented for DTUTrain (set False).")

        # relative pose option: rebase all cameras so first context cam is canonical
        # (matches your Objaverse approach; camera_normalization expects c2w)
        if self.cfg.relative_pose:
            
            context0 = context_extrinsics[0:1]
            vertices = mesh.vertices
            
            # print("mesh points before mappting", mesh.vertices[:,0].min(), mesh.vertices[:,0].max(), mesh.vertices[:,0].mean())
            # print("mesh points before mappting", mesh.vertices[:,1].min(), mesh.vertices[:,1].max(), mesh.vertices[:,1].mean())
            # print("mesh points before mappting", mesh.vertices[:,2].min(), mesh.vertices[:,2].max(), mesh.vertices[:,2].mean())
            # print("extrinsics", extrinsics[context_indices][0])
            # print("in extrinsics", torch.inverse(extrinsics[context_indices][0]).numpy())
            vertices =  np.concatenate([vertices, np.ones((vertices.shape[0],1))], axis=-1)
            vertices =  vertices @ torch.inverse(context0[0]).numpy().T
            mesh = trimesh.Trimesh(vertices[:, :3], mesh.faces)
            all_extr = torch.cat([context_extrinsics, target_extrinsics], dim=0)
            all_extr = camera_normalization(context0, all_extr)
            context_extrinsics = all_extr[:Vc]
            target_extrinsics = all_extr[Vc:]

        if torch.isnan(context_extrinsics).any() or torch.isinf(context_extrinsics).any():
            raise Exception("encounter nan or inf in input poses")

        # masks from depth maps
        context_valid = (context_depth > 0).to(dtype=torch.float32)
        target_valid  = (target_depth > 0).to(dtype=torch.float32)

        # bbox: if rescaled, a tight-ish cube is natural; else keep conservative bounds
        if self.cfg.rescale_to_1cube:
            bbox_mins = torch.full((3,), -1.0)
            bbox_maxs = torch.full((3,), 1.0)
            bbox_mins[2] = bbox_mins[2] + near_fars_np[0,0] + 2**0.333# the first cam is the origin, objaverse min depth isear_fars_np diagonal is ~ 0.8
            bbox_maxs[2] = bbox_maxs[2] + near_fars_np[0,0] + 2**0.333# the first cam is the origin, objaverse min depth isear_fars_np:
        else:
            bbox_mins = torch.full((3,), -1.5)
            bbox_maxs = torch.full((3,), 1.5)
            bbox_mins[2] = bbox_mins[2] + near_fars_np[0,0] + 2**0.333# the first cam is the origin, objaverse min depth is ~1.3, half diagonal is ~ 0.8
            bbox_maxs[2] = bbox_maxs[2] + near_fars_np[0,0] + 2**0.333# the first cam is the origin, objaverse min depth is ~1.3


        bbox_ranges = bbox_maxs - bbox_mins

        example = {
            "context": {
                "extrinsics": context_extrinsics,           # [Vc,4,4] c2w
                "intrinsics": context_intrinsics,           # [Vc,3,3] normalized
                "image": context_images,                    # [Vc,3,H,W]
                "depth": context_depth,                     # [Vc,H,W]
                "near": self.get_bound("near", Vc),
                "far": self.get_bound("far", Vc),
                "index": context_view_ids,
                "valid_mask": context_valid,                # [Vc,H,W,1] bool
            },
            "target": {
                "extrinsics": target_extrinsics,            # [Vt,4,4] c2w
                "intrinsics": target_intrinsics,            # [Vt,3,3] normalized
                "image": target_images,                     # [Vt,3,H,W]
                "depth": target_depth,                      # [Vt,H,W]
                "near": self.get_bound("near", len(target_images)),
                "far": self.get_bound("far", len(target_images)),
                "index": target_view_ids,
                "valid_mask": target_valid,                 # [Vt,H,W,1] bool
            },
            "scene": f"DTU_{scan}_light{light_idx}",
            "bbox": {
                "mins": bbox_mins,
                "maxs": bbox_maxs,
                "ranges": bbox_ranges,
            },
            "depth_range": torch.tensor([float(near_fars_np[:, 0].min()), float(near_fars_np[:, 1].max())]),
            "mesh": mesh
            
        }

        # keep these around if you want to debug / mirror DTU loader exactly
        if self.cfg.rescale_to_1cube:
            example["scale_mat"] = torch.from_numpy(scale_mat).float()
            
        if self.cfg.relative_pose:
            example["extrinsics0"] = context0[0]

        # augmentation + cropping like your current pipeline
        if self.stage == "train" and self.cfg.augment:
            example = apply_augmentation_shim(example)

        intr_aug = (self.stage == "train" and self.cfg.intr_augment)
        # crop shim expects (H,W) patch; your code forces divisibility by 28
        example = apply_crop_shim(
            example,
            (patchsize[0] // 2 * 28, patchsize[1] // 2 * 28),
            intr_aug=intr_aug,
        )
        # Convert masks to bool AFTER crop/resize ops are done.
        # Ensure shape is [N, H, W, 1] like your Objaverse loader.
        ctx_vm = example["context"]["valid_mask"]
        tgt_vm = example["target"]["valid_mask"]

        # crop shim might return [N,H,W] or [N,H,W,1]
        if ctx_vm.ndim == 3:
            ctx_vm = ctx_vm.unsqueeze(-1)
        if tgt_vm.ndim == 3:
            tgt_vm = tgt_vm.unsqueeze(-1)

        example["context"]["valid_mask"] = (ctx_vm > 0.33)
        example["target"]["valid_mask"]  = (tgt_vm > 0.33)

        # create placeholder pts3d like you currently do (until you plug in real ones)
        ctx_img = example["context"]["image"]
        tgt_img = example["target"]["image"]
        example["context"]["pts3d"] = torch.ones_like(ctx_img).permute(0, 2, 3, 1)  # [N,H,W,3]
        example["target"]["pts3d"] = torch.ones_like(tgt_img).permute(0, 2, 3, 1)

        return example
