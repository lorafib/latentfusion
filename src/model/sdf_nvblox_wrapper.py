import timeit
import os
import io
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import matplotlib.pyplot as plt
import math
import numpy as np
import torch
# matplotlib.use("Agg")  # headless backend for CI
from typing import Literal, Optional, Tuple
from dataclasses import dataclass
from jaxtyping import Float
try:
    from .utils import print_shape, stdout_redirector, stderr_redirector, calc_normals, _configure_cmu_font
except:
    from utils import print_shape, stdout_redirector, stderr_redirector, calc_normals, _configure_cmu_font
from pathlib import Path
import open3d as o3d

from src.model.encoder.vggt.utils.geometry import (
    batchify_unproject_depth_map_to_point_map,
    unproject_depth_map_to_point_map,
)

@dataclass
class MeshOutput:
    vertices: np.ndarray
    triangles:  np.ndarray
def extract_mesh_from_tsdf_grid(
    in_tsdf_grid,
    color_grid=None,
    bbox=None,
    out_path:None|Path="mesh.ply",
    bias=0.,
    output_transform=None,
) -> MeshOutput:
    
    resolution = in_tsdf_grid.shape[0]
    assert in_tsdf_grid.shape[1] == resolution and in_tsdf_grid.shape[2] == resolution, f"tsdf grid must be cubic, got {in_tsdf_grid.shape}"
    
    tsdf_grid = in_tsdf_grid.clone().detach()-bias
    
    tsdf = o3d.pipelines.integration.UniformTSDFVolume(
        resolution=resolution,            # number of voxels per side
        length=1.,                # physical size of the cube
        sdf_trunc=50.,            # truncation distance
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        # origin=np.array([-.5,-.5,-2.])
    )
    
    c = tsdf_grid.shape[-1]
    if isinstance(tsdf_grid, torch.Tensor):
        tsdf_grid = tsdf_grid.reshape(-1,c).cpu().numpy().astype(np.float64)
    else:
        tsdf_grid = tsdf_grid.reshape(-1,c).astype(np.float64)
    tsdf_grid = np.ascontiguousarray(tsdf_grid, np.float64)
    if tsdf_grid.shape[-1] == 1:
        tsdf_grid = np.concatenate([tsdf_grid, np.ones_like(tsdf_grid)], axis=-1)  # add weights
    tsdf_grid = np.ascontiguousarray(tsdf_grid, np.float64)
    
    if color_grid is None:
        color_grid = 128*np.ones((tsdf_grid.shape[0],3))
    else:
        if isinstance(color_grid, torch.Tensor):
            color_grid = 255*color_grid.reshape(-1,3).cpu().numpy().astype(np.float64)
        else:
            color_grid = 255*color_grid.reshape(-1,3).astype(np.float64)
        
    print(tsdf_grid.shape)
    o3d_vec = o3d.utility.Vector2dVector(tsdf_grid)
    tsdf.inject_volume_tsdf(o3d_vec)
    tsdf.inject_volume_color(o3d.utility.Vector3dVector(color_grid))
    mesh = tsdf.extract_triangle_mesh()
    
    vertices = np.asarray(mesh.vertices)
    vertices = vertices[...,[2,1,0]] # for reasons we need to swap x and z
    triangles = np.asarray(mesh.triangles)
    triangles = triangles[...,[2,1,0]] # for reasons we need to swap x and z
    
    
    if not bbox is None:
        mins = bbox[0].cpu().numpy()
        maxs = bbox[1].cpu().numpy()
        vertices = vertices*(maxs-mins) + mins
    if output_transform is not None:
        if isinstance(output_transform, torch.Tensor):
            output_transform = output_transform.detach().cpu().numpy()
        else:
            output_transform = np.asarray(output_transform)
        vertices_h = np.concatenate(
            [vertices, np.ones((vertices.shape[0], 1), dtype=vertices.dtype)],
            axis=-1,
        )
        vertices = (vertices_h @ output_transform.astype(vertices.dtype).T)[..., :3]
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    if not out_path is None:
        o3d.io.write_triangle_mesh(str(out_path), mesh)
    return MeshOutput(vertices=vertices, triangles=triangles)
    

# `out_path=None` means "return the rendered figure, write nothing". The default used
# to be the *string* "None", which passes the `is None` guard below, so every caller
# that only wanted the image (model_wrapper's slice plots) made matplotlib write a
# stray `None.png` into the process working directory, i.e. the repo root.
def plot_udf_slice(sdf, extent, out_path=None, xlabel="", ylabel="", title="", vmin=None, vmax=None, is_signed=True):
    
    # is_signed = sdf.min().item() < 0.
    lbl ="SDF"
    cmap = "bwr"
    if is_signed:
        pass
        # vmin, vmax = -0.5, +0.5 # hacky, but seems to be a good range... 
    else:
        # sdf = torch.log2(torch.clamp_min(sdf,1e-8))
        lbl = "DF"
        cmap= "turbo"
        # vmin, vmax = 0., 2.5
        
        
    
    smax = float(torch.nan_to_num(sdf.max(), nan=0.0).item())
    smin = float(torch.nan_to_num(sdf.min(), nan=0.0).item())
    
    if vmin is None or vmax is None:
        vmin, vmax = (smin, smax) if smax - smin > 0.1 else (-1.0, 1.0)
    print("plot min, max",vmin, vmax)
    
    _configure_cmu_font()
    fig = plt.figure(figsize=(5.25, 4), dpi=200)
    print(extent)
    im = plt.imshow(
        sdf.swapaxes(0,1).detach().cpu().numpy(),
        origin="lower",
        extent=extent,
        vmin=vmin, vmax=vmax,
        interpolation="nearest",
        aspect="equal",
        cmap=cmap,
    )
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.colorbar(im, shrink=0.8, label=lbl)
    try:
        import numpy as np
        ys_plot = np.linspace(extent[0], extent[1], sdf.shape[0])
        xs_plot = np.linspace(extent[2], extent[3], sdf.shape[1])
        Xp, Yp = np.meshgrid(xs_plot, ys_plot, indexing='ij')
        plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.0], linewidths=1.0, extent=extent)
        if is_signed:
            plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.0125], linewidths=0.6, extent=extent)
            plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.0250], linewidths=0.6, extent=extent)
            plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.0750], linewidths=0.6, extent=extent)
            plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.05], linewidths=0.5, extent=extent)
            plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[0.1], linewidths=0.5, extent=extent)
        # plt.contour(Yp, Xp, sdf.cpu().numpy().T, levels=[-3.0], linewidths=0.3)
    except Exception as e:
        print(e)
    plt.tight_layout()
    fig.canvas.draw()
    try: 
        img = fig.canvas.tostring_rgb() 
    except AttributeError: 
        buf = fig.canvas.tostring_argb() 
        cols, rows = fig.canvas.get_width_height() 
        img = np.frombuffer(buf, dtype=np.uint8).reshape(rows, cols, 4)[...,1:]
    if not out_path is None:
        plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return img, vmin, vmax


def _get_voxel_grid(device, batch_size: int, grid_size: Tuple[int, int, int] | int, 
                    mins:Float[torch.Tensor, "b 3"] | None = None, maxs:Float[torch.Tensor, "b 3"] | None = None, 
                    inclusive_end=False, overhang_end=False, coords_at_center=False, linearized=False
                ) -> torch.Tensor:
    
    assert batch_size == mins.shape[0] and batch_size ==  maxs.shape[0], f"{batch_size} != {mins.shape[0]} or {batch_size} !=  {maxs.shape[0]}"
    assert not(inclusive_end and coords_at_center), f"both should not be true! would lead to coords > 1.0 or > bbmax"
    
    if isinstance(grid_size, int):
        W,H,D = grid_size, grid_size, grid_size
    else:
        W,H,D = grid_size
    
    # linspace includes end --> we add + one remove the last row/column/.. if we don't want the end
    if not inclusive_end:
        W,H,D = W+1,H+1,D+1
    zs = torch.linspace(0, 1, D, device=device)
    ys = torch.linspace(0, 1, H, device=device)
    xs = torch.linspace(0, 1, W, device=device)
    
    if not inclusive_end and not overhang_end: # we might want to keep the inclusive end voxels 
        zs = zs[:-1]  
        ys = ys[:-1] 
        xs = xs[:-1]  
        
    if coords_at_center:
        zs = zs + 0.5/D
        ys = ys + 0.5/H
        xs = xs + 0.5/W
    
    zz, yy, xx = torch.meshgrid(zs, ys, xs, indexing="ij")        # [D,H,W]
    grid = torch.stack([xx, yy, zz], dim=-1)
    
    # add batch dim
    grid = grid.unsqueeze(0).repeat(batch_size,1,1,1,1)
    
    # map to coords if available (need to be applied after batchification)
    if not mins is None and not maxs is None:
        mins = mins.reshape(batch_size, 1,1,1, 3)
        maxs = maxs.reshape(batch_size, 1,1,1, 3)    
        grid = mins + grid * (maxs -mins)
    
    if linearized:
        grid = grid.reshape(batch_size, -1, 3)       # [M,3] ??
    
    return grid


def get_cartesian_min_max_box_qunatile(points, min_box_range=0.5):
    """_summary_

    Args:
        points (torch.Tensor): [B, N, 3]
    """
    sorted_points = torch.sort(points, dim=1, descending=False).values
    mins = sorted_points[:,int(points.shape[1]*0.0001)]
    maxs = sorted_points[:,int(points.shape[1]*0.9999)]
    
    # regular --> cartesian grid
    max_range = (maxs-mins).max(dim=-1,keepdim=True).values
    max_range = torch.clamp_min(max_range, min=min_box_range)
    center = 0.5*(mins+maxs)
    mins = center-0.5*max_range
    maxs = center+0.5*max_range
    
    return center, mins, maxs

    # alternative with mean / "median"
    # center = sorted_points[int(self.N*0.5)]
    # center = torch.mean(points, dim=1, keepdim=True)
    
    # for i in range(3):
    #     smaller = (points[:,i][points[:,i] < center[:,i]] - center[:,i]).mean(dim=1)
    #     print(smaller)
    # bigger = (points[points > center] - center).mean(dim=1)
    # mins = center + 2.*smaller
    # maxs = center + 2.*bigger


from dataclasses import dataclass
@dataclass
class DFQuery_Infos:
    bbox_mins: torch.Tensor
    bbox_maxs: torch.Tensor
    bbox_ranges: torch.Tensor
    query_vox_resolution: int
    query_vox_sizes: torch.Tensor
    impl: Literal["nvblox", "mesh", "not_defined"]

def calc_vox_sizes_iso(ranges, resolution):
    voxel_sizes = ranges/resolution
    return voxel_sizes

try:
    from nvblox_torch.sensor import Sensor
    from nvblox_torch.mapper import Mapper, QueryType
    from nvblox_torch.mapper_params import MapperParams, ProjectiveIntegratorParams, EsdfIntegratorParams, ViewCalculatorParams, BlockMemoryPoolParams
    from nvblox_torch.scene import Scene
    from nvblox_torch.rendering import render_depth_image, render_depth_and_color_image
    from nvblox_torch.constants import constants

    NVBLOX_AVAILABLE = True
    ESDF_UNKNOWN_DISTANCE = constants.esdf_unknown_distance()
except Exception as e:
    print("nvblox_torch not available, skipping import", e)

    NVBLOX_AVAILABLE = False
    # The sentinel the loss modules compare against. Duplicated here so they can
    # be imported without nvblox_torch; keep in sync with
    # nvblox_torch.constants.constants.esdf_unknown_distance().
    ESDF_UNKNOWN_DISTANCE = 100.0


NVBLOX_REQUIRED_MSG = (
    "nvblox_torch is required for TSDF fusion but is not installed.\n"
    "It is needed by `test.nvblox_enabled: true` and by "
    '`train.df_loss_from: "depth_gt"`.\n'
    "Either build it (see the nvblox section of README.md), or avoid the fusion "
    'path with `test.nvblox_enabled: false` / `train.df_loss_from: "mesh_gt"`.'
)

class TDFWrapper:
    def __init__(self,
                points:Optional[torch.Tensor]=None,
                depths:Optional[torch.Tensor]=None,
                extrinsics:Optional[torch.Tensor]=None,
                intrinsics:Optional[torch.Tensor]=None,
                images:Optional[torch.Tensor]=None,
                normals:Optional[torch.Tensor]=None,
                resolution:Optional[int]=None,
                trunc_dm_thresholds:Optional[float]=None,
                bbox=None, truncation=None, normalize=False):

        if not NVBLOX_AVAILABLE:
            raise ImportError(NVBLOX_REQUIRED_MSG)

        # tdf_input_args = [points,depths,extrinsics,intrinsics,images,normals,resolution,trunc_dm_thresholds]
        # torch.save(tdf_input_args, "test_args.pth")
        # exit()
        assert not depths is None and not extrinsics is None and not intrinsics is None and not images is None and not trunc_dm_thresholds is None, "nvblox TDF needs depth, extrinsics, intrinsics"

        # get dimensions from point cloud
        self.batches = points.shape[0] if points is not None else depths.shape[0]

        if not bbox is None:
            center, mins, maxs = bbox
        elif not points is None:
            center, mins, maxs = get_cartesian_min_max_box_qunatile(points)

        else:
            points = batchify_unproject_depth_map_to_point_map(
                    depths, extrinsics, intrinsics
                )
            for bidx in range(points.shape[0]):
                points[bidx][(depths[bidx].unsqueeze(-1) > trunc_dm_thresholds[bidx]).repeat(1,1,1,3)] = 0. # set all invalids to 0
                points[bidx][(depths[bidx].unsqueeze(-1) < 1e-4).repeat(1,1,1,3)] = 0. # set all invalids to 0
            center, mins, maxs = get_cartesian_min_max_box_qunatile(points.flatten(1,3))


        # preliminary boundaries,
        self.mins = mins                                              # [B,3]
        self.maxs = maxs                                              # [B,3]
        self.ranges = (self.maxs - self.mins).clamp(min=1e-12)        # [B,3]
        self.voxel_size = self.ranges.max(dim=-1).values / resolution
        self.resolution = resolution
        self.trunc_dm_thesholds = trunc_dm_thresholds

        print("mins, max, ranges, voxel_size, depths shape", self.mins, self.maxs, self.ranges, self.voxel_size, depths.shape)

        self.meshes: list = []
        self.mappers = self.init_nvblox_mappers(depths, extrinsics, intrinsics, images)

        self.mappers_memory = None

        for m in self.mappers:
            print("nvblox mlimits", m.tsdf_layer_view().get_block_limits())
            self.mappers_memory = m.tsdf_layer_view().num_allocated_bytes()/(1024*1024*1024)
            print("nvblox num allocated GB" ,m.tsdf_layer_view().num_allocated_bytes()/(1024*1024*1024))

        self.cached_query = None
        # print("mins max before", self.mins, self.maxs)
        # # update boundaries! mapper integration clamps depth maps --> smaller boundaries
        # for b in range(self.batches):
        #     self.mins[b],self.maxs[b] = self.mappers[b].tsdf_layer_view().get_block_limits()
        # self.ranges = (self.maxs - self.mins).clamp(min=1e-12)        # [B,3]

    def delete_mappers(self):
        if self.mappers is None:
            print("delete_mappers: mappers already deleted!!")
            return
        del self.mappers
        self.mappers = None

    def __del__(self):
        if hasattr(self, "mappers") and self.mappers is not None:
            for b in range(self.batches):
                self.mappers[b].clear()
            print("nblox mappers cleared")
       
    @torch.no_grad()      
    def init_nvblox_mappers(self, 
                depths:     torch.Tensor, 
                extrinsics: torch.Tensor, 
                intrinsics: torch.Tensor, 
                images:     torch.Tensor
            ):

        start = timeit.default_timer()
        on_device_0 = self.ranges.device == torch.device("cuda", 0)
    
        # adapt inputs if neccessary
        intrinsics = intrinsics.cpu().contiguous()

        extrinsics4x4 = extrinsics
        if extrinsics.shape[2] == 3: 
            extrinsic_padding = (
                torch.tensor([0, 0, 0, 1], device=extrinsics.device, dtype=extrinsics.dtype)
                .view(1, 1, 1, 4)
                .repeat(*extrinsics.shape[:2], 1, 1)
            )
            extrinsics4x4 = torch.cat([extrinsics4x4, extrinsic_padding], dim=2) # TODO inverse?
        extrinsics4x4 = extrinsics4x4.inverse().cpu().contiguous()
        
        # images: (1, 143, 3, 448, 448)
        if images.shape[2] == 3:
            images = images.permute(0,1,3,4,2)
            images = (images * 255.0).to(torch.uint8).contiguous()
        
        # deppths: (1, 143, 448, 448, 1)
        if depths.ndim == 5:
            depths = depths.squeeze(-1).contiguous()
        assert depths.ndim == 4
            
            
            # imgs (1, 14, 3, 448, 448)
        print("dm thresholds", self.trunc_dm_thesholds)
        print("depth median", depths.median(), depths.mean(), depths.max())
        print("integrator max len", math.sqrt(3) * self.ranges.max())
        # mesh = mappers[0].get_color_mesh().to_open3d()
        # open3d.io.write_triangle_mesh(f"mesh_b{0}_{self.resolution}.ply", mesh)
            
        mappers = []
        out_buf = io.BytesIO() 
        
            
        # render params
        MAX_STEPS = 248
        self.rendered_depth = []
        self.rendered_color = []
        
        depths_zero_to_inf = depths.clone()
        depths_zero_to_inf[depths_zero_to_inf < 1e-2] = torch.inf
        

        # Configure mapper parameters
        for b in range(self.batches):
            mapper_params = MapperParams()
            
            projective_integrator_params = ProjectiveIntegratorParams()
            #   projective_integrator_max_integration_distance_m defines the maximum depth from the camera that depth data is integrated into the reconstruction.
            projective_integrator_params.projective_integrator_max_integration_distance_m = self.trunc_dm_thesholds[b].item() # TODO?
            projective_integrator_params.projective_integrator_truncation_distance_vox = 3.*(self.resolution/64)
            mapper_params.set_projective_integrator_params(projective_integrator_params)

            bbox_diag = math.sqrt(3) * self.ranges[b].max().item()
            # esdf_integrator_params
            esdf_integrator_params = EsdfIntegratorParams()
            esdf_integrator_params.esdf_integrator_max_distance_m = bbox_diag
            mapper_params.set_esdf_integrator_params(esdf_integrator_params)
            
            block_mem_pool_params = BlockMemoryPoolParams()
            block_mem_pool_params.num_preallocated_blocks = 8192
            block_mem_pool_params.expansion_factor = 1.5
            mapper_params.set_block_memory_pool_params(block_mem_pool_params)
            
            # view clacluator params
            # view_calculator_params = ViewCalculatorParams()
            # view_calculator_params.raycast_subsampling_factor = 2 # TODO?
            # mapper_params.set_view_calculator_params(view_calculator_params)
            

            # init mappers for all batches
            mappers += [Mapper(voxel_sizes_m=self.voxel_size[b].item(),
                                            mapper_parameters=mapper_params)]
            
            tsdf_layer = mappers[b].tsdf_layer_view()
            # integrate points via depth maps
            views = depths_zero_to_inf.shape[1]
            print("num views in df fusion", views)
            for v in range(views):
                sensor = Sensor.from_camera_matrix(intrinsics[b][v], depths[b][v].shape[1], depths[b][v].shape[0])
                mappers[b].add_depth_frame(depths_zero_to_inf[b][v], extrinsics4x4[b][v], sensor)
                mappers[b].add_color_frame(images[b][v], extrinsics4x4[b][v], sensor)
                # if v % 4 == 0:                        
            print("num active blocks", tsdf_layer.num_blocks())
            mappers[b].update_esdf()
            
            # get mesh
            mappers[b].update_color_mesh()
            if on_device_0:
                self.meshes += [mappers[b].get_color_mesh().to_open3d()]
            color_layer = mappers[b].color_layer_view()
            
            
            # render images
            if on_device_0:
                SURFACE_EPS = self.voxel_size[b].item() *0.45
                depths_l = []
                albedo_l = []
                for v in range(views):
                # for pose in view_poses:
                    depth_image, color_image = render_depth_and_color_image(
                        tsdf_layer,
                        color_layer,
                        extrinsics4x4[b][v],#.inverse(),
                        intrinsics[b][v],
                        images[b][v].shape[0],
                        images[b][v].shape[1],
                        bbox_diag,
                        MAX_STEPS,
                        SURFACE_EPS
                    )

                    # Check that we get some non-background depths
                    depth_image = torch.clamp_min(depth_image, 0.0)
                    non_background_depths = depth_image[depth_image > 0.0]
                    # assert len(non_background_depths) > 0
                    
                    
                    depths_l += [depth_image]
                    albedo_l += [color_image]
                self.rendered_depth += [torch.stack(depths_l, dim=0)]
                self.rendered_color += [torch.stack(albedo_l, dim=0)]

            
            
            # TODO also clear color mesh layer (doesn't have interface yet :( )
            color_layer.clear()
            
            # free up some more space
            tsdf_layer.clear()
        
        
        if on_device_0:
            self.rendered_depth = torch.stack(self.rendered_depth, dim=0)
            self.rendered_color = torch.stack(self.rendered_color, dim=0).permute(0,1,4,2,3).float()/255.
        else:
            self.rendered_depth = None
            self.rendered_color = None
    
        
        print("nvblox tdf setup time:", timeit.default_timer() - start)  
        return mappers
    
    
    @torch.no_grad()           
    def export_mesh_nvblox(self, bidx, out_dir: Path, base_name="gt_mesh_nvblx_tsdfres"):
        if self.mappers is None: 
            print("export_mesh_nvblox: mappers already deleted!!")
            return
        if self.ranges.device == torch.device("cuda", 0) and bidx < len(self.mappers):
            o3d.io.write_triangle_mesh(str(out_dir / f"{base_name}-{self.resolution}_{bidx}.ply"), self.meshes[bidx])      
        else:
            print("mappers not on device 0, cannot export mesh")
    
    @torch.no_grad()           
    def query_nblox(self, query_points):
        """
        Compute (signed or unsigned) distances at query points q with explicit
        point/normal tensors so batch dims always agree.
        """
        
        Bq, M, _ = query_points.shape
        assert Bq == self.batches, f"Batch mismatch: q has {Bq}, points has {self.batches}"
       
        out = torch.empty((Bq, M), device=query_points.device, dtype=query_points.dtype)

        for b in range(self.batches):
            print_shape(query_points[b], "q")
            # Warning: nvblox query_layer actually ecpects 4 dimensions, but doc states 3. 4th dimension is probably the sphere radius
            # res = self.mappers[b].query_layer(QueryType.ESDF, torch.cat([query_points[b], query_points.new_zeros(M,1)], dim=-1))
            
            res = self.mappers[b].query_differentiable_layer(QueryType.ESDF, query_points[b])
            print_shape(res, "res")
            out[b] = res.squeeze(-1) 
        return out
    
    def query(self, query_points, truncation=None, normalize=None, batch=None):
        if self.mappers is None:
            print("query: mappers already deleted!!")
            return 42

        vals = self.query_nblox(query_points)
        assert vals.device == query_points.device
        return vals

    def voxel_sizes_for_resolution(self, resolution):
        # assumes cubical voxels!!
        return calc_vox_sizes_iso(self.ranges[:,0, None], resolution)
    
    def get_query_infos(self, resolution) -> DFQuery_Infos:
        
        assert torch.allclose(self.ranges[:,0], self.ranges[:,1]) and torch.allclose(self.ranges[:,0], self.ranges[:,2])
        return DFQuery_Infos(
            self.mins, self.maxs, self.ranges,
            resolution, self.voxel_sizes_for_resolution(resolution).view(self.batches,1),
            "nvblox"
        )

@torch.no_grad()           
def query_nblox_mapper(query_points, mappers):
    """
    Compute (signed or unsigned) distances at query points q with explicit
    point/normal tensors so batch dims always agree.
    """
    
    Bq, M, _ = query_points.shape
    Bm = len(mappers)
    assert Bq == Bm, f"Batch mismatch: q has {Bq}, mapper has {Bm}"
    
    out = torch.empty((Bq, M), device=query_points.device, dtype=query_points.dtype)

    for b in range(Bq):
        print_shape(query_points[b], "q")
        # Warning: nvblox query_layer actually ecpects 4 dimensions, but doc states 3. 4th dimension is probably the sphere radius
        # res = self.mappers[b].query_layer(QueryType.ESDF, torch.cat([query_points[b], query_points.new_zeros(M,1)], dim=-1))
        
        res = mappers[b].query_differentiable_layer(QueryType.ESDF, query_points[b])
        print_shape(res, "res")
        out[b] = res.squeeze(-1) 
    return out



from pysdf import SDF

# Mesh-GT sign test and for GT surface sampling read the global
# numpy RNG. Their results therefore depend on how many values upstream code has already consumed, not just on the seed.
# thus pinned in `validation_step` and `test_step` for reproducibility.
MESH_GT_RNG_SEED = 0
@contextmanager
def pinned_numpy_rng(seed: int = MESH_GT_RNG_SEED):
    """Run a block with a fixed global numpy RNG state, then restore the old one.

    Restoring serves two purposes: the surrounding pipeline's RNG stream is left
    untouched, and the wrapped calls stop consuming a data-dependent number of
    values, which is what makes the state drift between runs.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def calc_somewhat_robust_sdf_from_mesh(mesh, points, sdf=None):
    # print("calc_somewhat_robust_sdf_from_mesh: mesh", mesh.vertices.shape, mesh.faces.shape, "points", points.shape)
    if sdf is None:
        sdf = SDF(mesh.vertices, mesh.faces, robust=False); # (num_vertices, 3) and (num_faces, 3)
    print("sdf points", points.shape)
    sdf_values = np.abs(sdf(points))
    # The sign is decided by ray parity, which draws from the global numpy RNG for
    # ambiguous points. Callers that need a reproducible result wrap the call in
    # `pinned_numpy_rng()`; training deliberately does not.
    inside = ~mesh.ray.contains_points(points)
    sign = (inside.astype(int) * 2) - 1.0
    sdf_values *= sign
    print("sdf values", sdf_values.shape, sdf_values.min(), sdf_values.max())
    return sdf_values # inside -> negative, outside -> positive



   
try:  
    from encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map
except:
    from .encoder.vggt.utils.geometry import batchify_unproject_depth_map_to_point_map

import time
if __name__ == "__main__":
    from nvblox_torch.examples.utils.scenes import get_single_sphere_scene_mapper

    # pylint: disable=C0103
    out_path="nvblox_rendering"
    
    # scene params
    scene_size_m    = 10.0
    sdf_noise       = 0.005
    color_noise     = 10
    max_cube_size   = 0.2*scene_size_m
    max_sphere_size = 0.15*scene_size_m
    
    # cam params
    num_views = 10
    max_cam_height = -2 #(scene_size_m-1.0) #(-y is up)
    min_cam_height = -1.0 #(-y is up)
    cam_look_at_noise = 0.1
    cam_circle_traj_radius = 3.0
    WIDTH = 448
    HEIGHT = 448
    FU = 300
    FV = 300
    CU = WIDTH/2
    CV = HEIGHT/2
    
    # render params
    MAX_RAY_LENGTH = math.sqrt(3) * scene_size_m
    MAX_STEPS = 200
    SURFACE_EPS = 0.05
    
    # shading params
    color_ambient_weight = 0.25
    LIGHT_DIR = torch.nn.functional.normalize(0.2*torch.randn(3, device="cuda")+torch.tensor([1.0, -1.5, 1.0], dtype=torch.float32, device="cuda"), dim=0)

    
    torch.manual_seed(42)
    
    
    # TODO 
    # check VGGT quality on duffuse lit images
    # setup a dataloader... urgh?
    # test whether nvblox works within dataloader

    def create_mapper_for_random_scene(
        scene_size_m: float = 10.0,
        voxel_size_m: float = 0.05,
    ) -> Mapper:
        """Get a mapper containing a scene with a single sphere at a given position.

        Args:
            scene_size_m (float): The side length of the bounding cube spanning the scene.
            voxel_size_m (float): The size of the voxels.
        """
        
        scene = Scene()
        margin = 4.*voxel_size_m
        scene.set_aabb([-scene_size_m / 2 -margin, -scene_size_m-margin , -scene_size_m / 2- margin],
                    [scene_size_m / 2 +margin, +margin, scene_size_m / 2 +margin])
        
        # scene aabb is a cube sitting on the ground plane, expanded by scene size
        # forward z, down y, right x
        # ground
        scene.add_primitive('plane', [0., 0., 0., 0., -1., 0.])
        
        # add walls and ceiling for "indoor"
        if torch.rand(1).item() < 1.0:
            # ceiling
            scene.add_primitive('plane', [0., -scene_size_m, 0., 0., 1., 0.])
            
            scene.add_primitive('plane', [-scene_size_m / 2, 0., 0., 1., 0., 0.])
            scene.add_primitive('plane', [ scene_size_m / 2, 0., 0.,-1., 0., 0.])
            scene.add_primitive('plane', [0., 0., -scene_size_m / 2, 0., 0., 1.])
            scene.add_primitive('plane', [0., 0.,  scene_size_m / 2, 0., 0.,-1.])
            
        def place_cube_on_ground():
            color = 255.*torch.rand(3)
            size = max_cube_size*torch.rand(3) + margin
            # size[1] *= -1
            center = -scene_size_m / 2. + scene_size_m*torch.rand(3)
            center[1] = -size[1] / 2. 
            scene.add_primitive('cube', list(center)+list(size)+list(color))
    
        def place_sphere_on_ground():
            color = 255.*torch.rand(3)
            radius = max_sphere_size*torch.rand(1) + margin
            center = -scene_size_m / 2. + scene_size_m*torch.rand(3)
            center[1] = -radius[0] / 2.             
            scene.add_primitive('sphere', list(center)+list(radius)+list(color))
            
            
        for i in range(10): #torch.randint(low=1,high=5,size=(1,))):
            place_cube_on_ground()
            place_sphere_on_ground()
        
        # scene.add_primitive('cube', [-radius_m+1, -radius_m+1, -radius_m+1, radius_m+1, radius_m+1, radius_m+1, 255., 10., 255. ])

        # Set the max ESDF distance to the diagonal of the scene to
        # propagate distances all over the scene
        esdf_integrator_params = EsdfIntegratorParams()
        esdf_integrator_params.esdf_integrator_max_distance_m = math.sqrt(3) * scene_size_m
        mapper_params = MapperParams()
        mapper_params.set_esdf_integrator_params(esdf_integrator_params)
        
        projective_integrator_params = ProjectiveIntegratorParams()
        #   projective_integrator_max_integration_distance_m defines the maximum depth from the camera that depth data is integrated into the reconstruction.
        projective_integrator_params.projective_integrator_max_integration_distance_m = 1.1* math.sqrt(3) * scene_size_m # TODO?
        mapper_params.set_projective_integrator_params(projective_integrator_params)
        block_mem_pool_params = BlockMemoryPoolParams()
        block_mem_pool_params.num_preallocated_blocks = 131072
        block_mem_pool_params.expansion_factor = 1.5
        mapper_params.set_block_memory_pool_params(block_mem_pool_params)

        # Mapper with the scene inside
        return scene.to_mapper([voxel_size_m], mapper_parameters=mapper_params)

    def apply_noise(t, var):
        mins, maxs, typet = t.min(), t.max(), t.dtype
        t = t.to(torch.float32) + (torch.randn(*t.shape) * var).to(device=t.device)
        t = torch.clamp(t, mins, maxs).to(typet)
        return t 

    def sample_cam_traj(num_views):
        K = torch.tensor([[FU, 0, CU], [0, FV, CV], [0, 0, 1]], dtype=torch.float32)
        look_at = [0.0, 0.0, 0.0] 
        cam_height = (max_cam_height-min_cam_height)*torch.rand(1)+min_cam_height

        view_poses = [torch.eye(4, dtype=torch.float32) for _ in range(num_views)]

        # Place cameras in a circle around look_at,
        for i in range(num_views):
            look_at_t = torch.tensor(look_at) + torch.randn(3) * cam_look_at_noise
            angle = (i / num_views) * 2 * math.pi
            cam_pos = look_at_t + cam_circle_traj_radius*torch.tensor([math.sin(angle), cam_height, math.cos(angle)])
            view_poses[i][:3, 3] = cam_pos
            # z is forward, y is down, x is right
            z_axis = torch.nn.functional.normalize(look_at_t - cam_pos, dim=0)
            down = -torch.tensor([0.0, 1.0, 0.0])
            x_axis = torch.nn.functional.normalize(torch.cross(z_axis, down), dim=0)
            y_axis = torch.cross(z_axis, x_axis)
            view_poses[i][:3, :3] = torch.stack([x_axis, y_axis, z_axis], dim=1)
            # print(view_poses[i])
        extrinsics = [v.inverse() for v in view_poses]
        
        return extrinsics, view_poses, K


    def test_rendering() -> torch.Tensor:
        # Test scene
        mapper = create_mapper_for_random_scene(voxel_size_m=0.075 )
        tsdf_layer = mapper.tsdf_layer_view()
        
        # apply noise to sdf and color
        block_indices = tsdf_layer.get_all_block_indices()
        color_layer = mapper.color_layer_view()
        for block_index in block_indices:
            # color_layer.allocate_block_at_index(block_index)
            color_block = color_layer.get_block_at_index(block_index)
            color_block[...,:] = apply_noise(color_block[...,:],color_noise)
            tsdf_block = tsdf_layer.get_block_at_index(block_index)
            tsdf_block[..., 0] = apply_noise(tsdf_block[..., 0],sdf_noise)  
        assert tsdf_layer.num_allocated_blocks() == color_layer.num_allocated_blocks()

        # get cameras
        extrinsics, view_poses, K = sample_cam_traj(num_views)
        
        depths_l = []
        albedo_l = []
        for pose in view_poses:
            depth_image, color_image = render_depth_and_color_image(
                tsdf_layer,
                color_layer,
                pose,
                K,
                HEIGHT,
                WIDTH,
                MAX_RAY_LENGTH,
                MAX_STEPS,
                SURFACE_EPS
            )

            # Check that we get some non-background depths
            non_background_depths = depth_image[depth_image > 0.0]
            # assert len(non_background_depths) > 0
            
            depths_l += [depth_image]
            albedo_l += [color_image]

        # list:V x [H,W] --> (B, V, H, W, 1)
        depths = torch.stack(depths_l, dim=0).unsqueeze(-1).unsqueeze(0)
        albedo = torch.stack(albedo_l, dim=0).unsqueeze(0).to(dtype=torch.float32) / 255.# (B, V, H, W, 3)
        
        extrinsics = torch.stack(extrinsics, dim=0).unsqueeze(0) # (B, V, 4, 4)
        intrinsics = K.unsqueeze(0).unsqueeze(0).repeat(1, num_views, 1, 1) # (B, V, 3, 3)
        
        world_pos = batchify_unproject_depth_map_to_point_map(depths, extrinsics.cuda(), intrinsics.cuda()) # (B, V, H, W, 3)

        # shade colors based on normal and light dir
        world_pos_bvchw = world_pos.flatten(0,1).permute(0,3,1,2) # (B*V, 3, H, W)
        normals = calc_normals(world_pos_bvchw)                   # (B*V, 3, H, W)
        normals = normals.reshape(1, num_views, 3, HEIGHT, WIDTH).permute(0,1,3,4,2)
        
        colors = color_ambient_weight*albedo + albedo * torch.clamp((normals *LIGHT_DIR).sum(dim=-1, keepdim=True), min=0.0)
        print(colors.min(), colors.max(), colors.mean())

     
        plot = True
        for v in range(num_views):
            fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4)
            ax1.imshow(depths[0,v].cpu().numpy())
            ax1.set_title('Depth')
            ax2.imshow(colors[0,v].cpu().numpy())
            ax2.set_title('Color')
            ax3.imshow(world_pos[0,v].cpu().numpy())
            ax3.set_title('world pos')
            ax4.imshow((0.5*normals[0,v]+0.5).cpu().numpy())
            ax4.set_title('Noramls')
            plt.tight_layout()
            fig.canvas.draw()
            try: 
                img = fig.canvas.tostring_rgb() 
            except AttributeError: 
                buf = fig.canvas.tostring_argb() 
                cols, rows = fig.canvas.get_width_height() 
                img = np.frombuffer(buf, dtype=np.uint8).reshape(rows, cols, 4)[...,1:]
            if not out_path is None:
                plt.savefig(f"{out_path}_{v}.png", bbox_inches="tight")
            plt.close()

        # Check that the color image is red where the rays hit the sphere
        # non_background_colors = color_image[color_image > 128]
        # assert len(non_background_colors) > 0
        # assert torch.all(non_background_colors == 255)
        

        mesh = mapper.get_color_mesh().to_open3d()
        o3d.io.write_triangle_mesh(str(out_path)+".ply", mesh)
        
        return colors.to(dtype=torch.float32), depths, world_pos, normals, extrinsics, intrinsics

    for i in range(4):
        colors, depths, world_pos, normals, extrinsics, intrinsics = test_rendering()
        torch.save([colors, depths, world_pos, normals, extrinsics, intrinsics], "synth_test_batch.pth")
        break
    
    
    ## MEM CHECK TEST CODE
    
    # if __name__ == "__main__":
    
    #     with torch.no_grad():

    #         os.system("(echo \"start\n\" ; nvidia-smi) > memcheck_smi2.txt")
    #         input_args = torch.load("test_args.pth")
            
    #         def wrap():
    #             # [points,depths,extrinsics,intrinsics,images,normals,resolution,trunc_dm_thresholds]
    #             os.system("(echo \"before\n\" ; nvidia-smi) >> memcheck_smi2.txt")
    #             tdf = TDFWrapper(*input_args)
    #             os.system("(echo \"after\n\" ; nvidia-smi) >> memcheck_smi2.txt")
    #             del tdf
                
    #             sums = 0 
    #             for i in range(100):
    #                 sums += i
    #             print(sums)
    #             torch.cuda.empty_cache()
                
    #             # while not gc.is_finalized(tdf):
    #             time.sleep(1)
                
            
    #         for i in range(10):
    #             wrap()
                
    #         del input_args
    #         os.system("(echo \"final\n\" ; nvidia-smi) >> memcheck_smi2.txt")
    #         exit()

