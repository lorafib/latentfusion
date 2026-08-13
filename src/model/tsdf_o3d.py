import numpy as np
import torch
import open3d as o3d


from .sdf_nvblox_wrapper import plot_udf_slice

if __name__ == "__main__":
    
    tsdf = o3d.pipelines.integration.UniformTSDFVolume(
        resolution=32,            # number of voxels per side
        length=1.,                # physical size of the cube
        sdf_trunc=0.1,            # truncation distance
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=np.array([-.5,-.5,-2.])
    )
    
    test_volume = np.linspace(-1,1,32, dtype=np.float64)[None, None, :, None].repeat(32, axis=0).repeat(32, axis=1)
    print(test_volume.shape)
    test_volume =  test_volume.reshape(-1,1)
    test_volume = np.concatenate([test_volume, np.ones_like(test_volume)], axis=-1)  # add weights
    
    test_volume_color = 128*np.ones((test_volume.shape[0],3))
    
    tsdf.inject_volume_tsdf(o3d.utility.Vector2dVector(test_volume))
    tsdf.inject_volume_color(o3d.utility.Vector3dVector(test_volume_color))
    mesh = tsdf.extract_triangle_mesh()
    o3d.io.write_triangle_mesh("test_o3d_volumeinjexted_mesh.ply", mesh)
    
    exit()
    
    
    l = torch.load("test_batch0.pth")
    distill_infos, batched_views = l[0], l[1]
    
    print(distill_infos.keys(), batched_views.keys())
    
    b, v, h, w, _ = distill_infos["depth_map"].shape
    
    print(distill_infos["depth_map"].shape,distill_infos["depth_map"].max(),distill_infos["depth_map"].mean())
    print(batched_views["image"].shape)
    
    bidx = 0
    
    intrinsics = batched_views["intrinsics"]
    intrinsics[:, :, 0] = intrinsics[:, :, 0] * w
    intrinsics[:, :, 1] = intrinsics[:, :, 1] * h
    
    extrinsics = distill_infos["extrinsic"]    
    print(intrinsics, extrinsics)
    
    
    # init tsdf
    resolution = 512
    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.0025,
        sdf_trunc=0.1,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    center=distill_infos["pts_all"].flatten(0,-2).min(dim=0)[0].squeeze().cpu().numpy()
    print(center)
    # tsdf = o3d.pipelines.integration.UniformTSDFVolume(
    #     resolution=resolution,            # number of voxels per side
    #     length=1.,                # physical size of the cube
    #     sdf_trunc=0.1,            # truncation distance
    #     color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    #     origin=np.array([-.5,-.5,-2.])
    # )
    
    for view in range(v):
        
        rgb     = o3d.geometry.Image((batched_views["image"][bidx, view].permute(1,2,0).contiguous().cpu().numpy() * 255).astype("uint8"))
        depth   = o3d.geometry.Image((distill_infos["depth_map"][bidx, view].contiguous().squeeze().cpu().numpy() * 1000).astype("uint16"))
        o3d_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(color=rgb, depth=depth, depth_trunc=1.5, convert_rgb_to_intensity=False)
        print(o3d_rgbd.get_min_bound(),o3d_rgbd.get_max_bound())
        pintri = o3d.camera.PinholeCameraIntrinsic()
        pintri.set_intrinsics(w, h, intrinsics[bidx, view, 0, 0].item(), intrinsics[bidx, view, 1, 1].item(), intrinsics[bidx, view, 0, 2].item(), intrinsics[bidx, view, 1, 2].item())
        extri = np.eye(4)
        extri[:3, :4] = extrinsics[bidx, view].cpu().numpy().astype(np.float64)
        
        # tsdf.integrate(image=o3d_rgbd, intrinsic=pintri, extrinsic=np.linalg.inv(extri))
        tsdf.integrate(image=o3d_rgbd, intrinsic=pintri, extrinsic=extri)

        
    # Extract TSDF field
    tsdf_vec = tsdf.extract_volume_tsdf()

    # Convert to numpy array
    tsdf_np = np.asarray(tsdf_vec)  # shape: (N_voxels, 2), columns = [tsdf, weight]

    # Separate fields
    tsdf_values = tsdf_np[:, 0]
    weights = tsdf_np[:, 1]

    # Reshape into a 3D grid
    res = tsdf.resolution
    tsdf_grid = tsdf_values.reshape((res, res, res))
    weights_grid = weights.reshape((res, res, res))

    print(tsdf_grid.shape)  
    print(weights_grid.shape)
    print(tsdf_grid.mean())  
    print(weights_grid.mean())
    
    for i in range(10):
        plot_udf_slice(torch.tensor(tsdf_grid[int(i/10*resolution), :, :]), extent=[-1,1,-1,1],out_path=f"test_o3dtsdf_plot_x+{i}.png" )
        plot_udf_slice(torch.tensor(tsdf_grid[:, int(i/10*resolution),:]), extent=[-1,1,-1,1],out_path=f"test_o3dtsdf_plot_y+{i}.png" )
        plot_udf_slice(torch.tensor(tsdf_grid[:,:,int(i/10*resolution)]), extent=[-1,1,-1,1],out_path=f"test_o3dtsdf_plot_z+{i}.png" )
    
    # pcd = tsdf.extract_point_cloud()
    # print(pcd)
    # o3d.io.write_point_cloud("test_o3dtsdf_uni.ply", pcd)
    
    # mesh = tsdf.extract_triangle_mesh()
    # o3d.io.write_triangle_mesh("test_o3dtsdf_mesh_uni.ply", mesh)
    
    # for view in range(v):
    #     # Ensure color image is HxWx3 uint8
    #     color_np = batched_views["image"][bidx, view].cpu().numpy()
    #     if color_np.shape[0] == 3:
    #         color_np = np.transpose(color_np, (1, 2, 0))  # CxHxW -> HxWxC
    #     color_np = (color_np * 255).astype(np.uint8)
    #     # Ensure depth image is HxW uint16
    #     depth_np = distill_infos["depth_map"][bidx, view].cpu().numpy()
    #     depth_np = (depth_np * 1000).astype(np.uint16)
    #     # Create Open3D RGBD image
    #     o3d_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
    #         o3d.geometry.Image(color_np),
    #         o3d.geometry.Image(depth_np),
    #         convert_rgb_to_intensity=False
    #     )
    #     pintri = o3d.camera.PinholeCameraIntrinsic()