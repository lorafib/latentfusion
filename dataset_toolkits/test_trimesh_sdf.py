import trimesh
import numpy as np
from pysdf import SDF
import imageio
import os
from scipy.ndimage import median_filter
import src.model.sdf_nvblox_wrapper as tdf
import matplotlib.pyplot as plt

import numpy as np
from scipy import ndimage



# Load the triangle mesh (replace 'path_to_mesh.obj' with your mesh file path)
# water tight looking teapot
# mesh = trimesh.load('/path/to/datasets/trellis_objaverse/renders/0a0f2410451bdd27649f7dfac63b4bc9a465d22a4f03a37c954d2b8c6058a51f/mesh.ply')
mesh = trimesh.load('/path/to/datasets/trellis_objaverse/renders/0a1eb5501eb0f62abc2ed9898ddca5a3d982b456aca105f92caa3ef65c57a1c5/mesh.ply')
# mesh = trimesh.load("/path/to/datasets/trellis_objaverse/renders/00037b98ba7911f160865576233b872993ca46bdfdc1a71d2384a4e85ea3026f/mesh_only_visible.ply")
# mesh = trimesh.load('visible_triangles.ply')


# Load some mesh (don't necessarily need trimesh)
sdf = SDF(mesh.vertices, mesh.faces, robust=False); # (num_vertices, 3) and (num_faces, 3)

def calc_somewhat_robust_sdf_from_mesh(mesh, points, sdf=None):
    if sdf is None:
        sdf = SDF(mesh.vertices, mesh.faces, robust=False); # (num_vertices, 3) and (num_faces, 3)

    sdf_values = np.abs(sdf(points))
    inside = ~mesh.ray.contains_points(points)
    sign = (inside.astype(int) * 2) - 1.0
    sdf_values *= sign
    
    return sdf_values # inside -> negative, outside -> positive


print("is watertight", mesh.is_watertight)

resolution=48
sample_points = "grid"
num_points = resolution**3  # Number of random points
anim_frames = resolution
z_anim_offset = np.linspace(-0.5, 0.5, resolution)


if sample_points == "random":
    # Sample random points within [-0.5, 0.5]
    points = np.random.uniform(-0.5, 0.5, size=(num_points, 3))
elif sample_points == "grid":
    # Create a grid of points within [-0.5, 0.5]
    linspace = np.linspace(-0.5, 0.5, resolution)
    x, y, z = np.meshgrid(linspace, linspace, linspace)
    points = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T
elif sample_points == "slice":
    # Create a slice of points at z=0 within [-0.5, 0.5]
    linspace = np.linspace(-0.5, 0.5, resolution)
    x, y = np.meshgrid(linspace, linspace)
    z = np.zeros_like(x)
    points = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T

# # Compute the closest points on the mesh and distances
# closest_points, distances, triangle_ids = trimesh.proximity.closest_point(mesh, points)

# # Determine the SDF values
# # Points inside the mesh will have negative distances, outside will have positive distances
# sdf_values = distances.copy()
# inside = mesh.contains(points)
# sdf_values[inside] *= -1

def regularize_sdf_sign_outside_negative(
    sdf_grid,
    pad=1,
    iters=2,
):
    """
    sdf_grid: 3D numpy array of signed distances (may have sign flips)
    pad: number of voxels to pad on each side
    iters: morphological cleanup iterations

    Output convention:
        inside  -> negative
        outside -> positive
    """

    dims = len(sdf_grid.shape)
    # ---- Pad grid ----
    # Pad with negative values to guarantee padded region is "outside"
    sdf_padded = np.pad(
        sdf_grid,
        pad_width=pad,
        mode="constant",
        constant_values=np.max(np.abs(sdf_grid)),
    )

    # inside = negative
    inside = sdf_padded < 0

    # ---- Step 1: local cleanup ----
    if iters > 0:
        structure = np.ones(dims*(3,))
        for _ in range(iters):
            inside = ndimage.binary_closing(inside, structure)
            inside = ndimage.binary_opening(inside, structure)

    # ---- Step 2: global consistency (flood fill from padded boundary) ----
    # outside_seed = np.zeros_like(inside, dtype=bool)
    # outside_seed[[0, -1], :, :] = True
    # outside_seed[:, [0, -1], :] = True
    # outside_seed[:, :, [0, -1]] = True

    # reachable_outside = ndimage.binary_propagation(
    #     ~inside,
    #     mask=~inside,
    #     structure=np.ones(dims*(3,)),
    #     border_value=1
    #     # seed=outside_seed,
    # )

    # inside = ~reachable_outside

    # ---- Reapply sign convention ----
    sdf_padded = np.where(
        inside,
        -np.abs(sdf_padded),   # inside -> negative
        np.abs(sdf_padded),  # outside -> positive
    )

    # ---- Remove padding ----
    if pad > 0:
        slicer = tuple(slice(pad, -pad) for _ in range(dims))
        sdf_out = sdf_padded[slicer]
    else:
        sdf_out = sdf_padded

    return sdf_out



def plot_sdf_slice(points, sdf_values):

    # Create a scatter plot of the points colored by their SDF values
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    sc = ax.scatter(points[:, 0], points[:, 1], points[:,2], c=sdf_values, cmap='coolwarm', s=1, vmin=-0.05, vmax=0.05)
    plt.colorbar(sc, label='SDF Value')
    # Add contour lines at specific SDF values
    mask = np.abs(sdf_values) < 0.01 #np.isclose(sdf_values, 0.0, atol=0.1)
    print(mask.sum())
    # ax.scatter(points[mask, 0], points[mask, 1], points[mask, 2], color='black', s=1)
    ax.set_zlim(-0.35, 0.35)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    plt.title('SDF Values Scatter Plot')
    
    # plt.savefig("trimesh_sdf.png")
    # plt.close()
if sample_points == "slice":
    for f, delta_z in enumerate(z_anim_offset):
        z = np.zeros_like(x) + delta_z
        points = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T
        # sdf_values = -sdf(points)
        # sdf_values = trimesh.proximity.signed_distance(mesh, points)
        
        sdf_values = np.abs(sdf(points))
        inside = mesh.ray.contains_points(points)
        sign = (inside.astype(int) * 2) - 1.0
        sdf_values *= sign
        
        # sdf_values = np.tanh(32.*sdf_values)
        # sdf_values = sdf_values.reshape(resolution,resolution)
        # sdf_values = regularize_sdf_sign_outside_negative(sdf_values)
        sdf_values = sdf_values.reshape(-1, 1)
        plot_sdf_slice(points, sdf_values)
        plt.savefig(f"trimesh_sdf{f}.png")
        plt.close()
        
    # Collect all the generated PNGs into a list
    images = []
    for f in range(len(z_anim_offset)):
        filename = f"trimesh_sdf{f}.png"
        images.append(imageio.imread(filename))

    # Save the images as an animated GIF
    imageio.mimsave("trimesh_sdf_animation.gif", images, duration=0.1)
    imageio.mimsave("trimesh_sdf_animation.mp4", images)

    # Optionally, remove the individual PNG files after creating the GIF
    for f in range(len(z_anim_offset)):
        filename = f"trimesh_sdf{f}.png"
        os.remove(filename)


# Compute some SDF values (negative outside);
# takes a (num_points, 3) array, converts automatically
# sdf_values = -sdf(points)
# sdf_values = trimesh.proximity.signed_distance(mesh, points)

sdf_values = calc_somewhat_robust_sdf_from_mesh(mesh, points, sdf)

# # Print or save the SDF values
# for point, sdf in zip(points, sdf_values):
#     print(f"Point: {point}, SDF: {sdf}")

if sample_points == "grid":
    sdf_values = sdf_values.reshape(resolution,resolution,resolution,1)
    sdf_values = sdf_values-1/(1.9*resolution)
    tdf.extract_mesh_from_tsdf_grid(sdf_values, out_path="trimesh_sdf_as_mesh_unfiltered.ply")
    sdf_values = sdf_values.reshape(resolution,resolution,resolution)
    sdf_values = regularize_sdf_sign_outside_negative(sdf_values)

    sdf_values = sdf_values.reshape(resolution,resolution,resolution,1)
    tdf.extract_mesh_from_tsdf_grid(sdf_values, out_path="trimesh_sdf_as_mesh_filtered.ply")


