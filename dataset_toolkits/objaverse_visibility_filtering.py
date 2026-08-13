import pyraymesh
import trimesh
import numpy as np
from pyraymesh import Mesh, ray_functions
import sys
import glob
import os


## THIS ASSUMES the objaverse scene layout: 
#       object bbox in [-0.5,0.5]^3, all cameras on sphere with radius 2
"""
This script processes a 3D mesh to identify visible triangles from a set of sampled rays. 
It uses a Fibonacci sphere to generate ray origins, samples ray directions towards mesh vertices, 
and computes intersections with the mesh. The script also supports optional mesh subdivision 
for finer granularity. The visible triangles are exported to a new mesh file, and a log file 
is generated with details about the input and output meshes, including visibility ratio and 
watertight properties.
"""


import matplotlib.pyplot as plt
phi = (1 + np.sqrt(5)) / 2  # golden ratio

def fibonacci_sphere(radius, num_points):
    i = np.arange(num_points)
    z = 1 - (2 * i) / (num_points - 1)  # z-coordinates
    theta = 2 * np.pi * i / phi  # angles
    x = np.sqrt(1 - z**2) * np.cos(theta)
    y = np.sqrt(1 - z**2) * np.sin(theta)
    points = np.stack([radius * x, radius * y, radius * z], axis=-1)
    
    return points

def sample_rays_from_to_vertices(origins, vertices, num_directions):
    # sample num_directions from vertices
    v_indices = np.random.choice(vertices.shape[0], size=num_directions, replace=True)
    sampled_vertices = vertices[v_indices][None, :, :]
    # sampled_vertices = np.repeat(vertices[v_indices], v_indices.shape[0], axis=0) 
    # pertub positions
    sampled_vertices = sampled_vertices + 0.005* np.random.randn(*sampled_vertices.shape)
    directions = sampled_vertices - origins[:, None, :]
    directions = directions / np.clip(np.linalg.norm(directions, axis=-1, keepdims=True), a_min=1e-6, a_max=None)
    
    origins = np.repeat(origins[:, None, :], num_directions, axis=1)
    origins = origins.reshape(-1,3)
    directions = directions.reshape(-1,3)
    return origins, directions

def sample_rays_from_to_center(origins,  num_directions):
    # sample num_directions from vertices
    
    directions = np.zeros_like(origins[None, :,:]) - origins[:, None, :]
    directions = directions / np.clip(np.linalg.norm(directions, axis=-1, keepdims=True), a_min=1e-6, a_max=None)
    
    origins = np.repeat(origins[:, None, :], num_directions, axis=1)
    origins = origins.reshape(-1,3)
    directions = directions.reshape(-1,3)
    
    directions = ray_functions.cone_direction_vectors(directions, 120., num_directions)
    
    return origins, directions
def preprocess_mesh(inpath, outpath, logpath):
    mesh = trimesh.load(inpath)
    input_mesh_watertight = mesh.is_watertight
    input_mesh_num_tris = len(mesh.faces)
    # print("is watertight", input_mesh_watertight)
    # print("load", inpath, "save to", outpath)
        
    
        
    # subdivide triangles to voxelsize
    subdivide = True
    if subdivide:
        # print(len(mesh.faces))
        mesh = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, max_edge=4/64))
        # print(len(mesh.faces))
        subdivided_mesh_num_tris = len(mesh.faces)

    visible_triangle_ids = np.array([], dtype=np.int32)
    cur_num_visible = 0
    for num_origins in [NUM_ORIGINS]: # memst3r_splat3d/ray_origins_100.ply
        origins = fibonacci_sphere(2.0, num_origins)
        
        # fig = plt.figure()
        # ax = fig.add_subplot(111, projection='3d')
        # sc = ax.scatter(origins[:, 0], origins[:, 1], origins[:, 2], c=origins[:, 1], cmap='coolwarm', s=1, vmin=-0.05, vmax=0.05)
        # plt.colorbar(sc, label='SDF Value')

        # ax.set_xlabel('X')
        # ax.set_ylabel('Y')
        # ax.set_zlabel('Z')
        # plt.title('SDF Values Scatter Plot')
        # plt.savefig(f"fib_points_{num_origins}.png")
        # plt.close()
        
        
        for num_directions in 10*[NUM_DIRS_PER_IT]: # memst3r_splat3d/ray_origins_100.ply
            origins_per_ray, directions = sample_rays_from_to_vertices(origins, mesh.vertices, num_directions)
            # origins_per_ray, directions = sample_rays_from_to_center(origins, num_directions)
            
            
            idx_tri = mesh.ray.intersects_first(
            # loc, idx_ray, idx_tri = mesh.ray.intersects_location(
                    origins_per_ray, directions, 
                    # multiple_hits=False
                )
            
            # print("num hits", len(loc))
            # print("coords", loc[:10])
            
            # print("vertices", mesh.vertices[mesh.faces[idx_tri,:]][:10])
            # print("result tri ids", idx_tri[:10])
            # print(idx_tri[:10])
            visible_triangle_ids = np.unique(np.concatenate([visible_triangle_ids, idx_tri], axis=0))
            found_num_vis_tris = len(visible_triangle_ids) - cur_num_visible
            if found_num_vis_tris < 0.025*len(mesh.faces) or (len(visible_triangle_ids) >= mesh.faces.shape[0]):
                print("converged")
                break
            
            cur_num_visible = len(visible_triangle_ids) 
            print(f"#o: {num_origins}, #d: {num_directions}, #total:{mesh.faces.shape[0]}, #hit:{cur_num_visible}, #found:{found_num_vis_tris}")

    print(f"#o: {num_origins}, #d: {num_directions}, #total:{mesh.faces.shape[0]}, #hit:{cur_num_visible}, #found:{found_num_vis_tris}")
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[visible_triangle_ids,:], vertex_colors=mesh.visual.vertex_colors )
    
    # print("is watertight", mesh.is_watertight)
    trimesh.repair.fill_holes(mesh)
    output_mesh_watertight = mesh.is_watertight
    output_mesh_num_tris = len(mesh.faces)
    # print(len(mesh.faces))
    # mesh.faces = mesh.faces[visible_triangle_ids,:]
    mesh.export(outpath)
    
    visibility_ratio = output_mesh_num_tris/subdivided_mesh_num_tris if subdivide else output_mesh_num_tris/input_mesh_num_tris

    with open(logpath, "w") as log:
        log.write("{\n")
        log.write(f"   \"input_mesh_watertight\":  {str(input_mesh_watertight).lower()},\n")
        log.write(f"   \"output_mesh_watertight\": {str(output_mesh_watertight).lower()},\n")
        log.write(f"   \"input_mesh_num_tris\": {input_mesh_num_tris},\n")
        log.write(f"   \"subdivided_mesh_num_tris\": {subdivided_mesh_num_tris},\n")
        log.write(f"   \"output_mesh_num_tris\": {output_mesh_num_tris},\n")
        log.write(f"   \"visibility_ratio\": {visibility_ratio}\n")
        log.write("}\n")

    # ray_origin = [[0.1, 0.2, 1], [0.2, 0.1, 1]]
    # ray_direction = [[0, 0, -1], [0, 0, 1]]
    # ## or 
    # ray_origin = [[0.1, 0.2, 1], [0.2, 0.1, 1]]
    # ray_direction = [0, 0, -1]  # multiple rays with same direction
    # ## or 
    # ray_origin = [0.1, 0.2, 1]
    # ray_direction = [[0, 0, -1], [0, 0, 1]]  # multiple rays with same origin

    # result = mesh.intersect(ray_origin, ray_direction, tnear=0, tfar=1000)
    # print(result.num_hits)
    # print(result.coords)
    # print(result.tri_ids)
    # print(result.distances)
    
   
NUM_ORIGINS = 16000
NUM_DIRS_PER_IT = 1000

if __name__ == "__main__":
    outpath = f"visible_triangles.ply"
    inpath = '/path/to/datasets/trellis_objaverse/renders/7c39af73396b1ea66098dfc42f9d7efb94454c4f688d7d68c44bafa580d9cdae/mesh.ply'
    logpath = "log.txt"
    assert inpath != outpath
    if len(sys.argv) == 2:
        inpath = sys.argv[1]
    elif len(sys.argv) == 3:
        if sys.argv[1] == "all":
            print("process all")
            # find all ply files in passed directry
            cur_dir = sys.argv[2]
            ply_files = glob.glob(cur_dir + "/**/mesh.ply", recursive=True)
            np.random.shuffle(ply_files)
            
            for ply in ply_files:
                print(ply)
                logpath = ply.replace("mesh.ply", "mesh_only_visible.json")
                outpath = ply.replace("mesh.ply", "mesh_only_visible.ply")
                if os.path.exists(outpath):
                    print("already exists, skip", outpath)
                    continue
                try:
                    preprocess_mesh(ply, outpath, logpath)
                except Exception as e:
                    print(f"Error processing {ply}: {e}")
            exit()
        inpath = sys.argv[1]
        outpath = sys.argv[2]
    elif len(sys.argv) == 4:
        inpath = sys.argv[1]
        outpath = sys.argv[2]
        logpath = sys.argv[3]
    
 
    
    
#end