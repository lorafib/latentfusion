import trimesh
import numpy as np
from PIL import Image
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'  # Options include 'egl', 'osmesa'
# os.environ['EGL_DEVICE_ID'] = 0 
import pyrender
import sys



def key_handler(viewer, key, scancode, action, mods):
    global saved_camera_pose, saved_camera
    if key == ord('\r') and action == 1:  # Enter key pressed
        # Capture the camera pose and camera object
        cam_node = viewer._camera_nodes[0]
        saved_camera_pose = cam_node.matrix.copy()
        saved_camera = cam_node.camera
        print("Camera parameters captured.")
        viewer.close()

# try:
#     # Load the first point cloud
#     first_frame = filenames[0]
#     pcd = trimesh.load(first_frame)

#     # Create a scene and add the point cloud
#     scene = pyrender.Scene()
#     pcd_mesh = pyrender.Mesh.from_points(pcd.vertices, colors=pcd.colors)
#     scene.add(pcd_mesh)

#     # Create the Viewer
#     print("Adjust the view, then press Enter to capture the camera parameters.")
#     v = pyrender.Viewer(scene, use_raymond_lighting=True, run_in_thread=False, 
#                         key_func=key_handler)

#     # After the viewer is closed, saved_camera and saved_camera_pose should contain the camera parameters
#     if saved_camera is None or saved_camera_pose is None:
#         print("Camera parameters not captured. Exiting.")
#         exit()
# except:

# Create an OffscreenRenderer
r = None
def init_renderer(width=640, height=480):
    global r
    r = pyrender.OffscreenRenderer(viewport_width=width, viewport_height=height)
    
def deinit_renderer():
    global r
    r.delete()
    
def make_camera(fx=700, fy=700, cx=320, cy=240, znear=0.01, zfar=1000.0):
    return pyrender.IntrinsicsCamera(
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        znear=znear,
        zfar=zfar,
    )
    
def make_gl_pose(T: np.ndarray):
    # T = np.linalg.inv(T)
    cv2gl = np.array(
        [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
    )
    T = T @ cv2gl
    return T

def render_pcd(vertices, colors, cam, pose):
    global r
    
    # init scene
    scene = pyrender.Scene(ambient_light=[1., 1., 1.], bg_color=[0.,0.,0.,0.])

    # create pcd
    pcd_mesh = pyrender.Mesh.from_points(vertices, colors=colors)
    
    # Add point cloud to scene
    scene.add(pcd_mesh)

    # Add camera to scene
    cam_node = pyrender.Node(camera=cam, matrix=pose)
    scene.add_node(cam_node)

    # Add lighting
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.0)
    scene.add(light, pose=np.eye(4))

    # Render the scene
    render_flags = pyrender.RenderFlags.RGBA
    color, depth = r.render(scene, flags=render_flags)
    
    return color, depth


def _frusta_as_line_meshes(
    vis_camposes: np.ndarray,
    vis_cam_intri: np.ndarray,
    *,
    depth: float = 0.2,
    colors=[(255, 0, 0, 255)],
    thickness: float = 0.003,
):
    """
    Build wireframe camera frusta (as thin cylinders along edges) in WORLD space.

    Assumptions
    - vis_camposes: (V,4,4) camera-to-world (c2w) transforms.
    - vis_cam_intri: (V,3,3) normalized intrinsics, with principal point in [0,1] coords.
      Typically:
        K = [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
      where cx,cy in [0,1] (normalized image coords), fx,fy in "normalized focal" units.
    - We construct the frustum by unprojecting the 4 image corners at a fixed depth in camera space:
        x = (u - cx) / fx * depth
        y = (v - cy) / fy * depth
        z = depth
      using corners (u,v) in {0,1}x{0,1}.

    Returns
    - list[pyrender.Mesh] of frusta meshes (each one a set of thin cylinders).
    """
    vis_camposes = np.asarray(vis_camposes)
    vis_cam_intri = np.asarray(vis_cam_intri)

    if vis_camposes.ndim != 3 or vis_camposes.shape[1:] != (4, 4):
        raise ValueError(f"vis_camposes must be (V,4,4), got {vis_camposes.shape}")
    if vis_cam_intri.ndim != 3 or vis_cam_intri.shape[1:] != (3, 3):
        raise ValueError(f"vis_cam_intri must be (V,3,3), got {vis_cam_intri.shape}")
    if vis_camposes.shape[0] != vis_cam_intri.shape[0]:
        raise ValueError(
            f"views mismatch: poses {vis_camposes.shape[0]} vs intri {vis_cam_intri.shape[0]}"
        )

    # Corners in normalized image coordinates.
    corners_uv = np.array(
        [
            [0.0, 0.0],  # top-left
            [1.0, 0.0],  # top-right
            [1.0, 1.0],  # bottom-right
            [0.0, 1.0],  # bottom-left
        ],
        dtype=np.float32,
    )

    frusta_meshes = []
    if len(colors) == 1:
        colors = len(vis_camposes)*[colors]

    for c2w, K, color in zip(vis_camposes, vis_cam_intri, colors):
        rgba = np.array(color, dtype=np.uint8)
        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        if abs(fx) < 1e-9 or abs(fy) < 1e-9:
            raise ValueError(f"Invalid intrinsics (fx,fy) ~ 0: fx={fx}, fy={fy}")

        # Camera origin in camera space
        o_cam = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Unproject corners into camera space at z=depth
        pts_cam = []
        for (u, v) in corners_uv:
            x = (u - cx) / fx * depth
            y = (v - cy) / fy * depth
            z = depth
            pts_cam.append([x, y, z])
        pts_cam = np.array(pts_cam, dtype=np.float32)  # (4,3)

        # Transform to world
        def to_world(p3):
            p4 = np.array([p3[0], p3[1], p3[2], 1.0], dtype=np.float32)
            pw = (c2w @ p4)[:3]
            return pw

        o_w = to_world(o_cam)
        pts_w = np.stack([to_world(p) for p in pts_cam], axis=0)  # (4,3)

        # Edges: origin -> corners, and corners loop
        edges = []
        for i in range(4):
            edges.append((o_w, pts_w[i]))
        for i in range(4):
            edges.append((pts_w[i], pts_w[(i + 1) % 4]))

        # Build thin cylinders along edges and concatenate
        cyls = []
        for a, b in edges:
            seg_len = np.linalg.norm(b - a)
            if seg_len < 1e-9:
                continue
            cyl = trimesh.creation.cylinder(
                radius=thickness,
                height=seg_len,
                sections=24,
            )
            # Align cylinder's local +Z axis to the segment direction, and place midpoint.
            direction = (b - a) / seg_len
            T = np.eye(4)
            try:
                T = trimesh.geometry.align_vectors([0, 0, 1], direction, False)
            except Exception as e:
                print("render anim:", e)
                print(np.any(np.isnan(vis_camposes)))
            cyl.apply_transform(T)
            mid = 0.5 * (a + b)
            cyl.apply_translation(mid)
            cyl.visual.vertex_colors = np.tile(rgba[None, :], (len(cyl.vertices), 1))
            cyls.append(cyl)

        if len(cyls) == 0:
            continue

        frustum_trimesh = trimesh.util.concatenate(cyls)
        frusta_meshes.append(pyrender.Mesh.from_trimesh(frustum_trimesh, smooth=False))

    return frusta_meshes


def _camera_cubes_as_meshes(
    vis_camposes: np.ndarray,
    *,
    size: float = 0.03,
    color=(0, 255, 0, 255),
):
    """
    Build simple camera markers as cubes, one per camera pose.

    Assumptions
    - vis_camposes: (V,4,4) camera-to-world (c2w) transforms.
      (If you have w2c, invert before passing in.)

    Returns
    - list[pyrender.Mesh]
    """
    vis_camposes = np.asarray(vis_camposes)
    if vis_camposes.ndim != 3 or vis_camposes.shape[1:] != (4, 4):
        raise ValueError(f"vis_camposes must be (V,4,4), got {vis_camposes.shape}")

    rgba = np.array(color, dtype=np.uint8)
    meshes = []

    # Base cube centered at origin in local (camera) space
    base = trimesh.creation.box(extents=(size, size, size))
    base.visual.vertex_colors = np.tile(rgba[None, :], (len(base.vertices), 1))

    for c2w in vis_camposes:
        cube = base.copy()
        # c2w = np.linalg.inv(c2w)
        # c2w = make_gl_pose(c2w)
        # t = np.eye(4,4)
        # t[2, 3] = 2
        cube.apply_transform(c2w)  # place+orient cube in world
        print(c2w)
        m = pyrender.Mesh.from_trimesh(cube) #, smooth=False)
        print("cam cube")
        print(m.is_visible)
        print(m.bounds)
        meshes.append(m)

    return meshes


def render_mesh_and_cams(
    vertices,
    faces,
    cam,
    pose,
    vis_camposes,
    vis_cam_intri,
    colors=None,
    *,
    frustum_depth=0.25,
    frustum_colors=[(20, 80, 6, 255)],
    frustum_thickness=0.005,
):
    """
    Like render_mesh(), but additionally renders camera frusta (wireframe) given by
    vis_camposes (V,4,4) and vis_cam_intri (V,3,3 normalized intrinsics).
    """
    global r

    # init scene
    scene = pyrender.Scene(ambient_light=[0.25, 0.25, 0.25], bg_color=[0.0, 0.0, 0.0, 0.0])

    if colors is None:
        colors = np.ones_like(vertices)

    # mesh
    pcd_mesh = pyrender.Mesh.from_trimesh(
        trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors),
        smooth=False,
    )
    print("main msh")
    # print(pcd_mesh.bounds)
    scene.add(pcd_mesh)

    # add frusta
    frusta = _frusta_as_line_meshes(
        vis_camposes,
        vis_cam_intri,
        depth=frustum_depth,
        colors=frustum_colors,
        thickness=frustum_thickness,
    )
    
    # Add cubes
    # frusta =  _camera_cubes_as_meshes(vis_camposes, size=frustum_thickness, color=frustum_color)
    for f in frusta:
        scene.add(f)

    # Add render camera to scene
    cam_node = pyrender.Node(camera=cam, matrix=pose)
    scene.add_node(cam_node)

    # lighting (same as render_mesh)
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
    scene.add(light, pose=_light_pose_from_camera(pose))

    # Render
    render_flags = pyrender.RenderFlags.RGBA
    color, depth = r.render(scene, flags=render_flags)
    return color, depth



def _light_pose_from_camera(pose):
    """Directional-light pose halfway between a fixed frontal frame and `pose`.

    Averaging the two matrices outright (the original hack) is not closed over
    rigid transforms: for axis-aligned camera poses the rotation block collapses
    to rank 1 and pyrender dies in quaternion_from_matrix, and adding a scalar
    offset to dodge that breaks the [0,0,0,1] bottom row instead. Average, then
    re-orthonormalize the rotation, so the result is always a valid pose.
    """
    flip = np.array(
        [[1., 0., 0., 0.], [0., -1., 0., 0.], [0., 0., -1., 0.], [0., 0., 0., 1.]]
    )
    avg = 0.5 * (flip + np.asarray(pose, dtype=np.float64))

    u, _, vt = np.linalg.svd(avg[:3, :3])
    if np.linalg.det(u @ vt) < 0:  # keep a right-handed frame
        u[:, -1] *= -1

    light_pose = np.eye(4)
    light_pose[:3, :3] = u @ vt
    light_pose[:3, 3] = avg[:3, 3]
    return light_pose


def render_mesh(vertices, faces, cam, pose, colors=None):
    global r

    # init scene
    scene = pyrender.Scene(ambient_light=[.25, .25, .25], bg_color=[0.,0.,0.,0.])

    if colors is None: colors = np.ones_like(vertices)

    # create pyrender mesh
    pcd_mesh = pyrender.Mesh.from_trimesh(trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors))
    
    # Add point cloud to scene
    scene.add(pcd_mesh)

    # Add camera to scene
    cam_node = pyrender.Node(camera=cam, matrix=pose)
    scene.add_node(cam_node)

    # Add lighting
    light = pyrender.DirectionalLight(color=np.ones(3), intensity=2.5)
    scene.add(light, pose=_light_pose_from_camera(pose))

    # Render the scene
    render_flags = pyrender.RenderFlags.RGBA
    color, depth = r.render(scene, flags=render_flags)
    
    return color, depth

def _look_at_pose(eye, target=(0., 0., 0.), up=(0., 1., 0.)):
    """OpenCV-convention camera-to-world pose looking from `eye` at `target`."""
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    T = np.eye(4)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = forward
    T[:3, 3] = eye
    return T


def _smoke_test(out_dir="output-unittest/pyrender_smoke", width=640, height=480):
    """Exercise the offscreen EGL renderer end to end and write the results as PNGs.

    Renders (1) a point cloud, (2) a mesh, and (3) a mesh with camera frusta, and
    checks that each render actually produced foreground pixels and finite depth.

    Fails if EGL landed on a software rasterizer instead of the GPU. Without that
    check the test also passes on a login node, where there is no NVIDIA EGL
    vendor library and Mesa silently falls back to llvmpipe. Set
    ALLOW_SOFTWARE_GL=1 to allow the CPU fallback.
    """
    width, height = int(width), int(height)  # may arrive from argv as strings
    os.makedirs(out_dir, exist_ok=True)

    print("PYOPENGL_PLATFORM:", os.environ.get("PYOPENGL_PLATFORM"))
    from pyrender.platforms import egl as _egl
    print("EGL device:", _egl.get_device_by_index(int(os.environ.get("EGL_DEVICE_ID", "0"))))

    init_renderer(width=width, height=height)
    try:
        from OpenGL.GL import glGetString, GL_RENDERER, GL_VERSION
        raw_renderer = glGetString(GL_RENDERER)
        if raw_renderer is None:
            raise RuntimeError(
                "EGL created a context but no GL context is current "
                "(glGetString returned NULL). This is the libglvnd split: the "
                "conda env ships its own lib/libGLdispatch.so.0 while libEGL "
                "comes from /usr/lib64, so the current context is invisible to "
                "the GL entry points. Start the process with "
                "LD_PRELOAD=/usr/lib64/libGLdispatch.so.0 (see "
                "requirements_pyrender.txt)."
            )
        renderer = raw_renderer.decode()
        print("GL_RENDERER:", renderer)
        print("GL_VERSION: ", glGetString(GL_VERSION).decode())

        software = any(s in renderer.lower() for s in ("llvmpipe", "softpipe", "swrast"))
        if software and os.environ.get("ALLOW_SOFTWARE_GL") != "1":
            raise RuntimeError(
                f"Software rendering not allowed, no hardware renderer found. GL_RENDERER={renderer}. "
            )

        cam = make_camera(fx=700, fy=700, cx=width / 2, cy=height / 2)
        pose = make_gl_pose(_look_at_pose(eye=(1.8, 1.4, -2.2)))
        # Axis-aligned poses are what made the old light-pose hack collapse to a
        # rank-1 matrix, so keep one in the smoke test as a regression guard.
        axis_aligned_pose = make_gl_pose(_look_at_pose(eye=(0., 0., -2.5)))

        sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.7)
        vertex_colors = ((sphere.vertices - sphere.vertices.min(0))
                         / np.ptp(sphere.vertices, axis=0))

        results = {}

        # 1) point cloud. Points rasterize to ~1px, so scale the count with the
        # viewport to keep coverage resolution-independent.
        rng = np.random.default_rng(0)
        n_points = max(4096, int(0.05 * width * height))
        pts = sphere.sample(n_points) + 0.01 * rng.standard_normal((n_points, 3))
        pcd_colors = np.clip((pts - pts.min(0)) / np.ptp(pts, axis=0), 0., 1.)
        results["pcd"] = render_pcd(pts, pcd_colors, cam, pose)

        # 2) mesh, from a generic and from an axis-aligned viewpoint
        results["mesh"] = render_mesh(
            sphere.vertices, sphere.faces, cam, pose, colors=vertex_colors
        )
        results["mesh_axis_aligned"] = render_mesh(
            sphere.vertices, sphere.faces, cam, axis_aligned_pose, colors=vertex_colors
        )

        # 3) mesh + camera frusta
        n_vis = 4
        vis_camposes = np.stack([
            _look_at_pose(eye=(1.2 * np.cos(a), 0.3, 1.2 * np.sin(a)))
            for a in np.linspace(0., 2. * np.pi, n_vis, endpoint=False)
        ])
        vis_cam_intri = np.tile(
            np.array([[1.2, 0., 0.5], [0., 1.2, 0.5], [0., 0., 1.]]), (n_vis, 1, 1)
        )
        results["mesh_and_cams"] = render_mesh_and_cams(
            sphere.vertices, sphere.faces, cam, pose,
            vis_camposes, vis_cam_intri, colors=vertex_colors,
            frustum_colors=n_vis * [(220, 40, 40, 255)],
        )

        for name, (color, depth) in results.items():
            assert color.shape == (height, width, 4), f"{name}: bad color shape {color.shape}"
            assert depth.shape == (height, width), f"{name}: bad depth shape {depth.shape}"

            covered = float((color[..., 3] > 0).mean())
            hit = float((depth > 0).mean())
            assert covered > 0.01, f"{name}: only {covered:.4%} of pixels are opaque"
            assert hit > 0.01, f"{name}: only {hit:.4%} of pixels have depth"
            assert np.isfinite(depth).all(), f"{name}: non-finite depth"

            path = os.path.join(out_dir, f"smoke_{name}.png")
            Image.fromarray(color).save(path)
            print(f"{name}: coverage={covered:.2%} depth_hit={hit:.2%} -> {path}")
    finally:
        deinit_renderer()

    print("pyrender offscreen EGL smoke test passed")


if __name__ == "__main__":
    _smoke_test(*sys.argv[1:])

