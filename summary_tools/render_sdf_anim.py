import argparse
import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
import math

if __package__ in (None, ""):
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from render_utils import deinit_renderer, init_renderer, make_camera, make_gl_pose, render_mesh, render_pcd
    from src.model.sdf_nvblox_wrapper import extract_mesh_from_tsdf_grid
else:
    from .render_utils import deinit_renderer, init_renderer, make_camera, make_gl_pose, render_mesh, render_pcd
    from ..src.model.sdf_nvblox_wrapper import extract_mesh_from_tsdf_grid


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdf-file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, required=True)
    parser.add_argument("--sdf-tensor-key", default=None)
    parser.add_argument("--num-frames", type=int, default=30*3)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--fx", type=float, default=1500.0)
    parser.add_argument("--fy", type=float, default=1500.0)
    parser.add_argument("--radius_x", type=float, default=-1.)
    parser.add_argument("--radius_y", type=float, default=-1.)
    parser.add_argument("--orbit-height", type=float, default=1.)
    parser.add_argument("--iso-center", type=float, default=0.0)
    parser.add_argument("--iso-amplitude", type=float, default=None)
    parser.add_argument("--color-min", type=float, default=-1.0)
    parser.add_argument("--color-max", type=float, default=1.0)
    return parser.parse_args()


def _pick_sdf_tensor(obj, tensor_key=None):
    if torch.is_tensor(obj):
        tensor = obj
    elif isinstance(obj, dict):
        if tensor_key is not None:
            if tensor_key not in obj:
                raise KeyError(f"SDF key '{tensor_key}' not found. Keys: {list(obj.keys())}")
            tensor = obj[tensor_key]
        else:
            tensor = next(
                (
                    value for value in obj.values()
                    if torch.is_tensor(value) and value.ndim == 5 and value.shape[0] == 1 and value.shape[-1] == 1
                ),
                None,
            )
            if tensor is None:
                raise ValueError("No tensor shaped like (1, D, H, W, 1) found in SDF file.")
    else:
        raise ValueError(f"Unsupported SDF file content: {type(obj)}")

    if not torch.is_tensor(tensor) or tensor.ndim != 5 or tensor.shape[0] != 1 or tensor.shape[-1] != 1:
        raise ValueError(f"Expected SDF tensor shape (1, D, H, W, 1), got {tuple(tensor.shape)}")
    return tensor


def normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return vec
    return vec / norm


def make_look_at_pose(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    world_up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    forward = normalize(target - eye)
    right = normalize(np.cross(forward, world_up))
    down = normalize(np.cross(forward, right))

    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = right
    pose[:3, 1] = down
    pose[:3, 2] = forward
    pose[:3, 3] = eye
    return make_gl_pose(pose)

import numpy as np

def sine_aligned_piecewise_linear(x, amplitude=1.0, offset=0.0):
    """
    Periodic piecewise linear function whose maxima and minima align with sin(x).

    Maxima: x = pi/2 + 2*pi*k
    Minima: x = 3*pi/2 + 2*pi*k

    Parameters
    ----------
    x : float or array-like
        Input values.
    amplitude : float
        Peak value above/below the offset.
    offset : float
        Vertical shift.

    Returns
    -------
    float or np.ndarray
        Triangle-wave values aligned with sin(x).
    """
    x = np.asarray(x, dtype=float)

    # Shift so the minimum is at phase 0, then normalize to [0, 1)
    phase = np.mod(x + np.pi/2, 2*np.pi) / (2*np.pi)

    # Triangle wave in [-1, 1]:
    # rises from -1 to 1 on first half-period,
    # falls from 1 to -1 on second half-period
    y = np.where(
        phase < 0.5,
        -1.0 + 4.0 * phase,
        3.0 - 4.0 * phase
    )

    y = offset + amplitude * y
    return y.item() if y.ndim == 0 else y

def make_isovalue_sequence(center: float, sdf_grid: torch.Tensor, num_frames: int, requested_amp: float | None) -> np.ndarray:

    sdf_vals = sdf_grid[..., 0]
    sdf_min = float(torch.amin(sdf_vals).item())
    sdf_max = float(torch.amax(sdf_vals).item())
    def infer_iso_amplitude(sdf_grid: torch.Tensor, requested: float | None) -> float:
        if requested is not None:
            return float(abs(requested))
        if sdf_min < 0.0 < sdf_max:
            amplitude = 1.2 * min(sdf_max, -sdf_min)
        else:
            amplitude = 0.25 * max(abs(sdf_min), abs(sdf_max))
        return amplitude
    
    amplitude = infer_iso_amplitude(sdf_grid, requested_amp)
    phase = np.linspace(0.0, 2.0 * np.pi, num_frames, endpoint=False, dtype=np.float32)
    return center + np.clip(amplitude * sine_aligned_piecewise_linear(phase),  sdf_min, sdf_max)


def make_colors(num_vertices: int, isovalue: float, cmap, color_min: float, color_max: float) -> np.ndarray:
    denom = max(color_max - color_min, 1e-8)
    color_pos = float(np.clip(((20*isovalue) - color_min) / denom, 0.0, 1.0))
    rgba = (255.0 * np.asarray(cmap(color_pos), dtype=np.float32)).astype(np.uint8)
    rgba[...,:3] = 0.8*rgba[...,:3]
    return np.repeat(rgba[None, :], num_vertices, axis=0)


def extract_mesh_silent(sdf_grid: torch.Tensor, isovalue: float):
    buffer = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(buffer):
        return extract_mesh_from_tsdf_grid(sdf_grid, out_path=None, bias=float(isovalue))


def render_animation(sdf_grid: torch.Tensor, args) -> None:
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    camera = make_camera(
        fx=args.fx,
        fy=args.fy,
        cx=args.width / 2.0,
        cy=args.height / 2.0,
    )
    target = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    eye = np.array([target[0] + args.radius_x, target[1] - args.orbit_height, target[2] + args.radius_y], dtype=np.float32)
    pose = make_look_at_pose(eye=eye, target=target)

    cmap = plt.get_cmap("bwr")
    isovalues = make_isovalue_sequence(
        center=args.iso_center,
        sdf_grid=sdf_grid,
        num_frames=args.num_frames,
        requested_amp=args.iso_amplitude
    )
    blank = np.full((args.height, args.width, 3), 255, dtype=np.uint8)

    init_renderer(width=args.width, height=args.height)
    try:
        with imageio.get_writer(
            args.output_file,
            fps=args.fps,
            codec="libx264",
            macro_block_size=None,
            ffmpeg_log_level="error",
        ) as writer:
            for isovalue in isovalues:
                mesh = extract_mesh_silent(sdf_grid, float(isovalue))
                if len(mesh.vertices) == 0:
                    writer.append_data(blank)
                    continue

                colors = make_colors(
                    num_vertices=len(mesh.vertices),
                    isovalue=float(isovalue),
                    cmap=cmap,
                    color_min=args.color_min,
                    color_max=args.color_max,
                )
                if len(mesh.triangles):
                    rgb, _ = render_mesh(mesh.vertices, mesh.triangles, camera, pose, colors=colors)
                else:
                    rgb, _ = render_pcd(mesh.vertices, colors, camera, pose)
                writer.append_data(np.ascontiguousarray(rgb[..., :3].astype(np.uint8)))
    finally:
        deinit_renderer()


def main() -> None:
    args = parse_args()
    sdf_obj = torch.load(args.sdf_file, map_location="cpu")
    sdf_grid = _pick_sdf_tensor(sdf_obj, tensor_key=args.sdf_tensor_key).contiguous()
    if sdf_grid.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        sdf_grid = sdf_grid.float()
    sdf_grid = sdf_grid.to(torch.float32)[0]
    render_animation(sdf_grid=sdf_grid, args=args)


if __name__ == "__main__":
    main()
