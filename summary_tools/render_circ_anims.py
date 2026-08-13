import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import pandas as pd
import trimesh

from render_utils import (
    deinit_renderer,
    init_renderer,
    make_camera,
    make_gl_pose,
    render_mesh,
    render_pcd,
)


def safe_slug(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^\w\-\.]+", "_", s)
    return s[:180] if len(s) > 180 else s


def shorten_scene(scene_id: str) -> str:
    match = re.match(r"^Objaverse_([0-9a-fA-F]+)", scene_id)
    if match:
        return match.group(1)[:9]
    return safe_slug(scene_id)[:12]


def shorten_run(run_dir_name: str) -> str:
    match = re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(.*)$", run_dir_name)
    return match.group(1) if match else run_dir_name


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def read_config_from_sdf_eval(xlsx_path: Path) -> Tuple[int, str]:
    # Mirror the config lookup used by the grid summary script so both tools
    # choose the same run for a given context-view / checkpoint combination.
    cfg = pd.read_excel(xlsx_path, sheet_name="00_CONFIG", header=None, engine="openpyxl")
    kv: Dict[str, str] = {}
    for _, row in cfg.iterrows():
        key = row.iloc[0] if len(row) > 0 else None
        val = row.iloc[1] if len(row) > 1 else None
        if key is None:
            continue
        key = _norm_key(str(key))
        if not key:
            continue
        if val is None or (isinstance(val, float) and pd.isna(val)):
            kv[key] = ""
        else:
            kv[key] = str(val).strip()

    ctx_key = ".dataset.objaverse.view_sampler.num_context_views"
    ckpt_key = ".checkpointing.from_pretrained"
    ctx_key = next((k for k in kv if k.strip() == ctx_key), None)
    ckpt_key = next((k for k in kv if k.strip() == ckpt_key), None)

    if ctx_key is None or not kv[ctx_key]:
        raise ValueError(f"Missing context view count in {xlsx_path}")

    ckpt_path = "VGGT"
    if ckpt_key is not None and kv.get(ckpt_key):
        ckpt_path = kv[ckpt_key]
    return int(float(kv[ctx_key])), ckpt_path


def ckpt_substring_match(ckpt_path: str, substrings: List[str]) -> Optional[str]:
    matches = [s for s in substrings if s in (ckpt_path or "")]
    if not matches:
        return None
    matches.sort(key=len, reverse=True)
    return matches[0]


@dataclass
class ColumnSpec:
    ckpt_sub: str
    pattern: str
    caption: str


def columns_from_captions(captions: Dict[str, str]) -> List[ColumnSpec]:
    # Reuse the caption key format from the existing summary spec:
    # "<ckpt substring>||<render pattern>" -> "<human readable label>".
    columns: List[ColumnSpec] = []
    for key, caption in captions.items():
        if "||" not in key:
            continue
        ckpt_sub, pattern = key.split("||", 1)
        ckpt_sub = ckpt_sub.strip()
        pattern = pattern.strip()
        if ckpt_sub and pattern:
            columns.append(ColumnSpec(ckpt_sub=ckpt_sub, pattern=pattern, caption=str(caption)))
    if not columns:
        raise ValueError("No valid caption entries found in spec.")
    return columns


def make_run_index(input_dir: Path, run_glob: str, ckpt_substrings: List[str]) -> Dict[Tuple[int, str], List[Tuple[Path, str]]]:
    run_dirs = [
        d for d in sorted(input_dir.glob(run_glob))
        if d.is_dir() and (d / "sdf_eval.xlsx").exists() and (d / "test_meshes").exists()
    ]
    if not run_dirs:
        raise SystemExit(f"No run directories found under {input_dir} matching '{run_glob}'.")

    print(f"[index] scanning {len(run_dirs)} run directories in {input_dir}")
    runs_index: Dict[Tuple[int, str], List[Tuple[Path, str]]] = {}
    for run in run_dirs:
        try:
            num_ctx, ckpt_path = read_config_from_sdf_eval(run / "sdf_eval.xlsx")
        except Exception:
            continue
        matched = ckpt_substring_match(ckpt_path, ckpt_substrings)
        if matched is None:
            continue
        runs_index.setdefault((num_ctx, matched), []).append((run, shorten_run(run.name)))

    for key in list(runs_index.keys()):
        runs_index[key].sort(key=lambda item: item[1])
    print(f"[index] indexed {sum(len(v) for v in runs_index.values())} matching runs across {len(runs_index)} keys")
    return runs_index


def mesh_pattern_variants(pattern: str) -> List[str]:
    # Map the image-style spec keys onto the actual mesh families found in
    # test_meshes/*.ply. The trailing "_<n>" in those filenames is the isovalue.
    base = pattern.strip().lstrip("_")
    while base.startswith("camvis_"):
        base = base[len("camvis_"):]

    explicit = {
        "pred": ["sdf_vals_pred"],
        "poisson_vggtbb": ["poisson_vggtbb"],
        "mc_from_mesh_gt": ["sdf_vals_from_mesh_gt", "sampled_from_mesh_gt"],
        "from_mesh_gt": ["sdf_vals_from_mesh_gt", "sampled_from_mesh_gt"],
        "sampled_from_mesh_gt": ["sampled_from_mesh_gt"],
    }
    if base in explicit:
        return explicit[base]
    if base.startswith("sdf_vals_"):
        return [base]
    return [f"sdf_vals_{base}", base]


def _extract_isoval(stem: str) -> Optional[int]:
    match = re.search(r"_(\d+)$", stem)
    if match is None:
        return None
    return int(match.group(1))


def find_mesh_path(mesh_dir: Path, pattern: str, isoval: int) -> Optional[Path]:
    # Match the requested geometry family and require the exact trailing isovalue.
    variants = mesh_pattern_variants(pattern)
    best: Optional[Tuple[int, int, str, Path]] = None
    for path in mesh_dir.glob("*.ply"):
        stem = path.stem
        if _extract_isoval(stem) != isoval:
            continue
        stem_wo_isoval = re.sub(r"_\d+$", "", stem)
        for variant_rank, variant in enumerate(variants):
            if stem_wo_isoval == variant or stem_wo_isoval.startswith(f"{variant}-"):
                score = (len(variant), -variant_rank, stem_wo_isoval, path)
                if best is None or score > best:
                    best = score
    return None if best is None else best[3]


def ensure_trimesh(geom) -> trimesh.Trimesh:
    # trimesh.load can return either a mesh, a scene, or occasionally a points-like
    # object. Normalize to one mesh-like structure for the renderer entrypoints.
    if isinstance(geom, trimesh.Scene):
        meshes = [g for g in geom.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not meshes:
            raise ValueError("Scene does not contain any meshes.")
        return trimesh.util.concatenate(meshes)
    if isinstance(geom, trimesh.Trimesh):
        return geom
    if hasattr(geom, "vertices"):
        return trimesh.Trimesh(vertices=np.asarray(geom.vertices), process=False)
    raise ValueError(f"Unsupported geometry type: {type(geom)!r}")


def get_vertex_colors(mesh: trimesh.Trimesh) -> Optional[np.ndarray]:
    if not hasattr(mesh, "visual"):
        return None
    colors = getattr(mesh.visual, "vertex_colors", None)
    if colors is None or len(colors) != len(mesh.vertices):
        return None
    return np.asarray(colors)


def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        return v
    return v / norm


def make_orbit_pose(theta: float, target: np.ndarray, radius: float, height: float) -> np.ndarray:
    # Build a camera-to-world pose on a horizontal orbit, looking slightly down
    # at the requested target point.
    eye = np.array(
        [
            target[0] + radius * np.cos(theta),
            target[1] - height,
            target[2] + radius * np.sin(theta),
        ],
        dtype=np.float32,
    )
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


def render_animation(
    mesh_path: Path,
    out_path: Path,
    camera,
    num_frames: int,
    fps: int,
    radius: float,
    height: float,
    target: np.ndarray,
) -> None:
    print(f"[render] loading mesh: {mesh_path}")
    geom = trimesh.load(mesh_path, process=False)
    mesh = ensure_trimesh(geom)
    colors = get_vertex_colors(mesh)
    print(
        f"[render] geometry ready: vertices={len(mesh.vertices)} "
        f"faces={0 if mesh.faces is None else len(mesh.faces)}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        out_path,
        fps=fps,
        codec="libx264",
        macro_block_size=None,
        ffmpeg_log_level="error",
    ) as writer:
        for frame_idx, theta in enumerate(
            np.linspace(0.0, 2.0 * np.pi, num_frames, endpoint=False, dtype=np.float32),
            start=1,
        ):
            if frame_idx == 1 or frame_idx == num_frames or frame_idx % max(1, num_frames // 4) == 0:
                print(f"[render] frame {frame_idx}/{num_frames}")
            pose = make_orbit_pose(float(theta), target=target, radius=radius, height=height)
            if mesh.faces is not None and len(mesh.faces):
                rgb, _ = render_mesh(mesh.vertices, mesh.faces, camera, pose, colors=colors)
            else:
                pcd_colors = colors if colors is not None else np.ones((len(mesh.vertices), 4), dtype=np.uint8) * 255
                rgb, _ = render_pcd(mesh.vertices, pcd_colors, camera, pose)
            # rgb = np.ascontiguousarray(rgb)
            # rgb = np.where(rgb[..., 3:4] < 10, 255, rgb[..., :3])
            writer.append_data(np.ascontiguousarray(rgb[..., :3].astype(np.uint8)))
    print(f"[render] wrote animation: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text())
    scenes: Dict[str, List[int]] = spec.get("scenes", {})
    captions: Dict[str, str] = spec.get("captions", {})
    ctxt_views: List[int] = [int(x) for x in spec.get("ctxt_views", [])]
    run_glob = spec.get("run_glob", "*")
    render_cfg = spec.get("render", {})

    if not scenes or not captions or not ctxt_views:
        raise SystemExit("Spec must define 'scenes', 'captions', and 'ctxt_views'.")

    print(f"[main] loaded spec from {args.spec}")
    columns = columns_from_captions(captions)
    runs_index = make_run_index(args.input_dir, run_glob, [col.ckpt_sub for col in columns])

    resolution = render_cfg.get("resolution", [512, 512])
    width = int(resolution[0])
    height_px = int(resolution[1])
    fx = float(render_cfg.get("fx", 420.0))
    fy = float(render_cfg.get("fy", 420.0))
    num_frames = int(render_cfg.get("num_frames", 48))
    fps = int(render_cfg.get("framerate", render_cfg.get("fps", 12)))
    radius = float(render_cfg.get("radius", 2.6))
    orbit_height = float(render_cfg.get("orbit_height", 0.4))
    target = np.asarray(render_cfg.get("target", [0.0, 0.0, 2.0]), dtype=np.float32)

    print(
        f"[main] scenes={len(scenes)} columns={len(columns)} ctxt_views={ctxt_views} "
        f"frames={num_frames} size={width}x{height_px} fps={fps}"
    )
    init_renderer(width, height_px)
    camera = make_camera(fx=fx, fy=fy, cx=width / 2.0, cy=height_px / 2.0)
    try:
        for scene_id, view_list in scenes.items():
            scene_short = shorten_scene(scene_id)
            print(f"[scene] {scene_id} ({len(view_list)} requested views)")
            for ctx in ctxt_views:
                print(f"[scene] context views={ctx}")
                for column in columns:
                    run_candidates = runs_index.get((ctx, column.ckpt_sub), [])
                    if not run_candidates:
                        print(f"[skip] no run for ctx={ctx} ckpt={column.ckpt_sub}")
                        continue
                    mesh_dir = run_candidates[0][0] / "test_meshes" / scene_id
                    if not mesh_dir.exists():
                        print(f"[skip] mesh dir missing: {mesh_dir}")
                        continue
                    print(f"[scene] using run={run_candidates[0][1]} column={column.caption}")
                    for isoval in view_list:
                        mesh_path = find_mesh_path(mesh_dir, column.pattern, int(isoval))
                        if mesh_path is None:
                            print(f"[skip] no mesh for isoval={isoval} pattern={column.pattern}")
                            continue
                        out_name = (
                            f"{scene_short}_ctx{ctx:02d}_isoval{int(isoval):02d}_"
                            f"{safe_slug(column.caption)}.mp4"
                        )
                        print(f"[job] rendering isoval={isoval} -> {out_name}")
                        render_animation(
                            mesh_path=mesh_path,
                            out_path=args.output_dir / out_name,
                            camera=camera,
                            num_frames=num_frames,
                            fps=fps,
                            radius=radius,
                            height=orbit_height,
                            target=target,
                        )
    finally:
        print("[main] shutting down renderer")
        deinit_renderer()


if __name__ == "__main__":
    main()
