#!/usr/bin/env python3
"""
make_svg_grids_v5.py

FIXES:
- Columns are defined by the *captions* mapping (so #columns = #captions).
  Each column = (ckpt_substring, pattern, caption).
- Each cell selects images from a run chosen by (ctx_views, ckpt_substring) using sdf_eval.xlsx:
    - ctx_views: 00_CONFIG .dataset.objaverse.view_sampler.num_context_views
    - ckpt_substring: matched against 00_CONFIG .checkpointing.from_pretrained (longest match)
- No selection by run directory name for ckpt logic.

Output:
- Copies selected images into output_dir/copied_images (kept).
- Writes SVG grids into output_dir/svg.

Dependencies:
  pip install pandas openpyxl pillow
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
import cairosvg


# ---------------------------
# Shortening rules
# ---------------------------

def safe_slug(s: str) -> str:
    s = s.strip()
    s = re.sub(r"[^\w\-\.]+", "_", s)
    return s[:180] if len(s) > 180 else s


def shorten_scene(scene_id: str) -> str:
    # Objaverse_<hex...> -> first 9 hex chars after prefix
    m = re.match(r"^Objaverse_([0-9a-fA-F]+)", scene_id)
    if m:
        return m.group(1)[:9]
    return safe_slug(scene_id)[:12]


def shorten_run(run_dir_name: str) -> str:
    # strip leading timestamp "YYYY-MM-DD_HH-MM-SS_"
    m = re.match(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_(.*)$", run_dir_name)
    return m.group(1) if m else run_dir_name


# ---------------------------
# Filename parsing
# ---------------------------

def parse_view_index(fname: str) -> Optional[int]:
    m = re.match(r"^(\d{4})_", fname)
    return int(m.group(1)) if m else None


def parse_isoval(fname: str) -> Optional[int]:
    m = re.search(r"_pts_(\d+)_", fname)
    return int(m.group(1)) if m else None


# ---------------------------
# Read sdf_eval.xlsx config
# ---------------------------

def _norm_key(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def read_config_from_sdf_eval(xlsx_path: Path) -> Tuple[int, str]:
    """
    Returns (num_context_views, ckpt_path) from 00_CONFIG.
    Robust to minor formatting differences.
    """
    cfg = pd.read_excel(xlsx_path, sheet_name="00_CONFIG", header=None, engine="openpyxl")
    kv: Dict[str, str] = {}
    for _, row in cfg.iterrows():
        k = row.iloc[0] if len(row) > 0 else None
        v = row.iloc[1] if len(row) > 1 else None
        if k is None:
            continue
        ks = _norm_key(str(k))
        if ks == "":
            continue
        vs = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()
        kv[ks] = vs

    k_ctx = ".dataset.objaverse.view_sampler.num_context_views"
    k_ckpt = ".checkpointing.from_pretrained"

    # allow tabs / leading dots etc (best-effort)
    ctx_key = next((kk for kk in kv.keys() if kk.strip() == k_ctx), None)
    ckpt_key = next((kk for kk in kv.keys() if kk.strip() == k_ckpt), None)

    if ctx_key is None or kv[ctx_key] == "":
        raise ValueError(f"Missing '{k_ctx}' in 00_CONFIG: {xlsx_path}")
    # if ckpt_key is None or kv[ckpt_key] == "":
    #     raise ValueError(f"Missing '{k_ckpt}' in 00_CONFIG: {xlsx_path}")
    if not ckpt_key in kv:
        kv[ckpt_key] = "VGGT"

    
    print(kv[ckpt_key])

    num_ctx = int(float(kv[ctx_key]))
    ckpt_path = kv[ckpt_key]
    return num_ctx, ckpt_path


def ckpt_substring_match(ckpt_path: str, substrings: List[str]) -> Optional[str]:
    """
    Match against ckpt_path, preferring longest match.
    """
    ckpt_path = ckpt_path or ""
    hits = [s for s in substrings if s in ckpt_path]
    if not hits:
        return None
    hits.sort(key=len, reverse=True)
    return hits[0]


# ---------------------------
# SVG embedding
# ---------------------------

def escape_xml(s: str) -> str:
    return (
        s.replace("&", "&amp;")
         .replace("<", "&lt;")
         .replace(">", "&gt;")
         .replace('"', "&quot;")
         .replace("'", "&apos;")
    )


def read_png_as_data_uri(png_path: Path) -> Tuple[str, int, int]:
    with Image.open(png_path) as im:
        w, h = im.size
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}", w, h


def fit_into_cell(img_w: int, img_h: int, cell_w: int, cell_h: int) -> Tuple[int, int]:
    if img_w <= 0 or img_h <= 0:
        return cell_w, cell_h
    scale = min(cell_w / img_w, cell_h / img_h)
    return int(img_w * scale), int(img_h * scale)


@dataclass
class ColumnSpec:
    ckpt_sub: str
    pattern: str
    caption: str


@dataclass
class Cell:
    caption: str
    image_path: Optional[Path]


def render_svg_grid_multirow(
    out_svg: Path,
    title: str,
    row_labels: List[str],
    col_labels: List[str],
    grid: List[List[Cell]],
    layout: Dict[str, object],
    per_cell_catption: bool = False
) -> None:
    cell_w = int(layout.get("cell_w", 320))
    cell_h = int(layout.get("cell_h", 240))
    pad_x = int(layout.get("pad_x", 24))
    pad_y = int(layout.get("pad_y", 36))
    title_h = int(layout.get("title_h", 40))
    cap_font = int(layout.get("caption_font_px", 18))
    title_font = int(layout.get("title_font_px", 12))
    row_font = int(layout.get("row_label_font_px", 18))
    bg = str(layout.get("bg", "white"))
    stroke = str(layout.get("placeholder_stroke", "#999"))
    text_color = str(layout.get("text_color", "#111"))

    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    row_label_w = 110

    width = pad_x * 2 + row_label_w + cols * cell_w + (cols - 1) * pad_x
    per_row_h = cell_h + cap_font + 14
    height = pad_y * 2 + title_h + rows * per_row_h

    parts: List[str] = []
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">')
    parts.append(f'<rect width="100%" height="100%" fill="{bg}"/>')

    # Title
    parts.append(
        f'<text x="{pad_x}" y="{pad_y + title_font}" font-size="{title_font}" '
        f'font-family="serif" fill="{text_color}">{escape_xml(title)}</text>'
    )

    # Column headers
    top_y = pad_y + title_h
    col_y = top_y - 12
    for c, col_label in enumerate(col_labels):
        x = pad_x + row_label_w + c * (cell_w + pad_x) + cell_w / 2
        parts.append(
            f'<text x="{x}" y="{col_y}" text-anchor="middle" font-size="{cap_font}" '
            f'font-family="serif" fill="{text_color}">{escape_xml(col_label)}</text>'
        )

    for r in range(rows):
        y = top_y + r * per_row_h

        # Row label
        parts.append(
            f'<text x="{pad_x + row_label_w - 8}" y="{y + row_font + 6}" text-anchor="end" '
            f'font-size="{row_font}" font-family="serif" fill="{text_color}">{escape_xml(row_labels[r])}</text>'
        )

        for c in range(cols):
            x = pad_x + row_label_w + c * (cell_w + pad_x)


            cell = grid[r][c]
            if cell.image_path and cell.image_path.exists():
                data_uri, iw, ih = read_png_as_data_uri(cell.image_path)
                fw, fh = fit_into_cell(iw, ih, cell_w, cell_h)
                ix = x + (cell_w - fw) // 2
                iy = y + (cell_h - fh) // 2
                parts.append(f'<image x="{ix}" y="{iy}" width="{fw}" height="{fh}" href="{data_uri}" />')
            else:
                parts.append(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="none" stroke="{stroke}" />')
                parts.append(
                    f'<text x="{x + cell_w/2}" y="{y + cell_h/2}" text-anchor="middle" '
                    f'font-size="{cap_font}" font-family="serif" fill="{stroke}">MISSING</text>'
                )

            # Per-cell caption
            cy = y + cell_h + cap_font + 6
            if per_cell_catption and cell.caption:
                parts.append(
                    f'<text x="{x + cell_w/2}" y="{cy}" text-anchor="middle" '
                    f'font-size="{cap_font}" font-family="serif" fill="{text_color}">{escape_xml(cell.caption)}</text>'
                )

    parts.append("</svg>")
    out_svg.write_text("\n".join(parts), encoding="utf-8")

    # Render SVG as PNG
    try:
        pass
        # png_path = out_svg.with_suffix(".png")
        # cairosvg.svg2png(url=str(out_svg), write_to=str(png_path))
        # print(f"[OK] Rendered PNG: {png_path}")
        pdf_path = out_svg.with_suffix(".pdf")
        cairosvg.svg2pdf(url=str(out_svg), write_to=str(pdf_path))
        print(f"[OK] Rendered pdf: {pdf_path}")
    except ImportError:
        print("[WARN] cairosvg not installed. PNG rendering skipped.")

# ---------------------------
# Main
# ---------------------------

def columns_from_captions(captions: Dict[str, str]) -> List[ColumnSpec]:
    """
    captions keys are like: "<ckpt_substring>||<pattern>" -> "Caption"
    We preserve JSON insertion order (Python 3.7+).
    """
    cols: List[ColumnSpec] = []
    for k, cap in captions.items():
        if "||" not in k:
            continue
        ckpt_sub, pat = k.split("||", 1)
        ckpt_sub = ckpt_sub.strip()
        pat = pat.strip()
        if ckpt_sub and pat:
            cols.append(ColumnSpec(ckpt_sub=ckpt_sub, pattern=pat, caption=str(cap)))
    if not cols:
        raise ValueError("No valid caption keys found (expected 'ckpt||pattern').")
    return cols


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument("--spec", type=Path, required=True)
    args = ap.parse_args()

    spec = json.loads(args.spec.read_text())
    run_glob = spec.get("run_glob", "*")
    scenes: Dict[str, List[int]] = spec.get("scenes", {})
    ckpt_to_patterns: Dict[str, List[str]] = spec.get("ckpt_to_patterns", {})
    captions: Dict[str, str] = spec.get("captions", {})
    ctxt_views: List[int] = [int(x) for x in spec.get("ctxt_views", [])]
    layout = spec.get("layout", {})

    if not scenes:
        raise SystemExit("Spec must contain non-empty 'scenes'.")
    if not ckpt_to_patterns:
        raise SystemExit("Spec must contain non-empty 'ckpt_to_patterns'.")
    if not captions:
        raise SystemExit("Spec must contain non-empty 'captions'.")
    if not ctxt_views:
        raise SystemExit("Spec must contain non-empty 'ctxt_views'.")

    # Columns defined by captions (your requirement)
    columns = columns_from_captions(captions)
    col_labels = [c.caption for c in columns]

    # Discover runs
    run_dirs = [
        d for d in sorted(args.input_dir.glob(run_glob))
        if d.is_dir() and (d / "sdf_eval.xlsx").exists() and (d / "target_renderings").exists()
    ]
    if not run_dirs:
        raise SystemExit(f"No run directories found under {args.input_dir} matching '{run_glob}'.")

    # Index runs by (ctx, ckpt_substring)
    # map: (ctx, ckpt_sub) -> list of run paths (deterministic order)
    ckpt_substrings = list(ckpt_to_patterns.keys())
    runs_index: Dict[Tuple[int, str], List[Tuple[Path, str, str]]] = {}  # (ctx, ckpt_sub) -> [(run, run_short, ckpt_path)]

    for run in run_dirs:
        try:
            num_ctx, ckpt_path = read_config_from_sdf_eval(run / "sdf_eval.xlsx")
        except Exception as e:
            print(e)
            continue
        matched = ckpt_substring_match(ckpt_path, ckpt_substrings)
        if matched is None:
            continue
        runs_index.setdefault((num_ctx, matched), []).append((run, shorten_run(run.name), ckpt_path))

    for k in list(runs_index.keys()):
        runs_index[k].sort(key=lambda t: t[1])  # run_short

    # Output dirs
    args.output_dir.mkdir(parents=True, exist_ok=True)
    copied_dir = args.output_dir / "copied_images"
    copied_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = args.output_dir / "svg"
    svg_dir.mkdir(parents=True, exist_ok=True)

    # Generate SVGs
    for scene_id, view_list in scenes.items():
        scene_short = shorten_scene(scene_id)

        # Determine available (view,isoval) pairs by scanning runs that exist for any (ctx, col.ckpt_sub)
        pairs = set()
        for vi in view_list:
            # scan all ctx/columns run candidates to discover isovals
            for ctx in ctxt_views:
                for col in columns:
                    run_candidates = runs_index.get((ctx, col.ckpt_sub), [])
                    if not run_candidates:
                        continue
                    run = run_candidates[0][0]
                    scene_dir = run / "target_renderings" / scene_id
                    if not scene_dir.exists():
                        continue
                    for p in scene_dir.glob("*.png"):
                        pvi = parse_view_index(p.name)
                        iso = parse_isoval(p.name)
                        if pvi == vi and iso is not None and col.pattern in p.stem:
                            pairs.add((vi, iso))
        pairs = sorted(pairs)
        if not pairs:
            print(f"[WARN] No (view,isoval) found for scene {scene_id}")
            continue

        for (vi, iso) in pairs:
            row_labels = [f"{ctx}" for ctx in ctxt_views]
            grid: List[List[Cell]] = []

            for ctx in ctxt_views:
                row_cells: List[Cell] = []
                for col in columns:
                    # Only allow patterns the ckpt family claims it supports
                    allowed = ckpt_to_patterns.get(col.ckpt_sub, [])
                    if col.pattern not in allowed:
                        row_cells.append(Cell(caption=col.caption, image_path=None))
                        continue

                    run_candidates = runs_index.get((ctx, col.ckpt_sub), [])
                    if not run_candidates:
                        row_cells.append(Cell(caption=col.caption, image_path=None))
                        continue

                    run, run_short, _ckpt_path = run_candidates[0]
                    scene_dir = run / "target_renderings" / scene_id

                    chosen: Optional[Path] = None
                    if scene_dir.exists():
                        # find file matching view+isoval+pattern
                        # e.g. 0000_pts_0_pred.png
                        for p in sorted(scene_dir.glob("*.png")):
                            if parse_view_index(p.name) != vi:
                                continue
                            if parse_isoval(p.name) != iso:
                                continue
                            
                            cam_vis_pattern = "camvis" in col.pattern
                            cam_vis_stem = "camvis" in p.stem
                            
                            # print("cam_vis_pattern == cam_vis_stem", cam_vis_pattern, cam_vis_stem)
                            
                            if (col.pattern.replace("_camvis_", "") in p.stem) and (cam_vis_pattern == cam_vis_stem):
                                chosen = p
                                break

                    copied_path = None
                    if chosen is not None and chosen.exists():
                        dst_name = safe_slug(
                            f"{run_short}__{scene_short}__ctx{ctx}__v{vi:04d}__pts{iso}__{col.ckpt_sub}__{col.pattern}.png"
                        )
                        copied_path = copied_dir / dst_name
                        if not copied_path.exists():
                            shutil.copy2(chosen, copied_path)

                    row_cells.append(Cell(caption=col.caption, image_path=copied_path))

                grid.append(row_cells)

            title = f"{scene_short} | v={vi:04d} | pts={iso}"
            out_svg = svg_dir / safe_slug(
                f"grid__{scene_short}__v{vi:04d}__pts{iso}__ctxs{'-'.join(map(str, ctxt_views))}.svg"
            )
            render_svg_grid_multirow(out_svg, title, row_labels, col_labels, grid, layout)
            print(f"[OK] {out_svg}")

    print(f"\nSVGs: {svg_dir}")
    print(f"Copied images: {copied_dir}")
    print(f"All intermediates kept in: {args.output_dir}")


if __name__ == "__main__":
    main()
