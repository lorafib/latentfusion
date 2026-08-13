#!/usr/bin/env python3
"""
Make ONE summary entry (one line) from an evaluation workbook (e.g. sdf_eval.xlsx)
so it can be appended into summary.ods / summary.xlsx later.

Extension requested:
- Adds column "invalids": number of scene rows where ANY metric field is non-numeric (or missing)
- Those invalid rows are EXCLUDED from the averages.

A row is considered invalid if, for that scene:
- emd_dist (or emd) is non-numeric, OR
- fscore is non-numeric, OR
- precision is non-numeric, OR
- recall is non-numeric

Usage:
  python make_summary_entry.py /path/to/sdf_eval.xlsx --sheet_index 2
  python make_summary_entry.py /path/to/sdf_eval.xlsx --sheet_index 2 --out_xlsx entry.xlsx
  python make_summary_entry.py /path/to/sdf_eval.xlsx --sheet_index 2 --out_csv entry.csv

Dependencies:
  pip install pandas openpyxl
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd


OUT_COLUMNS = [
    "ckpt",
    "isoval in vox",
    "gt from",
    "context views",
    "target views",
    "invalids",
    "emd",
    "fscore",
    "precision",
    "recall",
]


def _norm(x: object) -> str:
    s = "" if x is None else str(x)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def read_config_kv(xlsx_path: Path, sheet_name: str = "00_CONFIG") -> Dict[str, str]:
    """
    Reads 00_CONFIG where column A holds keys and column B holds values.
    Returns dict(key -> value_as_string).
    """
    df = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")
    cfg: Dict[str, str] = {}
    for _, row in df.iterrows():
        k = row.iloc[0] if len(row) > 0 else None
        v = row.iloc[1] if len(row) > 1 else None
        if k is None:
            continue
        ks = _norm(k)
        if ks == "":
            continue
        if v is None or (isinstance(v, float) and pd.isna(v)):
            vs = ""
        else:
            vs = _norm(v)
        cfg[ks] = vs
    return cfg


def select_sheet_by_first_char(xlsx_path: Path, sheet_index: str) -> str:
    """
    Select sheet whose name starts with the first character matching `sheet_index`.
    - If multiple match, pick the first in workbook order.
    """
    xl = pd.ExcelFile(xlsx_path, engine="openpyxl")
    sidx = str(sheet_index).strip()
    if sidx == "":
        raise ValueError("sheet_index must be non-empty")

    for name in xl.sheet_names:
        if name == "00_CONFIG":
            continue
        if len(name) > 0 and name[0] == sidx[0]:
            return name

    raise ValueError(
        f"No sheet found whose name starts with '{sidx[0]}'. "
        f"Available sheets: {xl.sheet_names}"
    )


def parse_isoval_and_gt_from_sheetname(sheet_name: str) -> Tuple[int, str]:
    """
    Example: "2_pts_0_sampled_from_mesh_gt_VS" -> (0, "sampled")

    isoval: parsed from '_pts_<N>_' if possible, else from '_<N>_' fallback.
    gt_from: 'sampled' if contains 'sampled', 'mc' if contains 'mc'.
    """
    s = sheet_name.lower()

    m = re.search(r"_pts_(\d+)_", s)
    if m:
        isoval = int(m.group(1))
    else:
        m2 = re.search(r"_(\d+)_", s)
        if not m2:
            raise ValueError(f"Could not parse isoval in vox from sheet name: {sheet_name}")
        isoval = int(m2.group(1))

    if "sampled" in s:
        gt = "sampled"
    elif re.search(r"\bmc\b", s) or "_mc_" in s or "mc_" in s:
        gt = "mc"
    else:
        raise ValueError(f"Could not parse gt from sheet name: {sheet_name}")

    return isoval, gt


def short_ckpt_id(from_pretrained_path: str, selected_sheet_name: str) -> str:
    """
    /.../<run_name>/checkpoints/epoch_6-step_6500.ckpt -> "<run_name>___<sheet_name>"
    """
    p = Path(from_pretrained_path)
    run_name = p.parent.parent.name if p.parent.name == "checkpoints" else p.parent.name
    return f"{run_name}___{selected_sheet_name}"


def read_metrics_sheet_average(xlsx_path: Path, sheet_name: str) -> Tuple[Dict[str, float], int]:
    """
    Reads sheet with a header row beginning with 'scene' in column 0.
    Computes mean metrics over all VALID scene rows and counts INVALID scene rows.

    Supported metric columns:
      - emd_dist or emd (emd_dist preferred)
      - fscore
      - precision
      - recall

    Returns:
      (metrics_dict, invalid_count)
    """
    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")

    # Find header row containing 'scene' in col 0
    header_row = None
    for r in range(min(400, raw.shape[0])):
        v = raw.iat[r, 0]
        if isinstance(v, str) and v.strip().lower() == "scene":
            header_row = r
            break
    if header_row is None:
        raise ValueError(f"Could not find a header row starting with 'scene' in sheet '{sheet_name}'")

    header = [_norm(x).strip() for x in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1 :].copy()
    data.columns = header
    data = data.dropna(how="all")
    if data.empty:
        raise ValueError(f"No data rows found under header in sheet '{sheet_name}'")

    # Decide which EMD column to use
    emd_col = "emd_dist" if "emd_dist" in data.columns else ("emd" if "emd" in data.columns else None)
    if emd_col is None:
        raise ValueError(f"Neither 'emd_dist' nor 'emd' exists in sheet '{sheet_name}'")

    required_cols = [emd_col, "fscore", "precision", "recall"]
    missing = [c for c in required_cols if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required metric columns in '{sheet_name}': {missing}. Available: {list(data.columns)}")

    # Convert required metric columns to numeric
    metrics_numeric = {}
    for c in required_cols:
        metrics_numeric[c] = pd.to_numeric(data[c], errors="coerce")

    # A row is valid only if ALL required metrics are numeric (not NaN)
    valid_mask = pd.Series(True, index=data.index)
    for c in required_cols:
        valid_mask &= metrics_numeric[c].notna()

    invalids = int((~valid_mask).sum())

    valid = pd.DataFrame({c: metrics_numeric[c] for c in required_cols})[valid_mask]
    if valid.empty:
        raise ValueError(
            f"All rows are invalid after numeric coercion in '{sheet_name}'. "
            f"Check for non-numeric values in {required_cols}."
        )

    out = {
        "emd": float(valid[emd_col].mean()),
        "fscore": float(valid["fscore"].mean()),
        "precision": float(valid["precision"].mean()),
        "recall": float(valid["recall"].mean()),
    }
    return out, invalids


def make_entry(xlsx_path: Path, sheet_index: str) -> pd.DataFrame:
    cfg = read_config_kv(xlsx_path, "00_CONFIG")

    k_ctx = ".dataset.objaverse.view_sampler.num_context_views"
    k_tgt = ".dataset.objaverse.view_sampler.num_target_views"
    k_ckpt = ".checkpointing.from_pretrained"
    for k in (k_ctx, k_tgt, k_ckpt):
        if k not in cfg or cfg[k] == "":
            raise ValueError(f"Missing '{k}' in 00_CONFIG")

    context_views = int(float(cfg[k_ctx]))
    target_views = int(float(cfg[k_tgt]))
    from_pretrained = cfg[k_ckpt]

    selected_sheet = select_sheet_by_first_char(xlsx_path, str(sheet_index))
    isoval, gt_from = parse_isoval_and_gt_from_sheetname(selected_sheet)

    metrics, invalids = read_metrics_sheet_average(xlsx_path, selected_sheet)
    ckpt = short_ckpt_id(from_pretrained, selected_sheet)

    row = {
        "ckpt": ckpt,
        "isoval in vox": isoval,
        "gt from": gt_from,
        "context views": context_views,
        "target views": target_views,
        "invalids": invalids,
        **metrics,
    }

    return pd.DataFrame([row], columns=OUT_COLUMNS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_xlsx", type=Path, help="e.g. sdf_eval.xlsx")
    ap.add_argument("--sheet_index", required=True, help="Match first character of sheet name (e.g. 2, 3, 4, ...)")
    ap.add_argument("--out_csv", type=Path, default=None, help="Write the one-row entry to CSV")
    ap.add_argument("--out_xlsx", type=Path, default=None, help="Write the one-row entry to XLSX")
    args = ap.parse_args()

    if not args.input_xlsx.exists():
        raise SystemExit(f"Input not found: {args.input_xlsx}")

    entry = make_entry(args.input_xlsx, args.sheet_index)

    # Always print a CSV line to stdout (easy to paste into summary.ods)
    print(entry.to_csv(index=False).strip())

    if args.out_csv:
        entry.to_csv(args.out_csv, index=False)
        print(f"Wrote CSV: {args.out_csv.resolve()}")

    if args.out_xlsx:
        with pd.ExcelWriter(args.out_xlsx, engine="openpyxl") as w:
            entry.to_excel(w, index=False, sheet_name="entry")
        print(f"Wrote XLSX: {args.out_xlsx.resolve()}")


if __name__ == "__main__":
    main()
