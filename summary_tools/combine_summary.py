#!/usr/bin/env python3
"""
Batch summary builder for sdf_eval.xlsx files.

What it does:
1) Recursively finds all files named "sdf_eval.xlsx" inside --input_dir
2) For EACH found workbook:
   - Reads 00_CONFIG to get context/target views and from_pretrained path
   - For EACH metric sheet whose FIRST CHARACTER is a digit (e.g. "2_pts_0_sampled_..."):
       * Parses (isoval in vox, gt from) from the sheet name
       * Averages metrics across scenes (dropping invalid scene rows where any metric is non-numeric)
       * Produces one entry row with columns:
           ckpt, isoval in vox, gt from, context views, target views, invalids, emd, fscore, precision, recall
3) Writes each entry row as a CSV file into --output_dir/entries/
4) Combines all entry rows into:
   - --output_dir/summary.ods
   - --output_dir/summary.xlsx

Notes:
- "invalids" counts scene rows excluded from averages because any of the required metrics
  (emd_dist|emd, fscore, precision, recall) is non-numeric or missing.

Usage:
  python build_summary.py --input_dir /path/to/experiments --output_dir /path/to/out

Dependencies:
  pip install pandas openpyxl odfpy
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


OUT_COLUMNS = [
    "ckpt",
    "sheet name",
    "isoval in vox",
    "gt from",
    "context views",
    "target views",
    "invalids",
    "emd_dist",
    "fscore",
    "precision",
    "recall",
    "fscore_half_vox",
    "precision_half_vox",
    "recall_half_vox",
    "p_valid",
    "dist_p_to_b",
    "dist_b_to_p",
    "all_valid_and_trunc",
    "sdf mae within 0.038",
    "udf mae within 0.038",
    "sdf all mae",
    "udf all mae",
    "sdf mse within 0.038",
    "udf mse within 0.038",
    "sdf mse",
    "udf mse",
    "sdf_diff within 0.038", "udf_diff within 0.038",
    "chamfer"
]


# required1 = [emd_col, "fscore", "precision", "recall"]
required1 = ["fscore", "precision", "recall",
    "fscore_half_vox",
    "precision_half_vox",
    "recall_half_vox", 
    "dist_p_to_b",
    "dist_b_to_p",
    "chamfer",
    "emd_dist"]
required2 = [
    "p_valid",
    "all_valid_and_trunc",
    "sdf mae within 0.038",
    "udf mae within 0.038",
    "sdf all mae",
    "udf all mae",
    "sdf mse within 0.038",
    "udf mse within 0.038",
    "sdf mse",
    "udf mse"
    ]
required3 = [
    # "p_valid",
    "sdf_diff within 0.038", "udf_diff within 0.038"#, "sdf_all", "udf_all",
    ]

def _norm(x: object) -> str:
    s = "" if x is None else str(x)
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def read_config_kv(xlsx_path: Path, sheet_name: str = "00_CONFIG") -> Dict[str, str]:
    """Reads 00_CONFIG where col A is key and col B is value."""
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


def metric_sheet_names(xlsx_path: Path) -> List[str]:
    """All sheets except 00_CONFIG whose first character is a digit."""
    xl = pd.ExcelFile(xlsx_path, engine="openpyxl")
    out = []
    for name in xl.sheet_names:
        if name == "00_CONFIG":
            continue
        if name and name[0].isdigit():
            out.append(name)
    return out


def parse_isoval_and_gt_from_sheetname(sheet_name: str) -> Tuple[int, str]:
    """
    Example: "2_pts_0_sampled_from_mesh_gt_VS" -> (0, "sampled")
    isoval: parsed from '_pts_<N>_' if possible else '_<N>_' fallback.
    gt from: 'sampled' if contains sampled, else 'mc' if contains mc.
    """
    s = sheet_name.lower()

    m = re.search(r"_pts_(\d+)_", s)
    if m:
        isoval = int(m.group(1))
    else:
        m2 = re.search(r"_(\d+)_", s)
        if not m2:
            isoval = 0
            # raise ValueError(f"Could not parse isoval in vox from sheet name: {sheet_name}")
        else:
            isoval = int(m2.group(1))

    if "sampled" in s or "_sampled_" in s:
        gt = "sampled"
    elif re.search(r"\bmc\b", s) or "_mc_" in s or "mc_" in s:
        gt = "mc"
    elif "sdf_from_mesh" in s:
        gt = "sdf from mesh"
    else:
        gt = "unknown"
        # raise ValueError(f"Could not parse gt from sheet name: {sheet_name}")

    return isoval, gt


def short_ckpt_id(from_pretrained_path: str) -> str:
    """
    /.../<run_name>/checkpoints/epoch_6-step_6500.ckpt -> run_name
    """
    p = Path(from_pretrained_path)
    run_name = p.parent.parent.name if p.parent.name == "checkpoints" else p.parent.name
    run_name = run_name[20:] # strip date
    return run_name


def read_metrics_sheet_average(xlsx_path: Path, sheet_name: str) -> Tuple[Dict[str, float], int]:
    """
    Reads a metrics sheet and computes mean across VALID scene rows.
    Counts invalid rows where ANY required metric is non-numeric/missing.

    Required metrics per-row:
      emd_dist (preferred) OR emd,
      fscore, precision, recall
    """
    

    raw = pd.read_excel(xlsx_path, sheet_name=sheet_name, header=None, engine="openpyxl")

    # Find header row: first column equals "scene"
    header_row = None
    for r in range(min(400, raw.shape[0])):
        v = raw.iat[r, 0]
        if isinstance(v, str) and v.strip().lower() == "scene":
            header_row = r
            break
    if header_row is None:
        raise ValueError(f"Could not find header row starting with 'scene' in sheet '{sheet_name}'")

    header = [_norm(x).strip()[:21] for x in raw.iloc[header_row].tolist()] # remove annoyingly many decimals
    data = raw.iloc[header_row + 1 :].copy()
    data.columns = header
    data = data.dropna(how="all")
    if data.empty:
        raise ValueError(f"No scene rows found in sheet '{sheet_name}'")

    emd_col = "emd_dist" if "emd_dist" in data.columns else ("emd" if "emd" in data.columns else None)


    missing1 = [c for c in required1 if c not in data.columns] 
    missing2 = [c for c in required2 if c not in data.columns] 
    missing3 = [c for c in required3 if c not in data.columns] 
    
    
    required = None
    if missing1 and missing2 and missing3:
        raise ValueError(f"Missing required metric columns in '{sheet_name}': {missing1}{missing2}")
    if not missing2:
        required = required2 
    if not missing3:
        required = required3 
    if not missing1:
        if emd_col is None:
            raise ValueError(f"Neither 'emd_dist' nor 'emd' exists in sheet '{sheet_name}'")
        required = required1 

    if required is None:
        print("required not found in ",data.columns)


    # numeric coercion
    num = {c: pd.to_numeric(data[c], errors="coerce") for c in required}

    valid_mask = pd.Series(True, index=data.index)
    for c in required:
        valid_mask &= num[c].notna()

    invalids = int((~valid_mask).sum())
    valid = pd.DataFrame({c: num[c] for c in required})[valid_mask]
    if valid.empty:
        raise ValueError(f"All rows invalid in '{sheet_name}' (after numeric coercion).")
    
    out = {c: float(valid[c].mean()) for c in required }

    # out = {
    #     "emd": float(valid[emd_col].mean()),
    #     "fscore": float(valid["fscore"].mean()),
    #     "precision": float(valid["precision"].mean()),
    #     "recall": float(valid["recall"].mean()),
    #     "sdf_all": float(valid["sdf_all"].mean()),
    #     "udf_all": float(valid["udf_all"].mean()),
    #     "sdf_diff within 0.075": float(valid["sdf_diff within 0.075"].mean()),
    #     "udf_diff within 0.075": float(valid["udf_diff within 0.075"].mean()),
    # }
    return out, invalids


def make_entry_for_sheet(xlsx_path: Path, sheet_name: str) -> pd.DataFrame:
    cfg = read_config_kv(xlsx_path, "00_CONFIG")

    k_ctx = ".dataset.objaverse.view_sampler.num_context_views"
    k_tgt = ".dataset.objaverse.view_sampler.num_target_views"
    k_ckpt = ".checkpointing.from_pretrained"
    for k in (k_ctx, k_tgt):
        if k not in cfg or cfg[k] == "":
            raise ValueError(f"Missing '{k}' in 00_CONFIG")

    context_views = int(float(cfg[k_ctx]))
    target_views = int(float(cfg[k_tgt]))
    
    

    isoval, gt_from = parse_isoval_and_gt_from_sheetname(sheet_name)    
    # print("misoval, gt_from", isoval, gt_from)

    metrics, invalids = read_metrics_sheet_average(xlsx_path, sheet_name)
    # print("make entry 3", sheet_name)
    if not k_ckpt in cfg:
        from_pretrained = "VGGT"
        ckpt = from_pretrained
        
    else:
        from_pretrained = cfg[k_ckpt]
        ckpt = short_ckpt_id(from_pretrained)
        

    row = {
        "ckpt": ckpt,
        "sheet name": sheet_name,
        "isoval in vox": isoval,
        "gt from": gt_from,
        "context views": context_views,
        "target views": target_views,
        "invalids": invalids,
        **metrics,
    }
    return pd.DataFrame([row], columns=OUT_COLUMNS)


def make_entry_for_benchmark(xlsx_path: Path, benchmark_path: Path) -> pd.DataFrame:
    cfg = read_config_kv(xlsx_path, "00_CONFIG")

    k_ctx = ".dataset.objaverse.view_sampler.num_context_views"
    k_tgt = ".dataset.objaverse.view_sampler.num_target_views"
    k_ckpt = ".checkpointing.from_pretrained"
    for k in (k_ctx, k_tgt):
        if k not in cfg or cfg[k] == "":
            raise ValueError(f"Missing '{k}' in 00_CONFIG")

    context_views = int(float(cfg[k_ctx]))
    target_views = int(float(cfg[k_tgt]))

    if k_ckpt not in cfg:
        ckpt = "VGGT"
    else:
        ckpt = short_ckpt_id(cfg[k_ckpt])

    with benchmark_path.open("r", encoding="utf-8") as f:
        bench = json.load(f)
    if not isinstance(bench, dict):
        raise ValueError(f"benchmark.json must contain an object: {benchmark_path}")

    metrics: Dict[str, float] = {}
    for key, values in bench.items():
        print(key)
        if not isinstance(values, list) or len(values) == 0:
            raise ValueError(f"Benchmark metric '{key}' must be a non-empty list")
        vals = [float(v) for v in values]
        metrics[key] = float(sum(vals) / len(vals))
    print(metrics.keys())
    row = {
        "ckpt": ckpt,
        "sheet name": "benchmark",
        "isoval in vox": -10,
        "gt from": "time",
        "context views": context_views,
        "target views": target_views,
        "invalids": "",
        **metrics,
    }
    return pd.DataFrame([row])


def safe_filename(s: str) -> str:
    s = re.sub(r"[^\w\-.]+", "_", s.strip())
    return s[:200] if len(s) > 200 else s


def rglob_name_recurse_symlinks(root: Path, target_name: str) -> List[Path]:
    """Recursive name match that follows symlinked directories (py<3.13 fallback)."""
    matches: List[Path] = []
    stack: List[str] = [str(root)]
    seen_dirs: set[Tuple[int, int]] = set()

    while stack:
        current = stack.pop()
        try:
            st = os.stat(current)
        except OSError:
            continue

        dir_key = (st.st_dev, st.st_ino)
        if dir_key in seen_dirs:
            continue
        seen_dirs.add(dir_key)

        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=True):
                            stack.append(entry.path)
                        elif entry.name == target_name and entry.is_file(follow_symlinks=True):
                            matches.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue

    matches.sort()
    return matches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    args = ap.parse_args()

    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir

    if not input_dir.exists():
        raise SystemExit(f"input_dir not found: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    entries_dir = output_dir / "entries"
    entries_dir.mkdir(parents=True, exist_ok=True)

    xlsx_files = rglob_name_recurse_symlinks(input_dir, "sdf_eval.xlsx")
    if not xlsx_files:
        raise SystemExit(f"No sdf_eval.xlsx found under: {input_dir}")
    
    benchmark_files = rglob_name_recurse_symlinks(input_dir, "benchmark.json")
    benchmarks_by_xlsx_dir: Dict[Path, List[Path]] = {}
    for benchmark_path in benchmark_files:
        xlsx_dir = benchmark_path.parent.parent
        benchmarks_by_xlsx_dir.setdefault(xlsx_dir, []).append(benchmark_path)

    all_entries: List[pd.DataFrame] = []
    failures: List[str] = []

    for xlsx_path in xlsx_files:
        try:
            sheets = metric_sheet_names(xlsx_path)
            if not sheets:
                failures.append(f"{xlsx_path}: no metric sheets (names starting with digit)")
                continue

            for sheet in sheets:
                try:
                    entry = make_entry_for_sheet(xlsx_path, sheet)
                except Exception as e:
                    failures.append(f"{xlsx_path} [{sheet}]: {e}")
                    continue

                # write per-entry CSV
                rel = xlsx_path.relative_to(input_dir)
                tag = safe_filename(f"{rel.as_posix()}__{sheet}")
                out_csv = entries_dir / f"{tag}.csv"
                entry.to_csv(out_csv, index=False)
                # print(entry)
                all_entries.append(entry)

            bench_candidates = benchmarks_by_xlsx_dir.get(xlsx_path.parent, [])
            if len(bench_candidates) == 0:
                failures.append(f"{xlsx_path}: no matching benchmark.json (expected benchmark.parent.parent == {xlsx_path.parent})")
            else:
                if len(bench_candidates) > 1:
                    failures.append(f"{xlsx_path}: multiple matching benchmark.json files, using first: {bench_candidates}")
                benchmark_path = bench_candidates[0]
                try:
                    bench_entry = make_entry_for_benchmark(xlsx_path, benchmark_path)
                    rel = xlsx_path.relative_to(input_dir)
                    tag = safe_filename(f"{rel.as_posix()}__benchmark")
                    out_csv = entries_dir / f"{tag}.csv"
                    bench_entry.to_csv(out_csv, index=False)
                    # print(bench_entry)
                    all_entries.append(bench_entry)
                except Exception as e:
                    failures.append(f"{xlsx_path} [benchmark {benchmark_path}]: {e}")

        except Exception as e:
            failures.append(f"{xlsx_path}: {e}")

    if not all_entries:
        raise SystemExit("No entries produced. Check failures printed below.")

    summary = pd.concat(all_entries, ignore_index=True)

    # Sort for readability
    if set(["metric"]).issubset(summary.columns):
        summary = summary.sort_values(["metric"])
    else:
        summary = summary.sort_values(["ckpt", "sheet name", "gt from", "isoval in vox", "context views"], kind="mergesort")

    # Write combined summary
    summary_ods = output_dir / "summary.ods"
    summary_xlsx = output_dir / "summary.xlsx"

    # ODS (requires odfpy)
    with pd.ExcelWriter(summary_ods, engine="odf") as w:
        summary.to_excel(w, index=False, sheet_name="summary")

    # XLSX (handy alternative)
    with pd.ExcelWriter(summary_xlsx, engine="openpyxl") as w:
        summary.to_excel(w, index=False, sheet_name="summary")

    print(f"Found sdf_eval.xlsx: {len(xlsx_files)}")
    print(f"Produced entries: {len(all_entries)}  (saved to {entries_dir})")
    print(f"Wrote combined: {summary_ods}")
    print(f"Wrote combined: {summary_xlsx}")

    if failures:
        print("\nFailures (kept going):")
        for f in failures:
            print(f"  - {f}")


if __name__ == "__main__":
    main()
