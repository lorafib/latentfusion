#!/usr/bin/env python3
"""
Plot summary.xlsx/.ods according to a JSON plot specification.

JSON format (example provided by user):
{
  "plot_list": [
    [
      {"name": "...", "ckpt": "...", "sheet name": "...", "gt from": "...", "isoval in vox": 0},
      ...
    ],
    ...
  ]
}

Definitions:
- One plotEntry (list of lines) -> creates ONE chart per metric.
- Each line is selected from summary by tuple:
    (ckpt, sheet name, gt from, isoval in vox)
- x-axis: context views
- y-axis: metric value
- Each line uses 'name' for legend label.

Engines:
- excel: openpyxl ScatterChart (Series.smooth = False)
- matplotlib: renders PNGs and inserts into XLSX

Usage:
  python plot_from_json.py --summary summary.xlsx --spec plot_list.json -o out.xlsx
  python plot_from_json.py --summary summary.ods  --spec plot_list.json -o out.xlsx --plot_engine matplotlib

Dependencies:
  pip install pandas openpyxl matplotlib odfpy
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.marker import Marker
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font
from openpyxl.utils.dataframe import dataframe_to_rows

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import colormaps as cm
from matplotlib.colors import to_hex


# Default metric candidates (use those present in the summary file)
# METRIC_CANDIDATES = ["emd", "fscore", "precision", "recall", 
#                      "sdf_diff within 0.075", "udf_diff within 0.075", "sdf_all", "udf_all"]
METRIC_CANDIDATES = ["fscore", "precision", "recall",
    "fscore_half_vox",
    "precision_half_vox",
    "recall_half_vox",
    "sdf_diff within 0.038", "udf_diff within 0.038", "sdf_all", "udf_all",
    "p_valid",
    "all_valid_and_trunc",
    "sdf mae within 0.038",
    "udf mae within 0.038",
    "sdf all mae",
    "udf all mae",
    "sdf mse within 0.038",
    "udf mse within 0.038",
    "sdf mse",
    "udf mse",
    "dist_p_to_b",
    "dist_b_to_p",
    "chamfer",
    "emd_dist",
    "forward",
    "poisson",
    "build tsdf gt",
    "Total time"
    ]

COL_CKPT = "ckpt"
COL_SHEET = "sheet name"
COL_GT = "gt from"
COL_ISO = "isoval in vox"
COL_X = "context views"
CMU_FONT_FALLBACK = Path("/path/to/summary_tools/cmunrm.ttf")


def _read_summary(path: Path, sheet: str | int | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, engine="openpyxl")
    elif path.suffix.lower() == ".ods":
        df = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, engine="odf")
    else:
        raise ValueError("summary must be .xlsx or .ods")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _ensure_required_cols(df: pd.DataFrame) -> List[str]:
    required = [COL_CKPT, COL_SHEET, COL_GT, COL_ISO, COL_X]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Summary missing required columns: {missing}. Found: {list(df.columns)}")

    metrics = [m for m in METRIC_CANDIDATES if m in df.columns]
    print(metrics)
    if not metrics:
        raise ValueError(f"Summary has none of metric columns {METRIC_CANDIDATES}. Found: {list(df.columns)}")
    return metrics


def _coerce_summary(df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    d = df.copy()
    d[COL_X] = pd.to_numeric(d[COL_X], errors="coerce")
    d[COL_ISO] = pd.to_numeric(d[COL_ISO], errors="coerce")
    for m in metrics:
        d[m] = pd.to_numeric(d[m], errors="coerce")

    d = d.dropna(subset=[COL_CKPT, COL_SHEET, COL_GT, COL_ISO, COL_X])
    d[COL_ISO] = d[COL_ISO].astype(int)
    return d


def _load_spec(spec_path: Path) -> List[List[dict]]:
    obj = json.loads(spec_path.read_text())
    if "plot_list" not in obj or not isinstance(obj["plot_list"], list):
        raise ValueError("Spec JSON must contain key 'plot_list' with a list value.")
    plot_list = obj["plot_list"]
    for i, entry in enumerate(plot_list):
        if not isinstance(entry, list):
            raise ValueError(f"plot_list[{i}] must be a list of line objects.")
        for j, line in enumerate(entry):
            for k in ["name", "ckpt", "sheet name", "gt from", "isoval in vox"]:
                if k not in line:
                    raise ValueError(f"plot_list[{i}][{j}] missing key '{k}'.")
    return plot_list


def _tab10_color_map(keys: List[str]) -> Dict[str, str]:
    # requested colormap usage
    cmap = cm.get_cmap("tab10")
    out: Dict[str, str] = {}
    for i, k in enumerate(keys):
        out[k] = to_hex(cmap(i % 10), keep_alpha=False).replace("#", "").upper()
    return out


def _add_df_sheet(wb: Workbook, name: str, df: pd.DataFrame, freeze: str = "A2") -> None:
    ws = wb.create_sheet(name)
    ws.freeze_panes = freeze

    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
        ws.append(row)
        if r_idx == 1:
            for c in range(1, len(row) + 1):
                ws.cell(row=r_idx, column=c).font = Font(bold=True)
                ws.cell(row=r_idx, column=c).alignment = Alignment(horizontal="center", vertical="center")

    # basic width
    for col in ws.columns:
        letter = col[0].column_letter
        max_len = 0
        for cell in col[: min(2000, len(col))]:
            v = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(v))
        ws.column_dimensions[letter].width = min(max(10, max_len + 2), 60)


# -------------------------
# Excel engine helpers
# -------------------------

def _write_chartdata_for_spec(
    wb: Workbook,
    summary: pd.DataFrame,
    plot_list: List[List[dict]],
    metrics: List[str],
) -> Tuple[str, List[Tuple[int, str]]]:
    """
    Creates a visible ChartData sheet.

    Writes one block per (plot_index, metric):
      Title row: "plot=<i> | metric=<m>"
      Pivot table:
        col A: context views
        cols B..: one column per line (legend name), containing values

    Returns:
      chartdata_sheet_name,
      chart_blocks = list of tuples: (title_row_index, metric)
         (the title row is used to locate the block later)
    """
    ws = wb.create_sheet("ChartData")  # keep visible for sanity
    chart_blocks: List[Tuple[int, str]] = []

    row_cursor = 1

    for plot_idx, lines in enumerate(plot_list):
        for metric in metrics:
            title = f"metric={metric} | gt={str(lines[0]['gt from'])} | iso={str(lines[0]['isoval in vox'])}"
            ws.cell(row=row_cursor, column=1, value=title).font = Font(bold=True)
            title_row = row_cursor
            row_cursor += 1

            # Build per-line dataframes from summary
            line_series = []
            line_names = []
            for line in lines:
                sel = summary[
                    (summary[COL_CKPT].astype(str) == str(line["ckpt"])) &
                    (summary[COL_SHEET].astype(str) == str(line["sheet name"])) &
                    (summary[COL_GT].astype(str) == str(line["gt from"])) &
                    (summary[COL_ISO].astype(int) == int(line["isoval in vox"]))
                ][[COL_X, metric]].dropna(subset=[metric])

                print(line, sel)
                sel = sel.sort_values(COL_X)
                line_series.append(sel.set_index(COL_X)[metric])
                line_names.append(str(line["name"]))

            # Align on union of all x values
            if not line_series:
                row_cursor += 2
                continue

            union_x = sorted(set().union(*[s.index.tolist() for s in line_series]))
            if not union_x:
                row_cursor += 2
                continue

            # Header row
            ws.cell(row=row_cursor, column=1, value=COL_X).font = Font(bold=True)
            for j, nm in enumerate(line_names, start=2):
                ws.cell(row=row_cursor, column=j, value=nm).font = Font(bold=True)
            header_row = row_cursor
            row_cursor += 1

            # Data rows
            for x in union_x:
                ws.cell(row=row_cursor, column=1, value=float(x))
                for j, s in enumerate(line_series, start=2):
                    v = s.get(x, None)
                    if v is not None and not (isinstance(v, float) and pd.isna(v)):
                        ws.cell(row=row_cursor, column=j, value=float(v))
                row_cursor += 1

            chart_blocks.append((title_row, metric))
            row_cursor += 2

    return ws.title, chart_blocks


def _add_excel_charts_from_chartdata(
    wb: Workbook,
    chartdata_name: str,
    chart_blocks: List[Tuple[int, str]],
    colors_by_name: Dict[str, str],
) -> None:
    ws = wb.create_sheet("Charts")
    src = wb[chartdata_name]

    charts_per_row = 4
    chart_width = 15
    chart_height = 9

    for idx, (title_row, metric) in enumerate(chart_blocks):
        header_row = title_row + 1
        first_data_row = header_row + 1

        # Find last data row (stop on blank in col A)
        last_data_row = first_data_row
        while last_data_row <= src.max_row:
            a = src.cell(row=last_data_row, column=1).value
            if a is None or (isinstance(a, str) and a.strip() == ""):
                break
            last_data_row += 1
        last_data_row -= 1
        if last_data_row < first_data_row:
            continue

        # Number of series = count non-empty header cells in header_row from col 2 onward
        series_names = []
        col = 2
        while col <= src.max_column:
            v = src.cell(row=header_row, column=col).value
            if v is None or (isinstance(v, str) and v.strip() == ""):
                break
            series_names.append(str(v))
            col += 1

        xref = Reference(src, min_col=1, min_row=first_data_row, max_row=last_data_row)

        chart = ScatterChart()
        chart.scatterStyle = "marker"
        chart.title = src.cell(row=title_row, column=1).value  # "plot=i | metric=m"
        chart.x_axis.title = COL_X
        chart.y_axis.title = metric
        chart.legend.position = "r"

        for j, name in enumerate(series_names, start=2):
            yref = Reference(src, min_col=j, min_row=first_data_row, max_row=last_data_row)
            s = Series(yref, xref, title=name)
            s.marker = Marker(symbol="circle", size=5)
            s.smooth = False  # requested

            color = colors_by_name.get(name, "000000")
            s.graphicalProperties.line.solidFill = color
            s.marker.graphicalProperties.solidFill = color
            s.marker.graphicalProperties.line.solidFill = color

            chart.series.append(s)

        if idx >= 2: idx+=2 # HACK HACK move plots by two to have nicer alignment
        # place chart
        grid_r = idx // charts_per_row
        grid_c = idx % charts_per_row
        anchor_cell = ws.cell(row=1 + grid_r * 18, column=1 + grid_c * 10).coordinate
        chart.width = chart_width
        chart.height = chart_height
        ws.add_chart(chart, anchor_cell)


# -------------------------
# Matplotlib engine
# -------------------------

def _hex_to_mpl(hex_rgb_nohash: str) -> str:
    s = hex_rgb_nohash.strip().lstrip("#")
    return f"#{s}" if len(s) == 6 else "#000000"


CMU_FONT_FALLBACK = Path("/path/to/summary_tools/cmunrm.ttf")
def _configure_cmu_font() -> None:
    plt.rcParams["font.size"] = 14
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 14
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    plt.rcParams["legend.fontsize"] = 12

    cmu_names = {
        "CMU Serif",
        "CMU Roman",
        "CMU Sans Serif",
        "Computer Modern Unicode",
    }
    for entry in fm.fontManager.ttflist:
        if entry.name in cmu_names:
            plt.rcParams["font.family"] = entry.name
            return

    if CMU_FONT_FALLBACK.exists():
        fm.fontManager.addfont(str(CMU_FONT_FALLBACK))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(CMU_FONT_FALLBACK)).get_name()


def _render_plot_png(
    out_path: Path,
    title: str,
    metric: str,
    line_frames: List[Tuple[str, pd.DataFrame]],
    colors_by_name: Dict[str, str],
) -> None:
    plt.figure(figsize=(3.8, 4.2), dpi=120)

    for name, df in line_frames:
        df2 = df.sort_values(COL_X)
        plt.plot(
            df2[COL_X].values,
            df2[metric].values,
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=name,
            color=_hex_to_mpl(colors_by_name.get(name, "000000")),
        )

    # plt.title(title)
    plt.xlabel(COL_X)
    # plt.ylabel(metric)

    # if metric in ["p_valid", "fscore", "precision", "recall", "fscore_half_vox", "precision_half_vox", "recall_half_vox"]:
    #     plt.ylim(0.3,1)
    # else:
    #     plt.ylim(0.0,0.06)
        
    plt.grid(True, linewidth=0.5, alpha=0.4)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    print("save", out_path)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _add_matplotlib_charts(
    wb: Workbook,
    chartdata_name: str,
    chart_blocks: List[Tuple[int, str]],
    colors_by_name: Dict[str, str],
    outpath: Path
) -> None:
    _configure_cmu_font()

    ws = wb.create_sheet("Charts")
    src = wb[chartdata_name]

    charts_per_row = 3
    slot_cols = 10
    slot_rows = 20

    # set a consistent grid
    for c in range(1, 1 + charts_per_row * slot_cols):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 2.5
    for r in range(1, 1 + ((len(chart_blocks) + charts_per_row - 1) // charts_per_row) * slot_rows):
        ws.row_dimensions[r].height = 15

    # Reuse the ChartData sheet generated once in _write_chartdata_for_spec so both engines render identical data.
    if True:
        td_path = Path(outpath)
        idx = 0

        for title_row, metric in chart_blocks:
            header_row = title_row + 1
            first_data_row = header_row + 1

            # Determine data extent for this block from column A (context views).
            last_data_row = first_data_row
            while last_data_row <= src.max_row:
                a = src.cell(row=last_data_row, column=1).value
                if a is None or (isinstance(a, str) and a.strip() == ""):
                    break
                last_data_row += 1
            last_data_row -= 1

            # Read series names (one per non-empty header cell from col 2 onwards).
            series_names: List[str] = []
            col = 2
            while col <= src.max_column:
                v = src.cell(row=header_row, column=col).value
                if v is None or (isinstance(v, str) and v.strip() == ""):
                    break
                series_names.append(str(v))
                col += 1

            line_frames: List[Tuple[str, pd.DataFrame]] = []
            if series_names and last_data_row >= first_data_row:
                # Read the block once, then slice by series index (faster than per-series worksheet scans).
                data_rows = list(src.iter_rows(
                    min_row=first_data_row,
                    max_row=last_data_row,
                    min_col=1,
                    max_col=1 + len(series_names),
                    values_only=True,
                ))
                for i, name in enumerate(series_names, start=1):
                    xy = [(float(r[0]), float(r[i])) for r in data_rows if r[0] is not None and r[i] is not None]
                    if xy:
                        line_frames.append((name, pd.DataFrame(xy, columns=[COL_X, metric])))

            title = str(src.cell(row=title_row, column=1).value or f"metric={metric}")
            png_path = td_path / f"plot_{title} | {idx:03d}.png"

            # If all lines empty, still render a blank plot with title (helps debugging)
            if not line_frames:
                plt.figure(figsize=(6.4, 4.2), dpi=160)
                plt.title(title + " (no data)")
                plt.xlabel(COL_X)
                plt.ylabel(metric)
                plt.tight_layout()
                plt.savefig(png_path, bbox_inches="tight")
                plt.close()
            else:
                _render_plot_png(Path(str(png_path).replace("png","pdf")), title, metric, line_frames, colors_by_name)
                _render_plot_png(png_path, title, metric, line_frames, colors_by_name)

            img = XLImage(str(png_path))
            img.width = 640
            img.height = 420

            grid_r = idx // charts_per_row
            grid_c = idx % charts_per_row
            anchor_cell = ws.cell(row=1 + grid_r * slot_rows, column=1 + grid_c * slot_cols).coordinate
            ws.add_image(img, anchor_cell)

            idx += 1


# -------------------------
# Main
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True, help="summary.xlsx or summary.ods")
    ap.add_argument("--spec", type=Path, required=True, help="JSON plot spec file")
    ap.add_argument("-o", "--output_xlsx", type=Path, default=Path("summary_with_plots.xlsx"))
    ap.add_argument("--sheet", type=str, default=None, help="Optional sheet name in summary file")
    ap.add_argument("--plot_engine", choices=["excel", "matplotlib"], default="excel")
    args = ap.parse_args()

    summary_df = _read_summary(args.summary, args.sheet)
    metrics = _ensure_required_cols(summary_df)
    summary_df = _coerce_summary(summary_df, metrics)

    plot_list = _load_spec(args.spec)

    # Colors are assigned per *legend name* (the JSON "name" field)
    legend_names = []
    for entry in plot_list:
        for line in entry:
            legend_names.append(str(line["name"]))
    # Preserve first occurrence order
    seen = set()
    legend_names_unique = []
    for n in legend_names:
        if n not in seen:
            legend_names_unique.append(n)
            seen.add(n)

    colors_by_name = _tab10_color_map(legend_names_unique)

    wb = Workbook()
    wb.remove(wb.active)

    _add_df_sheet(wb, "Summary", summary_df)
    _add_df_sheet(wb, "Spec_flat", pd.DataFrame(
        [{"plot_index": i, **line} for i, entry in enumerate(plot_list) for line in entry]
    ))

    # Build ChartData once and share it across both engines.
    chartdata_name, chart_blocks = _write_chartdata_for_spec(wb, summary_df, plot_list, metrics)

    if args.plot_engine == "excel":
        _add_excel_charts_from_chartdata(wb, chartdata_name, chart_blocks, colors_by_name)
        # If you want ChartData hidden at the end, uncomment:
        # wb[chartdata_name].sheet_state = "hidden"
    else:
        _add_matplotlib_charts(wb, chartdata_name, chart_blocks, colors_by_name, args.output_xlsx.parent)

    wb.save(args.output_xlsx)
    print(f"Wrote: {args.output_xlsx.resolve()}")
    print(f"Charts produced: {len(plot_list) * len(metrics)}  (= #plot_entries * #metrics)")


if __name__ == "__main__":
    main()
