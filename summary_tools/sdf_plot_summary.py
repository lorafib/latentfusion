# #!/usr/bin/env python3
# """
# Create 12 embedded scatter plots (one per metric × (isoval in vox, gt from)) from a block-formatted ODS.

# - x axis: "context views"
# - y axis: corresponding metric (emd, fscore, precision, recall)
# - one line per "ckpt" (dot markers), unique color per ckpt
# - one plot per (metric, isoval in vox, gt from) tuple
# - embeds charts into an output XLSX

# Usage:
#   python make_plots.py /path/to/summary.ods -o summary_with_12plots.xlsx

# Dependencies:
#   pip install pandas odfpy openpyxl matplotlib
# """

# from __future__ import annotations

# import argparse
# import re
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple

# import pandas as pd

# from openpyxl import Workbook
# from openpyxl.utils.dataframe import dataframe_to_rows
# from openpyxl.styles import Font, Alignment
# from openpyxl.chart import ScatterChart, Reference, Series
# from openpyxl.chart.marker import Marker
# from openpyxl.chart.label import DataLabelList

# # Only used for a nice stable palette
# from matplotlib import colormaps as cm
# from matplotlib.colors import to_hex


# METRICS = ["emd", "fscore", "precision", "recall"]
# X_COL_CANON = "context views"
# ID_COL_CANON = "name"
# ISO_COL_CANON = "isoval in vox"
# GT_COL_CANON = "gt from"


# def norm(s: str) -> str:
#     """Normalize header-ish strings for matching."""
#     s = "" if s is None else str(s)
#     # s = s.strip().lower()
#     # s = re.sub(r"\s+", " ", s)
#     return s.lower()


# def first_nonnull(vals: List[object]) -> Optional[object]:
#     for v in vals:
#         if v is None:
#             continue
#         if isinstance(v, float) and pd.isna(v):
#             continue
#         if str(v).strip() == "":
#             continue
#         return v
#     return None


# @dataclass
# class Block:
#     header_row_idx: int
#     data_start_idx: int
#     data_end_idx: int  # inclusive
#     col_map: Dict[str, int]  # canonical -> df column index
#     isoval_in_vox: Optional[str]
#     gt_from: Optional[str]


# def find_value_near_label(grid: pd.DataFrame, row: int, label: str, look_rows: int = 6) -> Optional[str]:
#     """
#     Search within a small window above 'row' for a cell containing label,
#     then return the value in the next non-empty cell to the right.
#     """
#     label_n = norm(label)
#     r0 = max(0, row - look_rows)
#     for r in range(row, r0 - 1, -1):
#         for c in range(grid.shape[1]):
#             v = grid.iat[r, c]
#             if norm(v) == label_n:
#                 # value often in same row next col, but could be a few cols away
#                 right_vals = [grid.iat[r, cc] for cc in range(c + 1, min(grid.shape[1], c + 6))]
#                 val = first_nonnull(right_vals)
#                 if val is not None:
#                     return str(val).strip()
#     return None


# def detect_blocks(raw: pd.DataFrame) -> List[Block]:
#     """
#     Detect metric blocks by scanning for a header row that contains:
#       - 'context views'
#       - 'ckpt'
#       - at least one metric among METRICS
#     Then read rows until a blank-ish line ends the block.
#     Determine constant (isoval in vox, gt from) from either columns in block
#     or from labels in nearby rows above the header.
#     """
#     blocks: List[Block] = []

#     # We'll treat the raw ODS as a plain grid without headers.
#     grid = raw.copy()


#     # Build column mapping for columns we care about
#     col_map: Dict[str, int] = {}
#     for r in range(grid.shape[0]):
#         row_vals = [grid.iat[r, c] for c in range(grid.shape[1])]
#         row_norm = [norm(v) for v in row_vals]
#         # print(row_norm)

#         # quick check for a likely header row
#         has_x = X_COL_CANON in row_norm
#         has_id = ID_COL_CANON in row_norm
#         has_any_metric = any(m in row_norm for m in METRICS)

#         # if not (has_x and has_id and has_any_metric):
#         #     continue

#         for c, hn in enumerate(row_norm):
#             if hn == X_COL_CANON:
#                 col_map[X_COL_CANON] = c
#             elif hn == ID_COL_CANON:
#                 col_map[ID_COL_CANON] = c
#             elif hn == ISO_COL_CANON:
#                 col_map[ISO_COL_CANON] = c
#             elif hn == GT_COL_CANON:
#                 col_map[GT_COL_CANON] = c
#             elif hn in METRICS:
#                 col_map[hn] = c

#         # must have x, id, and at least one metric column
#         if (X_COL_CANON in col_map) and (ID_COL_CANON in col_map) and all(m in col_map for m in METRICS):
#             break

#     print(col_map)

#     for r in range(grid.shape[0]):

#         data_start = r + 1

#         # Find end of block: stop at first row that looks empty in the important columns
#         def row_is_empty(rr: int) -> bool:
#             # consider empty if ckpt is empty AND context views is empty
#             x_v = grid.iat[rr, col_map[X_COL_CANON]] if X_COL_CANON in col_map else None
#             id_v = grid.iat[rr, col_map[ID_COL_CANON]] if ID_COL_CANON in col_map else None
#             # print(x_v)
#             if (x_v is None or str(x_v).strip() == "" or (pd.isna(x_v))) and \
#                (id_v is None or str(id_v).strip() == "" or (pd.isna(id_v))):
#                 return True
#             return False

#         end = data_start
#         while end < grid.shape[0] and not row_is_empty(end):
#             end += 1
#         data_end = end - 1
#         if data_end < data_start:
#             # print("cont")
#             continue

#         # Determine isoval/gt values: prefer per-row columns if present; else look for labels above header.
#         iso_const = None
#         gt_const = None

#         if ISO_COL_CANON in col_map:
#             # take first non-empty in that column
#             vals = [grid.iat[rr, col_map[ISO_COL_CANON]] for rr in range(data_start, data_end + 1)]
#             v = first_nonnull(vals)
#             if v is not None:
#                 iso_const = str(v).strip()

#         if GT_COL_CANON in col_map:
#             vals = [grid.iat[rr, col_map[GT_COL_CANON]] for rr in range(data_start, data_end + 1)]
#             v = first_nonnull(vals)
#             if v is not None:
#                 gt_const = str(v).strip()

#         # If still None, find from labels near the header row
#         if iso_const is None:
#             iso_const = find_value_near_label(grid, r, ISO_COL_CANON)
#         if gt_const is None:
#             gt_const = find_value_near_label(grid, r, GT_COL_CANON)

#         blocks.append(
#             Block(
#                 header_row_idx=r,
#                 data_start_idx=data_start,
#                 data_end_idx=data_end,
#                 col_map=col_map,
#                 isoval_in_vox=iso_const,
#                 gt_from=gt_const,
#             )
#         )

#     # De-dup accidental overlapping headers (keep first if same header row)
#     uniq: Dict[int, Block] = {}
#     for b in blocks:
#         if b.header_row_idx not in uniq:
#             uniq[b.header_row_idx] = b
#     return [uniq[k] for k in sorted(uniq.keys())]


# def to_tidy(raw: pd.DataFrame, blocks: List[Block]) -> pd.DataFrame:
#     """
#     Create a tidy dataframe with columns:
#       context views, ckpt, isoval in vox, gt from, metric, value
#     """
#     rows = []

#     for b in blocks:
#         for rr in range(b.data_start_idx, b.data_end_idx + 1):
#             x = raw.iat[rr, b.col_map[X_COL_CANON]]
#             ckpt = raw.iat[rr, b.col_map[ID_COL_CANON]]

#             if x is None or str(x).strip() == "" or (isinstance(x, float) and pd.isna(x)):
#                 continue
#             if ckpt is None or str(ckpt).strip() == "" or (isinstance(ckpt, float) and pd.isna(ckpt)):
#                 continue

#             # per-row iso/gt if present, else block constant
#             iso = b.isoval_in_vox
#             gt = b.gt_from
#             if ISO_COL_CANON in b.col_map:
#                 v = raw.iat[rr, b.col_map[ISO_COL_CANON]]
#                 if v is not None and str(v).strip() != "" and not (isinstance(v, float) and pd.isna(v)):
#                     iso = str(v).strip()
#             if GT_COL_CANON in b.col_map:
#                 v = raw.iat[rr, b.col_map[GT_COL_CANON]]
#                 if v is not None and str(v).strip() != "" and not (isinstance(v, float) and pd.isna(v)):
#                     gt = str(v).strip()

#             # pull metrics
#             for m in METRICS:
#                 if m not in b.col_map:
#                     continue
#                 y = raw.iat[rr, b.col_map[m]]
#                 if y is None or (isinstance(y, float) and pd.isna(y)) or str(y).strip() == "":
#                     continue
#                 rows.append(
#                     {
#                         X_COL_CANON: float(x),
#                         ID_COL_CANON: str(ckpt).strip(),
#                         ISO_COL_CANON: None if iso is None else str(iso).strip(),
#                         GT_COL_CANON: None if gt is None else str(gt).strip(),
#                         "metric": m,
#                         "value": float(y),
#                     }
#                 )

#     tidy = pd.DataFrame(rows)
#     if tidy.empty:
#         return tidy

#     # Stable sorting
#     tidy.sort_values([ISO_COL_CANON, GT_COL_CANON, "metric", ID_COL_CANON, X_COL_CANON], inplace=True)
#     return tidy


# def palette_for_keys(keys: List[str]) -> Dict[str, str]:
#     """
#     Return dict: key -> hex rgb (no #) suitable for openpyxl solidFill.
#     Uses matplotlib tab20 and cycles if needed.
#     """
#     cmap = cm.get_cmap("tab20") #, max(len(keys), 1))
#     out = {}
#     for i, k in enumerate(keys):
#         out[k] = to_hex(cmap(i % cmap.N), keep_alpha=False).replace("#", "").upper()
#     return out


# def add_df_sheet(wb: Workbook, name: str, df: pd.DataFrame, freeze: str = "A2") -> None:
#     ws = wb.create_sheet(name)
#     ws.freeze_panes = freeze
#     # Write dataframe
#     for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
#         ws.append(row)
#         if r_idx == 1:
#             for c in range(1, len(row) + 1):
#                 ws.cell(row=r_idx, column=c).font = Font(bold=True)
#                 ws.cell(row=r_idx, column=c).alignment = Alignment(horizontal="center", vertical="center")

#     # Auto width (simple)
#     for col in ws.columns:
#         max_len = 0
#         col_letter = col[0].column_letter
#         for cell in col[: min(len(col), 2000)]:
#             v = "" if cell.value is None else str(cell.value)
#             max_len = max(max_len, len(v))
#         ws.column_dimensions[col_letter].width = min(max(10, max_len + 2), 45)


# def write_chartdata_sheet(wb: Workbook, tidy: pd.DataFrame) -> Tuple[str, Dict[Tuple[str, str, str], Dict[str, Tuple[int, int]]]]:
#     """
#     Create a "ChartData" sheet with one block per (metric, isoval, gt) containing:
#       col A: context views
#       then one column per ckpt with y values aligned to context views
#     Return:
#       sheet_name,
#       map[(metric, iso, gt)][ckpt] = (col_index_1based, nrows_including_header)
#     """
#     ws = wb.create_sheet("ChartData")
#     ws.sheet_state = "hidden"

#     chart_blocks: Dict[Tuple[str, str, str], Dict[str, Tuple[int, int]]] = {}
#     row_cursor = 1

#     # Normalize tuple values to strings for grouping
#     tidy2 = tidy.copy()
#     tidy2[ISO_COL_CANON] = tidy2[ISO_COL_CANON].fillna("NA").astype(str)
#     tidy2[GT_COL_CANON] = tidy2[GT_COL_CANON].fillna("NA").astype(str)

#     group_keys = sorted(tidy2.groupby(["metric", ISO_COL_CANON, GT_COL_CANON]).groups.keys())

#     for (metric, iso, gt) in group_keys:
#         g = tidy2[(tidy2["metric"] == metric) & (tidy2[ISO_COL_CANON] == iso) & (tidy2[GT_COL_CANON] == gt)]
#         if g.empty:
#             continue

#         # title row
#         ws.cell(row=row_cursor, column=1, value=f"metric={metric} | {ISO_COL_CANON}={iso} | {GT_COL_CANON}={gt}").font = Font(bold=True)
#         row_cursor += 1

#         # pivot
#         piv = g.pivot_table(index=X_COL_CANON, columns=ID_COL_CANON, values="value", aggfunc="first")
#         piv.sort_index(inplace=True)
#         piv_cols = list(piv.columns)

#         # header
#         ws.cell(row=row_cursor, column=1, value=X_COL_CANON).font = Font(bold=True)
#         for j, ckpt in enumerate(piv_cols, start=2):
#             ws.cell(row=row_cursor, column=j, value=str(ckpt)).font = Font(bold=True)

#         start_row = row_cursor
#         row_cursor += 1

#         # data
#         for x_val, row in piv.iterrows():
#             ws.cell(row=row_cursor, column=1, value=float(x_val))
#             for j, ckpt in enumerate(piv_cols, start=2):
#                 v = row.get(ckpt, None)
#                 if v is not None and not (isinstance(v, float) and pd.isna(v)):
#                     ws.cell(row=row_cursor, column=j, value=float(v))
#             row_cursor += 1

#         nrows = row_cursor - start_row  # includes header row for the block (the piv header)
#         chart_blocks[(metric, iso, gt)] = {str(ckpt): (j, nrows) for j, ckpt in enumerate(piv_cols, start=2)}

#         # blank row spacer
#         row_cursor += 2

#     return ws.title, chart_blocks


# def add_charts_sheet(
#     wb: Workbook,
#     chartdata_sheet: str,
#     chart_blocks: Dict[Tuple[str, str, str], Dict[str, Tuple[int, int]]],
#     ckpt_colors: Dict[str, str],
# ) -> None:
#     """
#     Add 12 charts (or however many groups exist) to a "Charts" sheet in a grid.
#     """
#     ws = wb.create_sheet("Charts")
#     ws.freeze_panes = "A1"
#     src = wb[chartdata_sheet]

#     groups = list(chart_blocks.keys())
#     groups.sort(key=lambda t: (t[0], t[1], t[2]))  # metric, iso, gt

#     # Layout: 3 columns of charts
#     charts_per_row = 3
#     chart_w = 15  # not pixels; excel-ish
#     chart_h = 9

#     # Need to find the start row of each block in ChartData to reference ranges.
#     # We'll locate titles by scanning column A.
#     title_to_row: Dict[Tuple[str, str, str], int] = {}
#     for r in range(1, src.max_row + 1):
#         v = src.cell(row=r, column=1).value
#         if not isinstance(v, str):
#             continue
#         m = re.match(r"metric=(\w+)\s+\|\s+isoval in vox=(.*?)\s+\|\s+gt from=(.*)", v)
#         if m:
#             metric, iso, gt = m.group(1), m.group(2), m.group(3)
#             title_to_row[(metric, iso, gt)] = r

#     # Create charts
#     for idx, (metric, iso, gt) in enumerate(groups):
#         # The pivot header row is one below title row
#         title_row = title_to_row.get((metric, iso, gt))
#         if title_row is None:
#             continue
#         header_row = title_row + 1
#         first_data_row = header_row + 1

#         # Determine how many data rows are in this block by scanning until blank in col A
#         last_data_row = first_data_row
#         while last_data_row <= src.max_row:
#             a = src.cell(row=last_data_row, column=1).value
#             if a is None or (isinstance(a, str) and a.strip() == ""):
#                 break
#             last_data_row += 1
#         last_data_row -= 1
#         if last_data_row < first_data_row:
#             continue

#         # x reference
#         xref = Reference(src, min_col=1, min_row=first_data_row, max_row=last_data_row)

#         chart = ScatterChart()
#         chart.scatterStyle = "marker"
#         chart.title = f"{metric} | {ISO_COL_CANON}={iso} | {GT_COL_CANON}={gt}"
#         chart.x_axis.title = X_COL_CANON
#         chart.y_axis.title = metric
#         chart.legend.position = "r"
#         chart.style = 2
#         chart.dLbls = DataLabelList()
#         chart.dLbls.showVal = False

#         # series per ckpt
#         ckpts = list(chart_blocks[(metric, iso, gt)].keys())
#         ckpts.sort()
#         for ckpt in ckpts:
#             col_idx, _nrows = chart_blocks[(metric, iso, gt)][ckpt]
#             yref = Reference(src, min_col=col_idx, min_row=first_data_row, max_row=last_data_row)
#             s = Series(yref, xref, title=ckpt)
#             s.marker = Marker(symbol="circle", size=5)
#             # color
#             color = ckpt_colors.get(ckpt)
#             if color:
#                 s.graphicalProperties.line.solidFill = color
#                 s.marker.graphicalProperties.solidFill = color
#                 s.marker.graphicalProperties.line.solidFill = color
#             chart.series.append(s)

#         # Place chart in grid
#         grid_r = idx // charts_per_row
#         grid_c = idx % charts_per_row

#         # approximate anchor cell (A1, K1, U1 ...)
#         # Each chart occupies ~10 rows x ~10 cols
#         anchor_col = 1 + grid_c * 10
#         anchor_row = 1 + grid_r * 18
#         anchor_cell = ws.cell(row=anchor_row, column=anchor_col).coordinate

#         chart.width = chart_w
#         chart.height = chart_h
#         ws.add_chart(chart, anchor_cell)

#     # Simple column widths so charts don't overlap weirdly
#     for c in range(1, 40):
#         ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 2.5


# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("input_ods", type=Path, help="Path to input .ods")
#     ap.add_argument("-o", "--output_xlsx", type=Path, default=Path("summary_with_12plots.xlsx"))
#     ap.add_argument("--sheet", type=str, default=None, help="Optional: specific sheet name to read from ODS")
#     args = ap.parse_args()

#     if not args.input_ods.exists():
#         raise SystemExit(f"Input not found: {args.input_ods}")

#     # Read ODS as raw grid (no header). Requires odfpy installed.
#     raw = pd.read_excel(args.input_ods, engine="odf", sheet_name=args.sheet, header=None)
#     print(raw.keys())

#     blocks = []
#     for v in raw.values():
#         blocks += detect_blocks(v)
#     tidy = to_tidy(raw["Sheet1"], blocks)

#     if tidy.empty:
#         raise SystemExit(
#             "No data extracted. The script couldn't detect blocks.\n"
#             "Tip: ensure header rows contain 'context views', 'ckpt', and metric columns like 'emd'."
#         )

#     # Verify number of groups (expected 12 if you have 3 tuples × 4 metrics)
#     tidy_norm = tidy.copy()
#     tidy_norm[ISO_COL_CANON] = tidy_norm[ISO_COL_CANON].fillna("NA").astype(str)
#     tidy_norm[GT_COL_CANON] = tidy_norm[GT_COL_CANON].fillna("NA").astype(str)
#     ngroups = tidy_norm.groupby(["metric", ISO_COL_CANON, GT_COL_CANON]).ngroups
#     print(f"Detected blocks: {len(blocks)}")
#     print(f"Detected (metric, isoval in vox, gt from) groups: {ngroups}")
#     if ngroups != 12:
#         print("NOTE: group count is not 12 — charts will match the groups found.")

#     # Color map per ckpt
#     ckpts = sorted(tidy[ID_COL_CANON].astype(str).unique().tolist())
#     ckpt_colors = palette_for_keys(ckpts)

#     # Build output workbook
#     wb = Workbook()
#     # Remove default sheet
#     wb.remove(wb.active)

#     # Raw export as readable table: keep original grid
#     raw_export = raw.copy()
#     raw_export["Sheet1"].columns = [f"c{c}" for c in range(raw_export["Sheet1"].shape[1])]
#     add_df_sheet(wb, "Raw", raw_export["Sheet1"])

#     add_df_sheet(wb, "Tidy", tidy)

#     chartdata_sheet, chart_blocks = write_chartdata_sheet(wb, tidy)

#     add_charts_sheet(wb, chartdata_sheet, chart_blocks, ckpt_colors)

#     wb.save(args.output_xlsx)
#     print(f"Wrote: {args.output_xlsx.resolve()}")


# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
"""
Create embedded scatter plots from a block-formatted ODS and write them into an XLSX.

TESTED against the updated formatting you uploaded where:
- There is one main header row (e.g. ckpt/name, isoval in vox, context views, target views, metrics...)
- ckpt values are often merged cells -> appear once then NaN; we forward-fill
- "gt from" is either an explicit column OR inferred from a block-label string in an extra column
  (often a long string containing "..._sampled_..." or "..._mc_..." and "VS").
- Blank separator rows are treated as *block boundaries* so we don't carry ckpt/labels across blocks.

Plots:
- x: "context views"
- y: metric value
- one series per ckpt (dot markers), different color per ckpt
- one chart per (metric × (isoval in vox, gt from)) tuple

Usage:
  python make_plots.py /path/to/summary.ods -o summary_with_plots.xlsx

Dependencies:
  pip install pandas odfpy openpyxl matplotlib
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.marker import Marker
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font
from openpyxl.utils.dataframe import dataframe_to_rows

import matplotlib.pyplot as plt
from matplotlib import colormaps as cm
from matplotlib.colors import to_hex


METRICS = ["emd", "fscore", "precision", "recall"]


def norm(x: object) -> str:
    s = "" if x is None else str(x)
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def pick_header_row(raw: pd.DataFrame) -> int:
    """Find the first row that looks like the main table header."""
    required = {"context views", "isoval in vox"}
    # id header could be 'ckpt' or 'name' depending on file
    id_candidates = {"ckpt", "name"}

    for r in range(raw.shape[0]):
        rn = [norm(raw.iat[r, c]) for c in range(raw.shape[1])]
        if required.issubset(set(rn)) and (set(rn) & id_candidates) and any(m in rn for m in METRICS):
            return r
    raise ValueError("Could not find a header row containing context views + isoval in vox + metrics.")


def build_column_map(header_row: List[object]) -> Dict[str, int]:
    """
    Map canonical column names -> index.

    Also optionally adds:
      __label__ : index of a column that seems to contain the block label string used to infer gt-from.
    """
    rn = [norm(v) for v in header_row]

    col_map: Dict[str, int] = {}

    # Identifier column
    if "ckpt" in rn:
        col_map["ckpt"] = rn.index("ckpt")
    elif "name" in rn:
        # some versions call it 'name' but it's the identifier
        col_map["ckpt"] = rn.index("name")

    # Required columns
    if "isoval in vox" in rn:
        col_map["isoval in vox"] = rn.index("isoval in vox")
    if "context views" in rn:
        col_map["context views"] = rn.index("context views")

    # Optional
    if "target views" in rn:
        col_map["target views"] = rn.index("target views")
    if "gt from" in rn:
        col_map["gt from"] = rn.index("gt from")

    # Metrics (allow minor whitespace)
    for i, v in enumerate(rn):
        if v in METRICS:
            col_map[v] = i

    # Heuristic: find an extra "label" column that contains a long string with VS / _mc_ / _sampled_
    # Many of these sheets have the label header itself as that long string.
    label_col = None
    for i, v in enumerate(rn):
        if "vs" in v and ("_mc_" in v or "_sampled_" in v or "sampled" in v or "mc" in v):
            label_col = i
            break
    if label_col is not None:
        col_map["__label__"] = label_col

    # sanity
    for k in ["ckpt", "isoval in vox", "context views"]:
        if k not in col_map:
            raise ValueError(f"Missing required column '{k}' in detected header.")

    return col_map


def infer_gt_from_label(label: object) -> Optional[str]:
    if label is None or (isinstance(label, float) and pd.isna(label)):
        return None
    s = norm(label)
    if "sampled" in s or "_sampled_" in s:
        return "sampled"
    if re.search(r"\bmc\b", s) or "_mc_" in s:
        return "mc"
    return None


def parse_table(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (wide_table, tidy_table).

    wide columns:
      ckpt, isoval in vox, context views, [target views], [gt from], metrics...
    tidy columns:
      ckpt, isoval in vox, gt from, context views, metric, value
    """
    hr = pick_header_row(raw)
    header = [raw.iat[hr, c] for c in range(raw.shape[1])]
    col_map = build_column_map(header)

    # Keep all rows below the header (including blank separator rows). We'll
    # treat separator rows as *block boundaries* so we don't carry ckpt/labels
    # across blocks.
    df = raw.iloc[hr + 1 :].copy()
    df.columns = [
        str(header[c]).strip() if header[c] is not None and str(header[c]).strip() != "" else f"col{c}"
        for c in range(raw.shape[1])
    ]

    # Canonical view
    wide = pd.DataFrame()
    wide["ckpt"] = df.iloc[:, col_map["ckpt"]]
    wide["isoval in vox"] = df.iloc[:, col_map["isoval in vox"]]
    wide["context views"] = df.iloc[:, col_map["context views"]]

    if "target views" in col_map:
        wide["target views"] = df.iloc[:, col_map["target views"]]

    for m in METRICS:
        if m in col_map:
            wide[m] = df.iloc[:, col_map[m]]

    # gt from: explicit or inferred
    if "gt from" in col_map:
        wide["gt from"] = df.iloc[:, col_map["gt from"]]
    else:
        wide["gt from"] = None

    # Identify separator rows to prevent carrying ckpt/labels across blocks.
    # A separator row is one where the key numeric columns are empty.
    is_break = wide["context views"].isna() & wide["isoval in vox"].isna()
    for m in METRICS:
        if m in wide.columns:
            is_break &= wide[m].isna()
    wide["__block_id__"] = is_break.cumsum()

    # Infer gt-from from label blocks if present; forward-fill *within* each block only.
    if "__label__" in col_map:
        labels = df.iloc[:, col_map["__label__"]]
        inferred = labels.map(infer_gt_from_label)
        # sometimes the very first block label sits in the header cell itself
        header_gt = infer_gt_from_label(header[col_map["__label__"]])
        if header_gt and len(inferred) > 0:
            inferred.iloc[0] = inferred.iloc[0] or header_gt

        wide["gt from"] = (
            inferred.groupby(wide["__block_id__"]).ffill()
            .combine_first(wide["gt from"].map(lambda x: None if pd.isna(x) else x))
        )

    # Forward-fill ckpt (merged cells) *within* each block
    wide["ckpt"] = wide.groupby("__block_id__")["ckpt"].ffill()

    # Drop separator rows
    wide = wide.dropna(subset=["context views", "isoval in vox"])

    # Coerce numeric types
    wide["context views"] = pd.to_numeric(wide["context views"], errors="coerce")
    wide["isoval in vox"] = pd.to_numeric(wide["isoval in vox"], errors="coerce")
    wide = wide.dropna(subset=["context views", "isoval in vox"])

    # Drop helper
    wide.drop(columns=["__block_id__"], inplace=True, errors="ignore")

    # Normalize strings
    wide["ckpt"] = wide["ckpt"].astype(str).str.strip()
    wide["gt from"] = wide["gt from"].astype(str).str.strip()
    _gt_norm = wide["gt from"].astype(str).str.strip().str.lower()
    wide.loc[_gt_norm.isin(["", "nan", "none", "na"]), "gt from"] = pd.NA

    # If gt-from is missing, we can't assign to an (isoval, gt) tuple => drop
    wide = wide.dropna(subset=["gt from"])

    # Build tidy
    tidy_rows = []
    for m in METRICS:
        if m not in wide.columns:
            continue
        sub = wide[["ckpt", "isoval in vox", "gt from", "context views", m]].copy()
        sub = sub.dropna(subset=[m])
        sub.rename(columns={m: "value"}, inplace=True)
        sub["metric"] = m
        tidy_rows.append(sub)

    tidy = pd.concat(tidy_rows, ignore_index=True) if tidy_rows else pd.DataFrame()
    if not tidy.empty:
        tidy.sort_values(["metric", "isoval in vox", "gt from", "ckpt", "context views"], inplace=True)

    return wide, tidy


def palette_for_keys(keys: List[str]) -> Dict[str, str]:
    """ckpt -> RGB hex (no #), stable palette."""
    cmap = cm.get_cmap("tab10")
    out: Dict[str, str] = {}
    for i, k in enumerate(keys):
        out[k] = to_hex(cmap(i % cmap.N), keep_alpha=False).replace("#", "").upper()
    return out


def add_df_sheet(wb: Workbook, name: str, df: pd.DataFrame, freeze: str = "A2") -> None:
    ws = wb.create_sheet(name)
    ws.freeze_panes = freeze

    for r_idx, row in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
        ws.append(row)
        if r_idx == 1:
            for c in range(1, len(row) + 1):
                ws.cell(row=r_idx, column=c).font = Font(bold=True)
                ws.cell(row=r_idx, column=c).alignment = Alignment(horizontal="center", vertical="center")

    # simple width
    for col in ws.columns:
        letter = col[0].column_letter
        max_len = 0
        for cell in col[: min(2000, len(col))]:
            v = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(v))
        ws.column_dimensions[letter].width = min(max(10, max_len + 2), 45)


def write_chartdata_sheet(
    wb: Workbook, tidy: pd.DataFrame
) -> Tuple[str, Dict[Tuple[str, int, str], Dict[str, Tuple[int, int]]]]:
    """
    Create a hidden ChartData sheet with one block per (metric, isoval, gt) containing:
      col A: context views
      then one column per ckpt with y values aligned to context views

    Returns:
      sheet_name,
      blocks[(metric, isoval, gt)][ckpt] = (col_index_1based, nrows_including_header_for_block)
    """
    ws = wb.create_sheet("ChartData")
    ws.sheet_state = "hidden"

    blocks: Dict[Tuple[str, int, str], Dict[str, Tuple[int, int]]] = {}
    row_cursor = 1

    # enforce dtypes for grouping
    t = tidy.copy()
    t["isoval in vox"] = t["isoval in vox"].astype(int)
    t["gt from"] = t["gt from"].astype(str)

    group_keys = sorted(t.groupby(["metric", "isoval in vox", "gt from"]).groups.keys())

    for (metric, isoval, gt) in group_keys:
        g = t[(t["metric"] == metric) & (t["isoval in vox"] == isoval) & (t["gt from"] == gt)]
        if g.empty:
            continue

        # title row
        ws.cell(
            row=row_cursor,
            column=1,
            value=f"metric={metric} | isoval in vox={isoval} | gt from={gt}",
        ).font = Font(bold=True)
        row_cursor += 1

        piv = g.pivot_table(index="context views", columns="ckpt", values="value", aggfunc="first")
        piv.sort_index(inplace=True)
        ckpts = list(piv.columns)

        # header
        ws.cell(row=row_cursor, column=1, value="context views").font = Font(bold=True)
        for j, ck in enumerate(ckpts, start=2):
            ws.cell(row=row_cursor, column=j, value=str(ck)).font = Font(bold=True)

        start_row = row_cursor
        row_cursor += 1

        # data
        for x_val, row in piv.iterrows():
            ws.cell(row=row_cursor, column=1, value=float(x_val))
            for j, ck in enumerate(ckpts, start=2):
                v = row.get(ck, None)
                if v is not None and not (isinstance(v, float) and pd.isna(v)):
                    ws.cell(row=row_cursor, column=j, value=float(v))
            row_cursor += 1

        nrows = row_cursor - start_row  # includes header of pivot block
        blocks[(metric, int(isoval), str(gt))] = {str(ck): (j, nrows) for j, ck in enumerate(ckpts, start=2)}

        row_cursor += 2

    return ws.title, blocks


def add_charts_sheet(
    wb: Workbook,
    chartdata_sheet: str,
    blocks: Dict[Tuple[str, int, str], Dict[str, Tuple[int, int]]],
    ckpt_colors: Dict[str, str],
) -> None:
    """Add one chart per (metric, isoval, gt) to a Charts sheet."""
    ws = wb.create_sheet("Charts")
    ws.freeze_panes = "A1"
    src = wb[chartdata_sheet]

    groups = sorted(blocks.keys(), key=lambda k: (k[0], k[1], k[2]))

    # locate title rows
    title_to_row: Dict[Tuple[str, int, str], int] = {}
    for r in range(1, src.max_row + 1):
        v = src.cell(row=r, column=1).value
        if not isinstance(v, str):
            continue
        m = re.match(r"metric=(\w+)\s+\|\s+isoval in vox=(\d+)\s+\|\s+gt from=(.*)", v)
        if m:
            metric = m.group(1)
            isoval = int(m.group(2))
            gt = m.group(3)
            title_to_row[(metric, isoval, gt)] = r

    # grid layout
    charts_per_row = 3
    chart_width = 15
    chart_height = 9

    for idx, (metric, isoval, gt) in enumerate(groups):
        title_row = title_to_row.get((metric, isoval, gt))
        if title_row is None:
            continue

        header_row = title_row + 1
        first_data_row = header_row + 1

        # find last data row (stop at blank in col A)
        last_data_row = first_data_row
        while last_data_row <= src.max_row:
            a = src.cell(row=last_data_row, column=1).value
            if a is None or (isinstance(a, str) and a.strip() == ""):
                break
            last_data_row += 1
        last_data_row -= 1
        if last_data_row < first_data_row:
            continue

        xref = Reference(src, min_col=1, min_row=first_data_row, max_row=last_data_row)

        chart = ScatterChart()
        chart.scatterStyle = "lineMarker"
        chart.title = f"{metric} | isoval={isoval} | gt={gt}"
        chart.x_axis.title = "context views"
        chart.y_axis.title = metric
        chart.legend.position = "r"

        ckpts = sorted(blocks[(metric, isoval, gt)].keys())
        for ck in ckpts:
            col_idx, _nrows = blocks[(metric, isoval, gt)][ck]
            yref = Reference(src, min_col=col_idx, min_row=first_data_row, max_row=last_data_row)
            s = Series(yref, xref, title=ck)
            s.smooth = False
            s.marker = Marker(symbol="circle", size=5)

            color = ckpt_colors.get(ck)
            if color:
                s.graphicalProperties.line.solidFill = color
                s.marker.graphicalProperties.solidFill = color
                s.marker.graphicalProperties.line.solidFill = color

            chart.series.append(s)

        # place in grid
        grid_r = idx // charts_per_row
        grid_c = idx % charts_per_row
        anchor_col = 1 + grid_c * 10
        anchor_row = 1 + grid_r * 18
        anchor_cell = ws.cell(row=anchor_row, column=anchor_col).coordinate

        chart.width = chart_width
        chart.height = chart_height
        ws.add_chart(chart, anchor_cell)

    # modest col widths so charts don't overlap oddly
    for c in range(1, 40):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 2.5


def add_charts_sheet_excel(
    wb: Workbook,
    chartdata_sheet: str,
    blocks: Dict[Tuple[str, int, str], Dict[str, Tuple[int, int]]],
    ckpt_colors: Dict[str, str],
) -> None:
    """Add one Excel-native chart per (metric, isoval, gt) to a Charts sheet."""
    ws = wb.create_sheet("Charts")
    ws.freeze_panes = "A1"
    src = wb[chartdata_sheet]

    groups = sorted(blocks.keys(), key=lambda k: (k[0], k[1], k[2]))

    # locate title rows
    title_to_row: Dict[Tuple[str, int, str], int] = {}
    for r in range(1, src.max_row + 1):
        v = src.cell(row=r, column=1).value
        if not isinstance(v, str):
            continue
        m = re.match(r"metric=(\w+)\s+\|\s+isoval in vox=(\d+)\s+\|\s+gt from=(.*)", v)
        if m:
            metric = m.group(1)
            isoval = int(m.group(2))
            gt = m.group(3)
            title_to_row[(metric, isoval, gt)] = r

    charts_per_row = 3
    chart_width = 15
    chart_height = 9

    for idx, (metric, isoval, gt) in enumerate(groups):
        title_row = title_to_row.get((metric, isoval, gt))
        if title_row is None:
            continue

        header_row = title_row + 1
        first_data_row = header_row + 1

        last_data_row = first_data_row
        while last_data_row <= src.max_row:
            a = src.cell(row=last_data_row, column=1).value
            if a is None or (isinstance(a, str) and a.strip() == ""):
                break
            last_data_row += 1
        last_data_row -= 1
        if last_data_row < first_data_row:
            continue

        xref = Reference(src, min_col=1, min_row=first_data_row, max_row=last_data_row)

        chart = ScatterChart()
        chart.scatterStyle = "marker"
        chart.title = f"{metric} | isoval={isoval} | gt={gt}"
        chart.x_axis.title = "context views"
        chart.y_axis.title = metric
        chart.legend.position = "r"

        ckpts = sorted(blocks[(metric, isoval, gt)].keys())
        for ck in ckpts:
            col_idx, _nrows = blocks[(metric, isoval, gt)][ck]
            yref = Reference(src, min_col=col_idx, min_row=first_data_row, max_row=last_data_row)
            s = Series(yref, xref, title=ck)            
            s.smooth = False
            s.marker = Marker(symbol="circle", size=5)

            color = ckpt_colors.get(ck)
            if color:
                s.graphicalProperties.line.solidFill = color
                s.marker.graphicalProperties.solidFill = color
                s.marker.graphicalProperties.line.solidFill = color

            chart.series.append(s)

        grid_r = idx // charts_per_row
        grid_c = idx % charts_per_row
        anchor_col = 1 + grid_c * 10
        anchor_row = 1 + grid_r * 18
        anchor_cell = ws.cell(row=anchor_row, column=anchor_col).coordinate

        chart.width = chart_width
        chart.height = chart_height
        ws.add_chart(chart, anchor_cell)

    for c in range(1, 40):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 2.5


# -------------------------
# Matplotlib images engine
# -------------------------

def _hex_to_mpl_color(hex_rgb_nohash: str) -> str:
    s = hex_rgb_nohash.strip().lstrip("#")
    if len(s) != 6:
        return "#000000"
    return f"#{s}"


def render_matplotlib_chart_png(
    out_path: Path,
    df_group: pd.DataFrame,
    metric: str,
    isoval: int,
    gt: str,
    ckpt_colors: Dict[str, str],
) -> None:
    """
    Render one chart into a PNG file.

    df_group columns expected: ckpt, context views, value
    """
    plt.figure(figsize=(6.4, 4.2), dpi=160)  # nice sharp insert

    # plot one line per ckpt
    for ckpt, g in df_group.groupby("ckpt", sort=True):
        g2 = g.sort_values("context views")
        color = _hex_to_mpl_color(ckpt_colors.get(str(ckpt), "000000"))
        plt.plot(
            g2["context views"].values,
            g2["value"].values,
            marker="o",
            linewidth=1.5,
            markersize=4,
            label=str(ckpt),
            color=color,
        )

    plt.title(f"{metric} | isoval={isoval} | gt={gt}")
    plt.xlabel("context views")
    plt.ylabel(metric)
    plt.grid(True, linewidth=0.5, alpha=0.4)
    plt.legend(fontsize=7, loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def add_charts_sheet_matplotlib(
    wb: Workbook,
    tidy: pd.DataFrame,
    ckpt_colors: Dict[str, str],
    img_path: Path
) -> None:
    """
    Render one image per (metric, isoval, gt) group and insert into a Charts sheet in a grid.
    """
    ws = wb.create_sheet("Charts")
    ws.freeze_panes = "A1"

    t = tidy.copy()
    t["isoval in vox"] = t["isoval in vox"].astype(int)
    t["gt from"] = t["gt from"].astype(str)

    groups = sorted(t.groupby(["metric", "isoval in vox", "gt from"]).groups.keys(), key=lambda k: (k[0], k[1], k[2]))

    # Grid layout parameters (tuned for typical Excel display)
    charts_per_row = 3
    # Cell geometry: set column width and row height so images align cleanly
    # We'll use a block of columns/rows per image slot.
    slot_cols = 10     # columns per slot
    slot_rows = 20     # rows per slot

    for c in range(1, 1 + charts_per_row * slot_cols):
        ws.column_dimensions[ws.cell(row=1, column=c).column_letter].width = 2.5
    # reasonable row heights
    for r in range(1, 1 + ((len(groups) + charts_per_row - 1) // charts_per_row) * slot_rows):
        ws.row_dimensions[r].height = 15

    
    # with tempfile.TemporaryDirectory(prefix="tmp_xlsx_plots_") as td:
    if True:
        td_path = img_path

        for idx, (metric, isoval, gt) in enumerate(groups):
            g = t[(t["metric"] == metric) & (t["isoval in vox"] == isoval) & (t["gt from"] == gt)]
            if g.empty:
                continue

            # Only keep what we need for plotting
            gp = g[["ckpt", "context views", "value"]].copy()
            gp["context views"] = pd.to_numeric(gp["context views"], errors="coerce")
            gp["value"] = pd.to_numeric(gp["value"], errors="coerce")
            gp = gp.dropna(subset=["context views", "value"])

            png_path = td_path / f"plot_{idx:02d}_{metric}_iso{isoval}_gt{gt}.png"
            render_matplotlib_chart_png(png_path, gp, metric, int(isoval), str(gt), ckpt_colors)

            img = XLImage(str(png_path))

            # Anchor cell
            grid_r = idx // charts_per_row
            grid_c = idx % charts_per_row
            anchor_col = 1 + grid_c * slot_cols
            anchor_row = 1 + grid_r * slot_rows
            anchor_cell = ws.cell(row=anchor_row, column=anchor_col).coordinate

            # Resize image a bit to fit nicely into slot. openpyxl uses pixels.
            # These values are a good default; Excel will scale visually with cell sizes.
            img.width = 640
            img.height = 420

            ws.add_image(img, anchor_cell)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_ods", type=Path, help="Path to input .ods")
    ap.add_argument("-o", "--output_xlsx", type=Path, default=Path("summary_with_plots.xlsx"))
    ap.add_argument("--sheet", type=str, default=None, help="Optional: specific sheet name to read from ODS")
    ap.add_argument(
        "--plot_engine",
        type=str,
        default="excel",
        choices=["excel", "matplotlib"],
        help="Plotting backend: 'excel' (native charts) or 'matplotlib' (PNG images inserted into XLSX)",
    )
    args = ap.parse_args()

    if not args.input_ods.exists():
        raise SystemExit(f"Input not found: {args.input_ods}")

    sheet = 0 if args.sheet is None else args.sheet
    raw = pd.read_excel(args.input_ods, engine="odf", header=None, sheet_name=sheet)

    wide, tidy = parse_table(raw)
    if tidy.empty:
        raise SystemExit("No tidy data extracted (check formatting / headers).")

    # verify group count + show tuples discovered
    tuples = (
        wide[["isoval in vox", "gt from"]]
        .drop_duplicates()
        .sort_values(["gt from", "isoval in vox"], kind="mergesort")
    )
    gcount = tidy.groupby(["metric", "isoval in vox", "gt from"]).ngroups
    print(f"Detected (metric, isoval in vox, gt from) groups: {gcount}")
    print("Tuples found (isoval in vox, gt from):")
    for _, r in tuples.iterrows():
        print(f"  - ({int(r['isoval in vox'])}, {r['gt from']})")
    if gcount != 12:
        print("NOTE: If you expected 12 plots, the sheet likely has missing/extra tuples.")

    ckpts = sorted(tidy["ckpt"].astype(str).unique().tolist())
    ckpt_colors = palette_for_keys(ckpts)

    # workbook
    wb = Workbook()
    wb.remove(wb.active)

    # Raw dump (rectangular)
    raw_export = raw.copy()
    raw_export.columns = [f"c{c}" for c in range(raw_export.shape[1])]
    add_df_sheet(wb, "Raw", raw_export)

    add_df_sheet(wb, "Table", wide)
    add_df_sheet(wb, "Tidy", tidy)

    chartdata_sheet, blocks = write_chartdata_sheet(wb, tidy)
    
    if args.plot_engine == "excel":
        add_charts_sheet_excel(wb, chartdata_sheet, blocks, ckpt_colors)
    else:
        add_charts_sheet_matplotlib(wb, tidy, ckpt_colors, img_path=args.output_xlsx.parent)

    wb.save(args.output_xlsx)
    print(f"Wrote: {args.output_xlsx.resolve()}")


if __name__ == "__main__":
    main()
