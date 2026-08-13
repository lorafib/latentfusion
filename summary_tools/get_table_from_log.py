#!/usr/bin/env python3
"""Extract matching metric tables from a log file and write them to CSV."""

import argparse
import csv
import math
from pathlib import Path
from typing import List, Optional, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract metric rows following a label from a log file.",
    )
    parser.add_argument("--input", required=True, help="Path to the input log file.")
    parser.add_argument("--output", required=True, help="Path to the output CSV file.")
    parser.add_argument(
        "--label",
        required=True,
        help="Exact label line to search for in the input log.",
    )
    return parser.parse_args()


def _parse_list(line: str) -> List[object]:
    # Logs may contain bare nan/inf tokens, which are valid here but rejected by ast.literal_eval.
    value = eval(
        line.strip(),
        {"__builtins__": {}},
        {"nan": float("nan"), "inf": float("inf"), "Infinity": float("inf")},
    )
    if not isinstance(value, list):
        raise ValueError(f"Expected a list literal, got: {line.strip()!r}")
    return value


def extract_rows(input_path: Path, label: str) -> Tuple[List[str], List[List[object]]]:
    header = None  # type: Optional[List[str]]
    rows = []  # type: List[List[object]]

    with input_path.open("r", encoding="utf-8") as handle:
        lines = iter(handle)
        for line in lines:
            if line.rstrip("\n") != label:
                continue

            try:
                current_header = _parse_list(next(lines))
                current_row = _parse_list(next(lines))
            except StopIteration as exc:
                raise ValueError(f"Incomplete table entry after label {label!r}.") from exc

            if header is None:
                header = [str(column) for column in current_header]
            elif current_header != header:
                raise ValueError("Encountered inconsistent headers for the same label.")

            if len(current_row) != len(header):
                raise ValueError("Row length does not match header length.")

            rows.append(current_row)

    if header is None:
        raise ValueError(f"Label {label!r} was not found in {input_path}.")

    return header, rows


def append_average_row(header: List[str], rows: List[List[object]]) -> List[List[object]]:
    valid_rows = []
    for row in rows:
        has_nan = False
        for value in row[1:]:
            if isinstance(value, float) and math.isnan(value):
                has_nan = True
                break
        if not has_nan:
            valid_rows.append(row)

    average_row = ["average"]

    for column_index in range(1, len(header)):
        values = []
        for row in valid_rows:
            value = row[column_index]
            if isinstance(value, (int, float)) and not math.isnan(value):
                values.append(float(value))

        average_row.append(sum(values) / len(values) if values else float("nan"))

    return rows + [average_row]


def write_csv(output_path: Path, header: List[str], rows: List[List[object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    header, rows = extract_rows(Path(args.input), args.label)
    write_csv(Path(args.output), header, append_average_row(header, rows))


if __name__ == "__main__":
    main()
