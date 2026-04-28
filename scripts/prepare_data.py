"""
Data Preparation Utilities
===========================
Helpers for:
  1. Converting raw labeled data into the annotation JSON format
  2. Splitting data into train/val/test splits
  3. Generating synthetic training data (for bootstrapping without labels)
  4. Verifying annotation file integrity
  5. Active learning sheet selector (uncertainty-based)

Annotation JSON format:
  [
    {
      "file": "data/raw/report.xlsx",
      "sheet": "Sheet1",
      "tables": [
        {"row_min": 0, "col_min": 0, "row_max": 9, "col_max": 4}
      ]
    }
  ]
  All indices are 0-based.
"""

import csv
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Annotation helpers
# ---------------------------------------------------------------------------

def create_annotation_entry(
    file_path: str,
    sheet_name: str,
    tables: List[Dict[str, int]],
) -> Dict:
    """Create a single annotation entry."""
    return {
        "file": str(file_path),
        "sheet": sheet_name,
        "tables": tables,
    }


def load_annotations(path: str) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


def save_annotations(annotations: List[Dict], path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(annotations, f, indent=2)
    logger.info(f"Saved {len(annotations)} annotations → {path}")


def validate_annotations(path: str) -> Tuple[int, List[str]]:
    """
    Validate annotation file.
    Returns (num_valid, list_of_errors).
    """
    annotations = load_annotations(path)
    errors = []
    valid = 0

    for i, entry in enumerate(annotations):
        # Check required fields
        for field in ("file", "tables"):
            if field not in entry:
                errors.append(f"[{i}] Missing field: {field}")
                continue

        fp = Path(entry["file"])
        if not fp.exists():
            errors.append(f"[{i}] File not found: {fp}")
        else:
            valid += 1

        for j, tbl in enumerate(entry.get("tables", [])):
            for key in ("row_min", "col_min", "row_max", "col_max"):
                if key not in tbl:
                    errors.append(f"[{i}][table {j}] Missing key: {key}")
            if all(k in tbl for k in ("row_min", "row_max", "col_min", "col_max")):
                if tbl["row_min"] >= tbl["row_max"] or tbl["col_min"] >= tbl["col_max"]:
                    errors.append(f"[{i}][table {j}] Degenerate box: {tbl}")

    if errors:
        logger.warning(f"Annotation validation found {len(errors)} issue(s).")
        for e in errors[:10]:
            logger.warning(f"  {e}")
    else:
        logger.info(f"Annotation file valid: {valid}/{len(annotations)} entries OK")

    return valid, errors


# ---------------------------------------------------------------------------
# Train/val/test split
# ---------------------------------------------------------------------------

def split_annotations(
    annotation_file: str,
    output_dir: str,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_by_num_tables: bool = True,
) -> Dict[str, str]:
    """
    Split annotation file into train/val/test and save each split.

    Returns dict of {split_name: output_path}.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    annotations = load_annotations(annotation_file)
    random.seed(seed)
    random.shuffle(annotations)

    if stratify_by_num_tables:
        # Sort by num_tables to ensure distribution
        annotations.sort(key=lambda x: len(x.get("tables", [])))

    n = len(annotations)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)

    train_ann = annotations[:n_train]
    val_ann   = annotations[n_train:n_train + n_val]
    test_ann  = annotations[n_train + n_val:]

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(annotation_file).stem
    paths = {}
    for split, data in [("train", train_ann), ("val", val_ann), ("test", test_ann)]:
        out_path = str(out_dir / f"{stem}_{split}.json")
        save_annotations(data, out_path)
        paths[split] = out_path
        logger.info(f"  {split}: {len(data)} entries → {out_path}")

    return paths


# ---------------------------------------------------------------------------
# Synthetic data generation (bootstrap without labels)
# ---------------------------------------------------------------------------

def generate_synthetic_annotations(
    output_dir: str,
    num_files: int = 100,
    annotation_output: str = "data/annotations_synthetic.json",
) -> str:
    """
    Generate synthetic xlsx files with known table positions for training.
    Useful for initial model bootstrapping when no labeled data is available.

    Creates files with 1-3 tables per sheet with random sizes and positions.
    """
    try:
        import openpyxl
        from openpyxl.styles import PatternFill, Font, Border, Side, Alignment
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise ImportError("openpyxl required: pip install openpyxl")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    annotations = []

    HEADER_FILLS = ["4472C4", "70AD47", "ED7D31", "FFC000", "5B9BD5"]

    for file_idx in range(num_files):
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Sheet1"

        num_tables = random.randint(1, 3)
        tables = []
        occupied = np.zeros((100, 50), dtype=bool)

        for _ in range(num_tables):
            # Try to place a non-overlapping table
            for attempt in range(20):
                rows = random.randint(5, 25)
                cols = random.randint(3, 12)
                r_start = random.randint(0, 80 - rows)
                c_start = random.randint(0, 40 - cols)
                r_end = r_start + rows - 1
                c_end = c_start + cols - 1

                # Leave 2-cell gap
                r0 = max(0, r_start - 2)
                c0 = max(0, c_start - 2)
                r1 = min(99, r_end + 2)
                c1 = min(49, c_end + 2)

                if not occupied[r0:r1+1, c0:c1+1].any():
                    occupied[r_start:r_end+1, c_start:c_end+1] = True
                    tables.append({
                        "row_min": r_start,
                        "col_min": c_start,
                        "row_max": r_end,
                        "col_max": c_end,
                    })

                    # Write header row
                    fill_color = random.choice(HEADER_FILLS)
                    header_fill = PatternFill("solid", fgColor=fill_color)
                    header_font = Font(bold=True, color="FFFFFF")

                    col_names = [f"Col_{j+1}" for j in range(cols)]
                    for j, cname in enumerate(col_names):
                        cell = ws.cell(row=r_start + 1, column=c_start + j + 1, value=cname)
                        cell.fill  = header_fill
                        cell.font  = header_font

                    # Write data rows
                    data_types = [random.choice(["int", "float", "str", "date"]) for _ in range(cols)]
                    for r in range(1, rows):
                        for j, dtype in enumerate(data_types):
                            cell = ws.cell(row=r_start + r + 1, column=c_start + j + 1)
                            if dtype == "int":
                                cell.value = random.randint(1, 10000)
                            elif dtype == "float":
                                cell.value = round(random.uniform(0.1, 999.9), 2)
                            elif dtype == "date":
                                cell.value = f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}"
                            else:
                                cell.value = f"Item_{random.randint(1, 100)}"
                    break

        fname = output_dir / f"synthetic_{file_idx:04d}.xlsx"
        wb.save(str(fname))

        if tables:
            annotations.append({
                "file": str(fname),
                "sheet": "Sheet1",
                "tables": tables,
            })

        if (file_idx + 1) % 10 == 0:
            logger.info(f"Generated {file_idx + 1}/{num_files} synthetic files")

    save_annotations(annotations, annotation_output)
    logger.info(f"Generated {num_files} synthetic files with {sum(len(a['tables']) for a in annotations)} tables")
    return annotation_output


# ---------------------------------------------------------------------------
# Active learning sheet selector
# ---------------------------------------------------------------------------

def select_uncertain_sheets(
    uncertainty_scores: List[Dict[str, Any]],
    threshold: float = 0.6,
    max_select: int = 100,
) -> List[str]:
    """
    Select sheets for manual labeling based on uncertainty score.

    Args:
        uncertainty_scores: list of {'file': str, 'sheet': str, 'uncertainty': float}
        threshold:          minimum uncertainty to select
        max_select:         maximum sheets to return

    Returns:
        List of 'file::sheet' identifiers sorted by uncertainty (descending).
    """
    candidates = [
        s for s in uncertainty_scores
        if s.get("uncertainty", 0) >= threshold
    ]
    candidates.sort(key=lambda s: s["uncertainty"], reverse=True)
    selected = candidates[:max_select]
    logger.info(f"Selected {len(selected)} uncertain sheets (threshold={threshold})")
    return [f"{s['file']}::{s['sheet']}" for s in selected]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Data preparation utilities")
    subparsers = parser.add_subparsers(dest="command")

    # Split command
    sp = subparsers.add_parser("split", help="Split annotation file into train/val/test")
    sp.add_argument("--input",  required=True, help="Input annotation JSON")
    sp.add_argument("--output", default="data", help="Output directory")
    sp.add_argument("--train",  type=float, default=0.7)
    sp.add_argument("--val",    type=float, default=0.15)
    sp.add_argument("--test",   type=float, default=0.15)

    # Validate command
    vp = subparsers.add_parser("validate", help="Validate annotation file")
    vp.add_argument("--input", required=True)

    # Synthetic command
    synp = subparsers.add_parser("synthetic", help="Generate synthetic training data")
    synp.add_argument("--output-dir",  default="data/synthetic")
    synp.add_argument("--num-files",   type=int, default=100)
    synp.add_argument("--annotation",  default="data/annotations_synthetic.json")

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.command == "split":
        split_annotations(
            args.input, args.output,
            train_ratio=args.train, val_ratio=args.val, test_ratio=args.test,
        )
    elif args.command == "validate":
        valid, errors = validate_annotations(args.input)
        if errors:
            for e in errors:
                print(f"ERROR: {e}")
        print(f"\nValid entries: {valid}")
    elif args.command == "synthetic":
        generate_synthetic_annotations(
            args.output_dir, args.num_files, args.annotation
        )
    else:
        parser.print_help()