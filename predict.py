"""
Inference Script
================
Run trained SpreadsheetTableDetector on xlsx/xlsm/csv files to detect and
extract all table regions.

Usage:
    # Single file
    python predict.py --checkpoint outputs/checkpoints/best.pt --input report.xlsx

    # Multiple files with JSON output
    python predict.py --checkpoint outputs/checkpoints/best.pt \
                      --input data/raw/*.xlsx \
                      --output results/predictions.json

    # With HTML reports
    python predict.py --checkpoint outputs/checkpoints/best.pt \
                      --input report.xlsx --html --html-dir reports/

    # Pipe-friendly CSV output
    python predict.py --checkpoint outputs/checkpoints/best.pt \
                      --input report.xlsx --format csv
"""

import argparse
import csv
import json
import logging
import sys
import time
from glob import glob
from pathlib import Path
from typing import List, Optional

import torch
import yaml

from models.detector import build_model
from utils.featurizer import load_file, CellFeaturizer, NUM_FEATURE_CHANNELS
from utils.extraction import (
    process_detections,
    SheetDetectionResult,
    to_html_report,
    save_results_json,
    to_ascii,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("predict")

DEFAULT_CONFIG = "configs/config.yaml"


# ---------------------------------------------------------------------------
# Core inference function
# ---------------------------------------------------------------------------

def predict_file(
    file_path: str,
    model: torch.nn.Module,
    device: torch.device,
    max_rows: int = 512,
    max_cols: int = 256,
    score_thresh: float = 0.5,
) -> List[SheetDetectionResult]:
    """
    Run inference on a single file (all sheets).

    Returns:
        List of SheetDetectionResult, one per sheet.
    """
    featurizer = CellFeaturizer()
    results = []

    try:
        sheet_data_list = load_file(file_path)
    except Exception as e:
        logger.error(f"Cannot load {file_path}: {e}")
        return []

    for sd in sheet_data_list:
        H_orig = len(sd["cells"])
        W_orig = max((len(r) for r in sd["cells"]), default=0)

        feat = featurizer.featurize(
            sd["cells"],
            sd.get("row_heights"),
            sd.get("col_widths"),
        )

        # Pad to model's expected input size
        H_pad = min(H_orig, max_rows)
        W_pad = min(W_orig, max_cols)
        feat_pad = torch.zeros(NUM_FEATURE_CHANNELS, max_rows, max_cols)
        feat_pad[:, :H_pad, :W_pad] = torch.from_numpy(
            feat[:H_pad, :W_pad, :]
        ).permute(2, 0, 1)

        with torch.no_grad():
            _, preds = model([feat_pad.to(device)])

        pred = preds[0] if preds else {}
        boxes  = pred.get("boxes",  torch.zeros((0, 4))).cpu().numpy().tolist()
        scores = pred.get("scores", torch.zeros(0)).cpu().numpy().tolist()
        masks  = pred.get("masks",  None)

        # Convert model mask tensors to numpy
        seg_masks = None
        if masks is not None and masks.numel() > 0:
            seg_masks = [masks[i].cpu().numpy()[:H_orig, :W_orig]
                         for i in range(len(masks))]

        result = process_detections(
            boxes=boxes,
            scores=scores,
            seg_masks=seg_masks,
            cells_2d=sd["cells"],
            sheet_name=sd["name"],
            file_path=file_path,
            score_thresh=score_thresh,
        )
        results.append(result)

        logger.info(
            f"{file_path}::{sd['name']} — "
            f"{len(result.tables)} table(s) detected"
        )
        print(to_ascii(result))

    return results


def predict_files(
    file_paths: List[str],
    model: torch.nn.Module,
    device: torch.device,
    max_rows: int = 512,
    max_cols: int = 256,
    score_thresh: float = 0.5,
) -> List[SheetDetectionResult]:
    all_results = []
    for fp in file_paths:
        logger.info(f"Processing: {fp}")
        all_results.extend(predict_file(fp, model, device, max_rows, max_cols, score_thresh))
    return all_results


# ---------------------------------------------------------------------------
# Output formatters
# ---------------------------------------------------------------------------

def results_to_csv_rows(results: List[SheetDetectionResult]) -> List[dict]:
    rows = []
    for r in results:
        for t in r.tables:
            rows.append({
                "file": r.file,
                "sheet": r.sheet,
                "table_index": r.tables.index(t) + 1,
                "row_min": t.row_min,
                "col_min": t.col_min,
                "row_max": t.row_max,
                "col_max": t.col_max,
                "cell_range": t.cell_range,
                "num_rows": t.num_rows,
                "num_cols": t.num_cols,
                "score": round(t.score, 4),
            })
    return rows


def write_csv_output(results: List[SheetDetectionResult], output_path: str):
    rows = results_to_csv_rows(results)
    if not rows:
        logger.warning("No tables detected — CSV output will be empty.")
        return
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    logger.info(f"CSV results saved → {output_path}")


def write_html_reports(results: List[SheetDetectionResult], html_dir: str):
    Path(html_dir).mkdir(parents=True, exist_ok=True)
    for r in results:
        safe_name = Path(r.file).stem + "_" + r.sheet.replace("/", "_") + ".html"
        out = Path(html_dir) / safe_name
        out.write_text(to_html_report(r), encoding="utf-8")
        logger.info(f"HTML report → {out}")


def write_extracted_tables(results: List[SheetDetectionResult], out_dir: str):
    """Export each extracted table as a separate CSV file."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for r in results:
        for i, t in enumerate(r.tables):
            if not t.content:
                continue
            fname = (
                Path(r.file).stem + "_" +
                r.sheet.replace("/", "_") + f"_table{i+1}.csv"
            )
            out_path = Path(out_dir) / fname
            with open(out_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerows(t.content)
            logger.info(f"Table {i+1} → {out_path}")


# ---------------------------------------------------------------------------
# Model loader
# ---------------------------------------------------------------------------

def load_model(cfg: dict, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model = build_model(cfg["model"])
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    logger.info(f"Model loaded from {checkpoint_path}")
    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpreadsheetTableDetector — Inference")
    parser.add_argument("--config",      default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--input",       nargs="+", required=True,
                        help="One or more input files (supports glob patterns)")
    parser.add_argument("--output",      default=None, help="Output JSON path")
    parser.add_argument("--format",      choices=["json", "csv"], default="json")
    parser.add_argument("--html",        action="store_true", help="Generate HTML reports")
    parser.add_argument("--html-dir",    default="reports", help="Directory for HTML reports")
    parser.add_argument("--extract-csv", action="store_true",
                        help="Export each detected table as a CSV file")
    parser.add_argument("--extract-dir", default="extracted_tables")
    parser.add_argument("--score-thresh", type=float, default=None)
    parser.add_argument("--device",      default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    dev_name = args.device or cfg.get("device", "cuda")
    device = torch.device(dev_name if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model = load_model(cfg, args.checkpoint, device)

    score_thresh = args.score_thresh or cfg["validation"].get("score_threshold", 0.5)

    # Expand globs
    file_paths = []
    for pattern in args.input:
        expanded = glob(pattern)
        if expanded:
            file_paths.extend(expanded)
        else:
            file_paths.append(pattern)   # literal path, let predict_file error nicely

    file_paths = list(set(file_paths))
    logger.info(f"Processing {len(file_paths)} file(s)")

    t0 = time.time()
    results = predict_files(
        file_paths, model, device,
        max_rows=cfg["data"]["max_sheet_rows"],
        max_cols=cfg["data"]["max_sheet_cols"],
        score_thresh=score_thresh,
    )
    elapsed = time.time() - t0

    total_tables = sum(len(r.tables) for r in results)
    logger.info(
        f"Done: {len(results)} sheet(s) processed in {elapsed:.1f}s, "
        f"{total_tables} table(s) detected."
    )

    # Output
    if args.output:
        if args.format == "json":
            save_results_json(results, args.output)
        else:
            write_csv_output(results, args.output)

    if args.html:
        write_html_reports(results, args.html_dir)

    if args.extract_csv:
        write_extracted_tables(results, args.extract_dir)

    # Print summary to stdout
    print("\n" + "="*50)
    print("DETECTION SUMMARY")
    print("="*50)
    for r in results:
        print(f"  {r.file}::{r.sheet} → {len(r.tables)} table(s)")
        for i, t in enumerate(r.tables):
            print(f"    [{i+1}] {t.cell_range}  score={t.score:.3f}  "
                  f"({t.num_rows}r × {t.num_cols}c)")
    print("="*50)