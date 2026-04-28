"""
Validation / Evaluation Script
================================
Evaluates a trained SpreadsheetTableDetector on a labeled test set and
reports per-file and aggregate metrics (EoB-0, EoB-2, IoU-50).

Usage:
    python evaluate.py --config configs/config.yaml --checkpoint outputs/checkpoints/best.pt
    python evaluate.py --config configs/config.yaml --checkpoint outputs/checkpoints/best.pt \
                       --annotation data/annotations_test.json --output results/eval.json
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import torch
import yaml

from data.dataset import build_dataloader
from models.detector import build_model
from utils.metrics import compute_metrics, EoBMetric, match_boxes_eob

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("evaluate")


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate(
    cfg: dict,
    checkpoint_path: str,
    annotation_file: str,
    output_path: str = None,
    score_thresh: float = None,
    nms_thresh: float = None,
) -> Dict:
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    data_cfg  = cfg["data"]
    model_cfg = cfg["model"].copy()
    val_cfg   = cfg["validation"]

    # Override thresholds if specified
    if score_thresh is not None:
        model_cfg["score_thresh"] = score_thresh
    if nms_thresh is not None:
        model_cfg["nms_thresh"] = nms_thresh

    # Build model and load checkpoint
    model = build_model(model_cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded checkpoint from {checkpoint_path} (epoch {ckpt.get('epoch', '?')})")
    model.eval()

    # Data
    loader = build_dataloader(
        annotation_file=annotation_file,
        max_rows=data_cfg["max_sheet_rows"],
        max_cols=data_cfg["max_sheet_cols"],
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        augment=False,
    )

    eob_thresh = val_cfg.get("eob_threshold", 2)
    all_pred_boxes: List[List] = []
    all_gt_boxes:   List[List] = []
    all_scores:     List[List] = []
    per_file_results = []

    t0 = time.time()
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(loader):
            images_d = [img.to(device) for img in images]

            try:
                _, results = model(images_d, None)
            except Exception as e:
                logger.error(f"Error at batch {batch_idx}: {e}")
                results = [{"boxes": torch.zeros((0,4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long), "masks": torch.zeros((0,1,1))}]

            for i, (res, tgt) in enumerate(zip(results, targets)):
                pred_b = res["boxes"].cpu().numpy().tolist()
                pred_s = res["scores"].cpu().numpy().tolist() if res["scores"].numel() > 0 else []
                gt_b   = tgt["boxes"].cpu().numpy().tolist()

                all_pred_boxes.append(pred_b)
                all_scores.append(pred_s)
                all_gt_boxes.append(gt_b)

                tp, fp, fn = match_boxes_eob(pred_b, gt_b, eob_thresh)
                per_file_results.append({
                    "file":       tgt.get("file", ""),
                    "sheet":      tgt.get("sheet", ""),
                    "num_gt":     len(gt_b),
                    "num_pred":   len(pred_b),
                    "tp":         tp,
                    "fp":         fp,
                    "fn":         fn,
                    "gt_boxes":   gt_b,
                    "pred_boxes": pred_b,
                    "pred_scores": pred_s,
                })

    elapsed = time.time() - t0
    logger.info(f"Evaluation complete in {elapsed:.1f}s ({elapsed/max(len(loader),1):.2f}s/sheet)")

    # Aggregate metrics
    metrics = compute_metrics(
        all_pred_boxes, all_gt_boxes, all_scores, eob_thresh=eob_thresh
    )

    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    print(f"  Sheets evaluated:    {len(per_file_results)}")
    print(f"  Total GT tables:     {sum(r['num_gt'] for r in per_file_results)}")
    print(f"  Total pred tables:   {sum(r['num_pred'] for r in per_file_results)}")
    print()
    print(f"  EoB-{eob_thresh} Precision:   {metrics['precision_eob']:.4f}")
    print(f"  EoB-{eob_thresh} Recall:      {metrics['recall_eob']:.4f}")
    print(f"  EoB-{eob_thresh} F1:          {metrics['f1_eob']:.4f}")
    print()
    print(f"  EoB-0 Precision:    {metrics['precision_eob0']:.4f}")
    print(f"  EoB-0 Recall:       {metrics['recall_eob0']:.4f}")
    print(f"  EoB-0 F1:           {metrics['f1_eob0']:.4f}")
    print()
    print(f"  IoU50 Precision:    {metrics['precision_iou50']:.4f}")
    print(f"  IoU50 Recall:       {metrics['recall_iou50']:.4f}")
    print(f"  IoU50 F1:           {metrics['f1_iou50']:.4f}")
    print("="*60 + "\n")

    # Save results
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        output = {
            "checkpoint": checkpoint_path,
            "annotation_file": annotation_file,
            "eob_threshold": eob_thresh,
            "aggregate_metrics": metrics,
            "per_file": per_file_results,
        }
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)
        logger.info(f"Results saved → {output_path}")

    return metrics


# ---------------------------------------------------------------------------
# Threshold sweep for optimal score_thresh
# ---------------------------------------------------------------------------

def sweep_thresholds(
    cfg: dict,
    checkpoint_path: str,
    annotation_file: str,
    score_range=(0.1, 0.9, 0.1),
) -> None:
    """Sweep score thresholds and report EoB-2 F1 for each."""
    import numpy as np
    thresholds = np.arange(*score_range)

    print("\nThreshold sweep:")
    print(f"{'score_thresh':>15} | {'Precision':>10} | {'Recall':>10} | {'F1':>10}")
    print("-" * 55)

    for st in thresholds:
        m = evaluate(cfg, checkpoint_path, annotation_file, score_thresh=float(st))
        print(f"{st:>15.2f} | {m['precision_eob']:>10.4f} | {m['recall_eob']:>10.4f} | {m['f1_eob']:>10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate SpreadsheetTableDetector")
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--annotation", default=None, help="Override annotation file")
    parser.add_argument("--output",     default="results/eval.json")
    parser.add_argument("--sweep",      action="store_true", help="Sweep score thresholds")
    parser.add_argument("--score-thresh", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ann = args.annotation or cfg["data"]["annotation_file"].replace(".json", "_test.json")

    if args.sweep:
        sweep_thresholds(cfg, args.checkpoint, ann)
    else:
        evaluate(
            cfg, args.checkpoint, ann,
            output_path=args.output,
            score_thresh=args.score_thresh,
        )