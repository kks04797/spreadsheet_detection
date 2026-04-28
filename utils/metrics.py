"""
Metrics Module
==============
Implements the Error-of-Boundary (EoB) metric from TableSense and standard
IoU-based precision/recall for evaluation.

EoB metric:
  EoB = max(|row_top_pred - row_top_gt|, |row_bottom_pred - row_bottom_gt|,
             |col_left_pred - col_left_gt|, |col_right_pred - col_right_gt|)
  A detection is correct if EoB ≤ threshold (typically 0 or 2).

Box format:
  All boxes are (x1, y1, x2, y2) = (col_min, row_min, col_max, row_max)
  in cell-coordinate space.
"""

import logging
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EoB computation
# ---------------------------------------------------------------------------

def compute_eob(pred_box: List[float], gt_box: List[float]) -> float:
    """
    Compute Error of Boundary between a predicted and GT bounding box.
    Box format: [x1, y1, x2, y2] = [col_min, row_min, col_max, row_max]
    """
    return max(
        abs(pred_box[0] - gt_box[0]),   # col_left
        abs(pred_box[1] - gt_box[1]),   # row_top
        abs(pred_box[2] - gt_box[2]),   # col_right
        abs(pred_box[3] - gt_box[3]),   # row_bottom
    )


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two boxes [x1,y1,x2,y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter   = inter_w * inter_h

    a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union  = a_area + b_area - inter

    return inter / (union + 1e-6)


# ---------------------------------------------------------------------------
# Per-sheet matching
# ---------------------------------------------------------------------------

def match_boxes_eob(
    pred_boxes: List[List[float]],
    gt_boxes: List[List[float]],
    eob_thresh: float = 2.0,
) -> Tuple[int, int, int]:
    """
    Match predicted boxes to GT boxes using EoB metric (greedy, highest-score first).
    Returns (tp, fp, fn).
    """
    if not gt_boxes:
        return 0, len(pred_boxes), 0
    if not pred_boxes:
        return 0, 0, len(gt_boxes)

    matched_gt = set()
    tp = 0

    for pred in pred_boxes:
        best_eob = float("inf")
        best_gt_idx = -1
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            eob = compute_eob(pred, gt)
            if eob < best_eob:
                best_eob = eob
                best_gt_idx = j

        if best_eob <= eob_thresh and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


def match_boxes_iou(
    pred_boxes: List[List[float]],
    gt_boxes: List[List[float]],
    iou_thresh: float = 0.5,
) -> Tuple[int, int, int]:
    """Match using IoU threshold. Returns (tp, fp, fn)."""
    if not gt_boxes:
        return 0, len(pred_boxes), 0
    if not pred_boxes:
        return 0, 0, len(gt_boxes)

    matched_gt = set()
    tp = 0

    for pred in pred_boxes:
        best_iou = 0.0
        best_gt_idx = -1
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = compute_iou(pred, gt)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = j

        if best_iou >= iou_thresh and best_gt_idx >= 0:
            tp += 1
            matched_gt.add(best_gt_idx)

    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


# ---------------------------------------------------------------------------
# Dataset-level metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    all_pred_boxes: List[List[List[float]]],
    all_gt_boxes: List[List[List[float]]],
    all_scores: List[List[float]],
    eob_thresh: float = 2.0,
    iou_thresh: float = 0.5,
) -> Dict[str, float]:
    """
    Compute precision, recall, F1 for both EoB and IoU metrics
    over the entire validation/test set.

    Args:
        all_pred_boxes: list (one per sheet) of predicted box lists
        all_gt_boxes:   list (one per sheet) of GT box lists
        all_scores:     list (one per sheet) of confidence scores
        eob_thresh:     EoB threshold for correct detection (default 2)
        iou_thresh:     IoU threshold (default 0.5)

    Returns:
        dict of metric scalars
    """
    total_tp_eob = total_fp_eob = total_fn_eob = 0
    total_tp_iou = total_fp_iou = total_fn_iou = 0
    exact_tp = exact_fp = exact_fn = 0

    for pred_boxes, gt_boxes in zip(all_pred_boxes, all_gt_boxes):
        tp_e, fp_e, fn_e = match_boxes_eob(pred_boxes, gt_boxes, eob_thresh)
        tp_i, fp_i, fn_i = match_boxes_iou(pred_boxes, gt_boxes, iou_thresh)
        tp_x, fp_x, fn_x = match_boxes_eob(pred_boxes, gt_boxes, eob_thresh=0)

        total_tp_eob += tp_e; total_fp_eob += fp_e; total_fn_eob += fn_e
        total_tp_iou += tp_i; total_fp_iou += fp_i; total_fn_iou += fn_i
        exact_tp     += tp_x; exact_fp     += fp_x; exact_fn     += fn_x

    def _prf(tp, fp, fn):
        p = tp / (tp + fp + 1e-9)
        r = tp / (tp + fn + 1e-9)
        f = 2 * p * r / (p + r + 1e-9)
        return p, r, f

    p_eob, r_eob, f_eob = _prf(total_tp_eob, total_fp_eob, total_fn_eob)
    p_iou, r_iou, f_iou = _prf(total_tp_iou, total_fp_iou, total_fn_iou)
    p_x,   r_x,   f_x   = _prf(exact_tp,     exact_fp,     exact_fn)

    return {
        f"precision_eob{int(eob_thresh)}": p_eob,
        f"recall_eob{int(eob_thresh)}":    r_eob,
        f"f1_eob{int(eob_thresh)}":        f_eob,
        "precision_eob":  p_eob,
        "recall_eob":     r_eob,
        "f1_eob":         f_eob,
        "precision_eob0": p_x,
        "recall_eob0":    r_x,
        "f1_eob0":        f_x,
        "precision_iou50": p_iou,
        "recall_iou50":    r_iou,
        "f1_iou50":        f_iou,
        "tp_eob": total_tp_eob,
        "fp_eob": total_fp_eob,
        "fn_eob": total_fn_eob,
    }


# ---------------------------------------------------------------------------
# EoB metric class (stateful accumulator for use inside training loop)
# ---------------------------------------------------------------------------

class EoBMetric:
    def __init__(self, eob_thresh: float = 2.0):
        self.eob_thresh = eob_thresh
        self.reset()

    def reset(self):
        self.tp = self.fp = self.fn = 0

    def update(
        self,
        pred_boxes: List[List[float]],
        gt_boxes: List[List[float]],
    ):
        tp, fp, fn = match_boxes_eob(pred_boxes, gt_boxes, self.eob_thresh)
        self.tp += tp
        self.fp += fp
        self.fn += fn

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp + 1e-9)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn + 1e-9)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r + 1e-9)

    def summary(self) -> Dict[str, float]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
        }