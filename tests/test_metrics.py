"""
Tests for utils/metrics.py
"""

import pytest
from utils.metrics import (
    compute_eob,
    compute_iou,
    match_boxes_eob,
    match_boxes_iou,
    compute_metrics,
    EoBMetric,
)


# ---------------------------------------------------------------------------
# compute_eob
# ---------------------------------------------------------------------------

class TestComputeEoB:
    def test_exact_match(self):
        box = [0.0, 0.0, 10.0, 5.0]
        assert compute_eob(box, box) == 0.0

    def test_one_cell_off(self):
        pred = [0.0, 0.0, 10.0, 5.0]
        gt   = [0.0, 0.0, 10.0, 6.0]   # bottom row off by 1
        assert compute_eob(pred, gt) == 1.0

    def test_takes_max_deviation(self):
        pred = [1.0, 2.0, 10.0, 5.0]
        gt   = [0.0, 0.0, 10.0, 5.0]   # col_left off by 1, row_top off by 2
        assert compute_eob(pred, gt) == 2.0

    def test_symmetric(self):
        a = [0.0, 0.0, 5.0, 5.0]
        b = [1.0, 1.0, 6.0, 6.0]
        assert compute_eob(a, b) == compute_eob(b, a)


# ---------------------------------------------------------------------------
# compute_iou
# ---------------------------------------------------------------------------

class TestComputeIoU:
    def test_perfect_overlap(self):
        box = [0.0, 0.0, 10.0, 10.0]
        assert compute_iou(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = [0.0, 0.0, 5.0, 5.0]
        b = [10.0, 10.0, 15.0, 15.0]
        assert compute_iou(a, b) == pytest.approx(0.0)

    def test_half_overlap(self):
        a = [0.0, 0.0, 4.0, 2.0]   # 8 area
        b = [2.0, 0.0, 6.0, 2.0]   # 8 area, 4 overlap, 12 union
        assert compute_iou(a, b) == pytest.approx(4.0 / 12.0, abs=1e-4)

    def test_symmetric(self):
        a = [1.0, 1.0, 5.0, 5.0]
        b = [3.0, 3.0, 7.0, 7.0]
        assert compute_iou(a, b) == pytest.approx(compute_iou(b, a))

    def test_contained_box(self):
        outer = [0.0, 0.0, 10.0, 10.0]
        inner = [2.0, 2.0, 8.0, 8.0]
        iou = compute_iou(inner, outer)
        # inner area=36, outer=100, inter=36, union=100
        assert iou == pytest.approx(36.0 / 100.0, abs=1e-4)


# ---------------------------------------------------------------------------
# match_boxes_eob
# ---------------------------------------------------------------------------

class TestMatchBoxesEoB:
    def test_perfect_1to1(self):
        pred = [[0.0, 0.0, 10.0, 5.0]]
        gt   = [[0.0, 0.0, 10.0, 5.0]]
        tp, fp, fn = match_boxes_eob(pred, gt, eob_thresh=2)
        assert (tp, fp, fn) == (1, 0, 0)

    def test_within_threshold(self):
        pred = [[0.0, 0.0, 10.0, 7.0]]   # bottom off by 2
        gt   = [[0.0, 0.0, 10.0, 5.0]]
        tp, fp, fn = match_boxes_eob(pred, gt, eob_thresh=2)
        assert tp == 1

    def test_exceeds_threshold(self):
        pred = [[0.0, 0.0, 10.0, 9.0]]   # bottom off by 4
        gt   = [[0.0, 0.0, 10.0, 5.0]]
        tp, fp, fn = match_boxes_eob(pred, gt, eob_thresh=2)
        assert (tp, fp, fn) == (0, 1, 1)

    def test_empty_pred(self):
        gt = [[0.0, 0.0, 10.0, 5.0]]
        tp, fp, fn = match_boxes_eob([], gt)
        assert (tp, fp, fn) == (0, 0, 1)

    def test_empty_gt(self):
        pred = [[0.0, 0.0, 10.0, 5.0]]
        tp, fp, fn = match_boxes_eob(pred, [])
        assert (tp, fp, fn) == (0, 1, 0)

    def test_both_empty(self):
        tp, fp, fn = match_boxes_eob([], [])
        assert (tp, fp, fn) == (0, 0, 0)

    def test_multiple_tables(self):
        pred = [
            [0.0, 0.0, 5.0, 5.0],
            [10.0, 0.0, 15.0, 5.0],
        ]
        gt = [
            [0.0, 0.0, 5.0, 5.0],   # matches pred[0]
            [10.0, 0.0, 15.0, 5.0], # matches pred[1]
        ]
        tp, fp, fn = match_boxes_eob(pred, gt, eob_thresh=0)
        assert (tp, fp, fn) == (2, 0, 0)

    def test_no_double_counting(self):
        """One GT box should not be matched to two predictions."""
        pred = [
            [0.0, 0.0, 5.0, 5.0],
            [0.0, 0.0, 5.0, 5.0],  # duplicate
        ]
        gt = [[0.0, 0.0, 5.0, 5.0]]
        tp, fp, fn = match_boxes_eob(pred, gt, eob_thresh=0)
        assert tp == 1
        assert fp == 1
        assert fn == 0


# ---------------------------------------------------------------------------
# match_boxes_iou
# ---------------------------------------------------------------------------

class TestMatchBoxesIoU:
    def test_high_iou_matches(self):
        pred = [[0.0, 0.0, 10.0, 10.0]]
        gt   = [[0.5, 0.5, 10.5, 10.5]]
        tp, fp, fn = match_boxes_iou(pred, gt, iou_thresh=0.5)
        assert tp == 1

    def test_low_iou_no_match(self):
        pred = [[0.0, 0.0, 2.0, 2.0]]
        gt   = [[5.0, 5.0, 10.0, 10.0]]
        tp, fp, fn = match_boxes_iou(pred, gt, iou_thresh=0.5)
        assert (tp, fp, fn) == (0, 1, 1)


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def _run(self, pred_list, gt_list, scores_list=None, eob_thresh=2):
        if scores_list is None:
            scores_list = [[0.9] * len(p) for p in pred_list]
        return compute_metrics(pred_list, gt_list, scores_list, eob_thresh=eob_thresh)

    def test_perfect_precision_recall(self):
        pred = [[[0.0, 0.0, 5.0, 5.0]]]
        gt   = [[[0.0, 0.0, 5.0, 5.0]]]
        m = self._run(pred, gt)
        assert m["precision_eob"] == pytest.approx(1.0)
        assert m["recall_eob"]    == pytest.approx(1.0)
        assert m["f1_eob"]        == pytest.approx(1.0)

    def test_all_false_positives(self):
        # 1 pred, 0 GT → 0 TP, 1 FP, 0 FN
        # precision = 0/(0+1) = 0.0,  recall = 0/(0+0) ≈ 0.0 (no GT means trivially 0)
        pred = [[[0.0, 0.0, 5.0, 5.0]]]
        gt   = [[]]
        m = self._run(pred, gt)
        assert m["precision_eob"] == pytest.approx(0.0, abs=1e-6)
        assert m["recall_eob"]    == pytest.approx(0.0, abs=1e-6)

    def test_all_false_negatives(self):
        pred = [[]]
        gt   = [[[0.0, 0.0, 5.0, 5.0]]]
        m = self._run(pred, gt)
        assert m["recall_eob"] == pytest.approx(0.0, abs=1e-6)

    def test_metric_keys_present(self):
        m = self._run([[]], [[]])
        required = [
            "precision_eob", "recall_eob", "f1_eob",
            "precision_eob0", "recall_eob0", "f1_eob0",
            "precision_iou50", "recall_iou50", "f1_iou50",
        ]
        for k in required:
            assert k in m, f"Missing metric key: {k}"

    def test_multiple_sheets(self):
        pred = [
            [[0.0, 0.0, 5.0, 5.0]],
            [[10.0, 0.0, 15.0, 5.0]],
        ]
        gt = [
            [[0.0, 0.0, 5.0, 5.0]],
            [[10.0, 0.0, 15.0, 5.0]],
        ]
        m = self._run(pred, gt)
        assert m["precision_eob"] == pytest.approx(1.0)
        assert m["recall_eob"]    == pytest.approx(1.0)

    def test_eob0_stricter_than_eob2(self):
        # Box off by 1 cell — passes EoB-2 but not EoB-0
        pred = [[[0.0, 0.0, 5.0, 6.0]]]
        gt   = [[[0.0, 0.0, 5.0, 5.0]]]
        m = self._run(pred, gt, eob_thresh=2)
        assert m["recall_eob"]  == pytest.approx(1.0)   # within EoB-2
        assert m["recall_eob0"] == pytest.approx(0.0)   # fails EoB-0


# ---------------------------------------------------------------------------
# EoBMetric accumulator
# ---------------------------------------------------------------------------

class TestEoBMetric:
    def test_accumulates_correctly(self):
        metric = EoBMetric(eob_thresh=2)
        metric.update([[0.0, 0.0, 5.0, 5.0]], [[0.0, 0.0, 5.0, 5.0]])
        metric.update([[10.0, 0.0, 15.0, 5.0]], [[10.0, 0.0, 15.0, 5.0]])
        assert metric.precision == pytest.approx(1.0)
        assert metric.recall    == pytest.approx(1.0)
        assert metric.tp == 2
        assert metric.fp == 0
        assert metric.fn == 0

    def test_reset(self):
        metric = EoBMetric()
        metric.update([[0.0, 0.0, 5.0, 5.0]], [[0.0, 0.0, 5.0, 5.0]])
        metric.reset()
        assert metric.tp == 0
        assert metric.fp == 0
        assert metric.fn == 0

    def test_f1_harmonic_mean(self):
        metric = EoBMetric(eob_thresh=2)
        # 1 TP, 1 FP, 0 FN → P=0.5, R=1.0, F1=0.667
        metric.update(
            [[0.0, 0.0, 5.0, 5.0], [20.0, 0.0, 25.0, 5.0]],
            [[0.0, 0.0, 5.0, 5.0]],
        )
        assert metric.precision == pytest.approx(0.5, abs=1e-4)
        assert metric.recall    == pytest.approx(1.0, abs=1e-4)
        assert metric.f1        == pytest.approx(2/3, abs=1e-4)

    def test_summary_keys(self):
        metric = EoBMetric()
        s = metric.summary()
        assert set(s.keys()) >= {"precision", "recall", "f1", "tp", "fp", "fn"}