"""
Tests for utils/extraction.py
"""

import numpy as np
import pytest

from utils.extraction import (
    DetectedTable,
    SheetDetectionResult,
    boxes_to_masks,
    combine_masks,
    compute_uncertainty_scores,
    extract_table_content,
    process_detections,
    to_ascii,
)
from utils.featurizer import CellInfo


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_cell(value=""):
    ci = CellInfo()
    ci.value = value
    return ci


def make_grid(rows, cols, fill=""):
    return [[make_cell(fill) for _ in range(cols)] for _ in range(rows)]


def make_data_grid(rows, cols):
    """Grid with actual content for testing."""
    grid = []
    for r in range(rows):
        row = []
        for c in range(cols):
            ci = CellInfo()
            ci.value = f"R{r}C{c}"
            row.append(ci)
        grid.append(row)
    return grid


# ---------------------------------------------------------------------------
# DetectedTable
# ---------------------------------------------------------------------------

class TestDetectedTable:
    def test_num_rows_cols(self):
        t = DetectedTable(row_min=2, col_min=1, row_max=7, col_max=5, score=0.9)
        assert t.num_rows == 6
        assert t.num_cols == 5

    def test_cell_range_format(self):
        t = DetectedTable(row_min=0, col_min=0, row_max=4, col_max=3, score=0.8)
        assert t.cell_range == "R1C1:R5C4"

    def test_to_dict_no_mask(self):
        t = DetectedTable(row_min=0, col_min=0, row_max=4, col_max=3, score=0.8)
        d = t.to_dict()
        assert "mask" not in d
        assert "cell_range" in d
        assert d["score"] == 0.8


# ---------------------------------------------------------------------------
# boxes_to_masks
# ---------------------------------------------------------------------------

class TestBoxesToMasks:
    def test_basic_mask(self):
        # Box covering rows 1-3, cols 1-2 (1-indexed in x2/y2 convention)
        boxes = [[1.0, 1.0, 3.0, 4.0]]  # x1=1,y1=1,x2=3,y2=4 → cols 1-2, rows 1-3
        masks = boxes_to_masks(boxes, sheet_rows=10, sheet_cols=10)
        assert len(masks) == 1
        mask = masks[0]
        assert mask.shape == (10, 10)
        assert mask[1, 1] == True
        assert mask[3, 2] == True
        assert mask[0, 0] == False

    def test_full_sheet_mask(self):
        boxes = [[0.0, 0.0, 5.0, 5.0]]
        masks = boxes_to_masks(boxes, 5, 5)
        assert masks[0].all()

    def test_clamps_to_bounds(self):
        # Box larger than sheet
        boxes = [[-5.0, -5.0, 100.0, 100.0]]
        masks = boxes_to_masks(boxes, sheet_rows=10, sheet_cols=10)
        assert masks[0].shape == (10, 10)

    def test_multiple_boxes(self):
        boxes = [
            [0.0, 0.0, 3.0, 3.0],
            [5.0, 5.0, 8.0, 8.0],
        ]
        masks = boxes_to_masks(boxes, 10, 10)
        assert len(masks) == 2
        assert masks[0][0, 0] == True
        assert masks[1][5, 5] == True
        assert masks[0][5, 5] == False

    def test_empty_boxes(self):
        masks = boxes_to_masks([], 10, 10)
        assert masks == []


# ---------------------------------------------------------------------------
# combine_masks
# ---------------------------------------------------------------------------

class TestCombineMasks:
    def test_labels_start_at_1(self):
        m1 = np.zeros((5, 5), dtype=bool)
        m1[0:2, 0:2] = True
        m2 = np.zeros((5, 5), dtype=bool)
        m2[3:5, 3:5] = True
        combined = combine_masks([m1, m2])
        assert combined[0, 0] == 1
        assert combined[3, 3] == 2
        assert combined[2, 2] == 0

    def test_empty_masks(self):
        combined = combine_masks([])
        assert combined.size == 0


# ---------------------------------------------------------------------------
# compute_uncertainty_scores
# ---------------------------------------------------------------------------

class TestComputeUncertaintyScores:
    def test_keys_present(self):
        scores = compute_uncertainty_scores([], [], None, 10, 10)
        required = [
            "cls_uncertainty", "seg_det_mismatch", "table_sparsity",
            "overlap_indicator", "boundary_mismatch", "outside_coverage",
            "uncertainty",
        ]
        for k in required:
            assert k in scores, f"Missing key: {k}"

    def test_high_confidence_low_cls_uncertainty(self):
        scores = compute_uncertainty_scores(
            [[0, 0, 5, 5]], [0.99], None, 10, 10
        )
        assert scores["cls_uncertainty"] < 0.05

    def test_no_predictions_uncertainty(self):
        scores = compute_uncertainty_scores([], [], None, 10, 10)
        assert scores["cls_uncertainty"] == pytest.approx(1.0)

    def test_overlap_detected(self):
        # Two overlapping boxes
        boxes  = [[0, 0, 5, 5], [3, 3, 8, 8]]
        scores_ = [0.8, 0.7]
        result = compute_uncertainty_scores(boxes, scores_, None, 10, 10)
        assert result["overlap_indicator"] == 1.0

    def test_no_overlap(self):
        boxes  = [[0, 0, 4, 4], [5, 5, 9, 9]]
        scores_ = [0.8, 0.8]
        result = compute_uncertainty_scores(boxes, scores_, None, 10, 10)
        assert result["overlap_indicator"] == 0.0

    def test_uncertainty_is_l2_norm(self):
        result = compute_uncertainty_scores([], [], None, 5, 5)
        measures = [
            result["cls_uncertainty"],
            result["seg_det_mismatch"],
            result["table_sparsity"],
            result["overlap_indicator"],
            result["boundary_mismatch"],
            result["outside_coverage"],
        ]
        expected = float(np.linalg.norm(measures))
        assert result["uncertainty"] == pytest.approx(expected, abs=1e-6)


# ---------------------------------------------------------------------------
# extract_table_content
# ---------------------------------------------------------------------------

class TestExtractTableContent:
    def test_basic_extraction(self):
        grid = make_data_grid(5, 5)
        t = DetectedTable(row_min=1, col_min=1, row_max=3, col_max=3, score=0.9)
        content = extract_table_content(grid, t)
        assert len(content) == 3       # rows 1,2,3
        assert len(content[0]) == 3    # cols 1,2,3
        assert content[0][0] == "R1C1"

    def test_single_cell(self):
        grid = make_data_grid(3, 3)
        t = DetectedTable(row_min=1, col_min=1, row_max=1, col_max=1, score=0.9)
        content = extract_table_content(grid, t)
        assert content == [["R1C1"]]

    def test_out_of_bounds_graceful(self):
        grid = make_data_grid(3, 3)
        t = DetectedTable(row_min=0, col_min=0, row_max=10, col_max=10, score=0.5)
        content = extract_table_content(grid, t)
        # Should return what it can, filling missing with ""
        assert isinstance(content, list)


# ---------------------------------------------------------------------------
# process_detections
# ---------------------------------------------------------------------------

class TestProcessDetections:
    def test_returns_correct_type(self):
        cells = make_data_grid(10, 10)
        result = process_detections(
            boxes=[[1.0, 1.0, 5.0, 5.0]],
            scores=[0.9],
            seg_masks=None,
            cells_2d=cells,
            sheet_name="Sheet1",
            file_path="test.xlsx",
        )
        assert isinstance(result, SheetDetectionResult)

    def test_filters_below_threshold(self):
        cells = make_data_grid(10, 10)
        result = process_detections(
            boxes=[[1.0, 1.0, 5.0, 5.0], [6.0, 6.0, 9.0, 9.0]],
            scores=[0.9, 0.1],   # second below default 0.5 threshold
            seg_masks=None,
            cells_2d=cells,
            sheet_name="Sheet1",
            file_path="test.xlsx",
            score_thresh=0.5,
        )
        assert len(result.tables) == 1
        assert result.tables[0].score == pytest.approx(0.9)

    def test_tables_sorted_by_position(self):
        cells = make_data_grid(20, 20)
        result = process_detections(
            boxes=[[10.0, 10.0, 15.0, 15.0], [1.0, 1.0, 5.0, 5.0]],
            scores=[0.9, 0.85],
            seg_masks=None,
            cells_2d=cells,
            sheet_name="Sheet1",
            file_path="test.xlsx",
            score_thresh=0.5,
        )
        # First table should be top-left one
        assert result.tables[0].row_min < result.tables[1].row_min

    def test_content_extracted(self):
        cells = make_data_grid(10, 10)
        result = process_detections(
            boxes=[[0.0, 0.0, 5.0, 5.0]],
            scores=[0.9],
            seg_masks=None,
            cells_2d=cells,
            sheet_name="Sheet1",
            file_path="test.xlsx",
        )
        assert result.tables[0].content is not None
        assert len(result.tables[0].content) > 0

    def test_no_detections(self):
        cells = make_data_grid(5, 5)
        result = process_detections([], [], None, cells, "Sheet1", "test.xlsx")
        assert len(result.tables) == 0


# ---------------------------------------------------------------------------
# to_ascii
# ---------------------------------------------------------------------------

class TestToAscii:
    def test_no_tables(self):
        r = SheetDetectionResult("f.xlsx", "S1", 5, 5, tables=[])
        out = to_ascii(r)
        assert "." in out

    def test_table_marked(self):
        t = DetectedTable(row_min=0, col_min=0, row_max=2, col_max=2, score=0.9)
        r = SheetDetectionResult("f.xlsx", "S1", 5, 5, tables=[t])
        out = to_ascii(r)
        assert "1" in out   # table 1 marker

    def test_two_tables(self):
        t1 = DetectedTable(row_min=0, col_min=0, row_max=1, col_max=1, score=0.9)
        t2 = DetectedTable(row_min=3, col_min=3, row_max=4, col_max=4, score=0.8)
        r = SheetDetectionResult("f.xlsx", "S1", 5, 5, tables=[t1, t2])
        out = to_ascii(r)
        assert "1" in out
        assert "2" in out