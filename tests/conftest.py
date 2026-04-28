"""
conftest.py — shared pytest fixtures
"""

import json
import tempfile
from pathlib import Path

import pytest
import torch

from utils.featurizer import CellInfo


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


@pytest.fixture
def simple_annotation_file(tmp_path):
    """Write a minimal annotation JSON to a temp file and return its path."""
    data = [
        {
            "file": str(tmp_path / "nonexistent.xlsx"),
            "sheet": "Sheet1",
            "tables": [
                {"row_min": 0, "col_min": 0, "row_max": 4, "col_max": 3}
            ],
        }
    ]
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(data))
    return str(path)


@pytest.fixture
def tiny_grid():
    """A 5×5 grid of CellInfo with some values."""
    def make_cell(v=""):
        ci = CellInfo()
        ci.value = v
        return ci

    return [
        [make_cell("Name"), make_cell("Age"), make_cell("City"),  make_cell(), make_cell()],
        [make_cell("Alice"), make_cell("30"), make_cell("NYC"),   make_cell(), make_cell()],
        [make_cell("Bob"),   make_cell("25"), make_cell("LA"),    make_cell(), make_cell()],
        [make_cell(),        make_cell(),     make_cell(),        make_cell(), make_cell()],
        [make_cell(),        make_cell(),     make_cell("Total"), make_cell("55"), make_cell()],
    ]


@pytest.fixture
def fast_model_cfg():
    return {
        "backbone": "resnet18",
        "pretrained": False,
        "fpn_out_channels": 64,
        "rpn_anchor_sizes": [[16], [32], [64], [128], [256]],
        "rpn_aspect_ratios": [[0.5, 1.0, 2.0]] * 5,
        "rpn_fg_iou_thresh": 0.7,
        "rpn_bg_iou_thresh": 0.3,
        "rpn_nms_thresh": 0.7,
        "rpn_post_nms_top_n_train": 50,
        "rpn_post_nms_top_n_test": 20,
        "num_classes": 2,
        "pbr_k": 2,
        "pbr_enabled": True,
        "mask_head_layers": 2,
        "mask_dim": 14,
        "score_thresh": 0.01,
        "nms_thresh": 0.5,
        "detections_per_img": 10,
        "box_head_out_channels": 256,
    }