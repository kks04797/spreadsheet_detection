"""
Tests for models/detector.py
Verifies shapes, forward pass integrity, loss keys, and PBR module.
"""

import pytest
import torch
import torch.nn as nn

from models.detector import (
    SpreadsheetBackbone,
    FPN,
    RPNHead,
    PBRModule,
    MaskHead,
    BoxHead,
    SpreadsheetTableDetector,
    build_model,
    _init_weights,
)
from utils.featurizer import NUM_FEATURE_CHANNELS

DEVICE = torch.device("cpu")

# Minimal config for fast tests
FAST_CFG = {
    "backbone": "resnet18",
    "pretrained": False,
    "fpn_out_channels": 64,
    "rpn_anchor_sizes": [[16], [32], [64], [128], [256]],
    "rpn_aspect_ratios": [[0.5, 1.0, 2.0]] * 5,
    "rpn_fg_iou_thresh": 0.7,
    "rpn_bg_iou_thresh": 0.3,
    "rpn_batch_size_per_image": 64,
    "rpn_positive_fraction": 0.5,
    "rpn_nms_thresh": 0.7,
    "rpn_post_nms_top_n_train": 100,
    "rpn_post_nms_top_n_test": 50,
    "num_classes": 2,
    "pbr_k": 2,
    "pbr_enabled": True,
    "mask_head_layers": 2,
    "mask_dim": 14,
    "score_thresh": 0.01,   # low so we get proposals in tests
    "nms_thresh": 0.5,
    "detections_per_img": 10,
    "box_head_out_channels": 256,
}


def make_fake_image(H=32, W=24):
    return torch.randn(NUM_FEATURE_CHANNELS, H, W)


def make_fake_targets(H=32, W=24, num_tables=2):
    boxes = torch.tensor([
        [2.0, 2.0, 10.0, 12.0],
        [14.0, 15.0, 22.0, 28.0],
    ][:num_tables], dtype=torch.float32)
    return {
        "boxes":  boxes,
        "labels": torch.ones(num_tables, dtype=torch.long),
        "masks":  torch.zeros(num_tables, H, W, dtype=torch.bool),
        "orig_size": torch.tensor([H, W]),
        "file": "test.xlsx",
        "sheet": "Sheet1",
    }


# ---------------------------------------------------------------------------
# Backbone tests
# ---------------------------------------------------------------------------

class TestSpreadsheetBackbone:
    @pytest.mark.parametrize("variant", ["resnet18", "resnet50"])
    def test_output_is_list_of_4(self, variant):
        backbone = SpreadsheetBackbone(variant=variant)
        x = torch.randn(1, NUM_FEATURE_CHANNELS, 32, 32)
        outs = backbone(x)
        assert len(outs) == 4

    def test_output_channels_resnet18(self):
        backbone = SpreadsheetBackbone("resnet18")
        x = torch.randn(1, NUM_FEATURE_CHANNELS, 32, 32)
        outs = backbone(x)
        # resnet18 channels: [64, 128, 256, 512]
        assert outs[0].shape[1] == 64
        assert outs[3].shape[1] == 512

    def test_spatial_downsampling(self):
        backbone = SpreadsheetBackbone("resnet18")
        x = torch.randn(1, NUM_FEATURE_CHANNELS, 32, 32)
        outs = backbone(x)
        # Each layer2/3/4 halves spatial dims (stride=2)
        assert outs[1].shape[-1] == outs[0].shape[-1] // 2
        assert outs[2].shape[-1] == outs[1].shape[-1] // 2

    def test_invalid_variant(self):
        with pytest.raises(ValueError):
            SpreadsheetBackbone("resnet999")

    def test_in_channels_match(self):
        # Should accept exactly NUM_FEATURE_CHANNELS input channels
        backbone = SpreadsheetBackbone("resnet18")
        x = torch.randn(1, NUM_FEATURE_CHANNELS, 16, 16)
        outs = backbone(x)
        assert all(o.shape[0] == 1 for o in outs)


# ---------------------------------------------------------------------------
# FPN tests
# ---------------------------------------------------------------------------

class TestFPN:
    def test_output_levels(self):
        in_channels = [64, 128, 256, 512]
        fpn = FPN(in_channels, out_channels=64)
        feats = [
            torch.randn(1, c, 32 // (2**i), 32 // (2**i))
            for i, c in enumerate(in_channels)
        ]
        outs = fpn(feats)
        # 4 lateral levels + 1 extra (P6) = 5
        assert len(outs) == 5

    def test_output_channel_dim(self):
        in_channels = [64, 128, 256, 512]
        out_ch = 64
        fpn = FPN(in_channels, out_channels=out_ch)
        feats = [torch.randn(1, c, 8, 8) for c in in_channels]
        for out in fpn(feats):
            assert out.shape[1] == out_ch


# ---------------------------------------------------------------------------
# PBR Module tests
# ---------------------------------------------------------------------------

class TestPBRModule:
    def test_output_shape(self):
        pbr = PBRModule(in_channels=64, k=3)
        roi_feats = torch.randn(4, 64, 7, 7)
        rois = torch.tensor([[0,0,10,10],[0,0,5,5],[0,0,8,8],[0,0,6,6]], dtype=torch.float)
        out = pbr(roi_feats, rois)
        assert out.shape == (4, 4)

    def test_pbr_loss_zero_for_perfect(self):
        pred = torch.zeros(3, 4)
        gt   = torch.zeros(3, 4)
        loss = PBRModule.pbr_loss(pred, gt, k=3.0)
        assert loss.item() == pytest.approx(0.0)

    def test_pbr_loss_clipped_beyond_k(self):
        k = 3.0
        # Error of 100 >> k, loss should be capped at 0.5*k^2 = 4.5
        pred = torch.zeros(1, 4)
        gt   = torch.full((1, 4), 100.0)
        loss = PBRModule.pbr_loss(pred, gt, k=k)
        assert loss.item() == pytest.approx(0.5 * k ** 2, abs=1e-4)

    def test_apply_deltas(self):
        pbr = PBRModule(64)
        rois   = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        deltas = torch.tensor([[1.0, 1.0, -1.0, -1.0]])  # [top, left, bottom, right]
        refined = pbr.apply_deltas(rois, deltas)
        # x1 = 0 + dl=1 = 1, y1 = 0 + dt=1 = 1, x2 = 10 + dr=-1 = 9, y2 = 10 + db=-1 = 9
        assert refined[0].tolist() == pytest.approx([1.0, 1.0, 9.0, 9.0])

    def test_compute_gt_deltas(self):
        pbr = PBRModule(64)
        rois   = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        gt     = torch.tensor([[1.0, 1.0, 9.0, 9.0]])
        deltas = pbr.compute_gt_deltas(rois, gt)
        # dt = gt_y1 - roi_y1 = 1, dl = gt_x1 - roi_x1 = 1
        # db = gt_y2 - roi_y2 = -1, dr = gt_x2 - roi_x2 = -1
        assert deltas[0].tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------
# MaskHead tests
# ---------------------------------------------------------------------------

class TestMaskHead:
    def test_output_shape(self):
        head = MaskHead(in_channels=64, layers=2, dim=14)
        x = torch.randn(3, 64, 7, 7)
        out = head(x)
        # After ConvTranspose2d with stride=2: 7 → 14
        assert out.shape == (3, 1, 14, 14)


# ---------------------------------------------------------------------------
# BoxHead tests
# ---------------------------------------------------------------------------

class TestBoxHead:
    def test_output_shapes(self):
        head = BoxHead(in_channels=64, roi_size=7, num_classes=2, out_ch=256)
        x = torch.randn(5, 64, 7, 7)
        cls, bbox = head(x)
        assert cls.shape  == (5, 2)
        assert bbox.shape == (5, 8)   # 2 classes × 4


# ---------------------------------------------------------------------------
# Full model tests
# ---------------------------------------------------------------------------

class TestSpreadsheetTableDetector:
    def setup_method(self):
        self.model = build_model(FAST_CFG).to(DEVICE)

    def test_build_model(self):
        assert isinstance(self.model, SpreadsheetTableDetector)

    def test_inference_mode_no_crash(self):
        self.model.eval()
        img = make_fake_image(32, 24)
        with torch.no_grad():
            losses, results = self.model([img], targets=None)
        assert isinstance(results, list)
        assert len(results) == 1
        result = results[0]
        assert "boxes"  in result
        assert "scores" in result
        assert "labels" in result
        assert "masks"  in result

    def test_inference_box_format(self):
        self.model.eval()
        img = make_fake_image(32, 24)
        with torch.no_grad():
            _, results = self.model([img])
        boxes = results[0]["boxes"]
        if boxes.numel() > 0:
            # x1 < x2, y1 < y2
            assert (boxes[:, 2] >= boxes[:, 0]).all()
            assert (boxes[:, 3] >= boxes[:, 1]).all()

    def test_inference_scores_in_range(self):
        self.model.eval()
        img = make_fake_image(32, 24)
        with torch.no_grad():
            _, results = self.model([img])
        scores = results[0]["scores"]
        if scores.numel() > 0:
            assert (scores >= 0.0).all()
            assert (scores <= 1.0).all()

    def test_training_mode_returns_losses(self):
        self.model.train()
        img = make_fake_image(32, 24)
        targets = [make_fake_targets(32, 24)]
        losses, results = self.model([img], targets=targets)
        assert isinstance(losses, dict)
        assert len(losses) > 0
        for k, v in losses.items():
            assert isinstance(v, torch.Tensor), f"Loss '{k}' is not a tensor"

    def test_training_loss_is_finite(self):
        self.model.train()
        img = make_fake_image(32, 24)
        targets = [make_fake_targets(32, 24)]
        losses, _ = self.model([img], targets=targets)
        for k, v in losses.items():
            assert torch.isfinite(v), f"Loss '{k}' is not finite: {v.item()}"

    def test_training_backward(self):
        """Loss should be differentiable."""
        self.model.train()
        img = make_fake_image(32, 24)
        targets = [make_fake_targets(32, 24)]
        losses, _ = self.model([img], targets=targets)

        total = sum(v for v in losses.values() if v.requires_grad)
        if isinstance(total, torch.Tensor) and total.requires_grad:
            total.backward()
            # At least one gradient should be non-None
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            assert len(grads) > 0

    def test_pbr_disabled(self):
        cfg = FAST_CFG.copy()
        cfg["pbr_enabled"] = False
        model = build_model(cfg)
        model.eval()
        img = make_fake_image(32, 24)
        with torch.no_grad():
            losses, results = model([img])
        assert isinstance(results, list)

    def test_different_sheet_sizes(self):
        self.model.eval()
        for H, W in [(16, 16), (32, 48), (64, 32)]:
            img = make_fake_image(H, W)
            with torch.no_grad():
                _, results = self.model([img])
            assert len(results) == 1

    def test_parameter_count(self):
        total = sum(p.numel() for p in self.model.parameters())
        # Should be a reasonable size: > 1M, < 100M for resnet18
        assert total > 1_000_000
        assert total < 100_000_000

    def test_empty_targets_handled(self):
        """Sheet with zero GT tables should not crash during training."""
        self.model.train()
        img = make_fake_image(32, 24)
        targets = [{
            "boxes":  torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros(0, dtype=torch.long),
            "masks":  torch.zeros((0, 32, 24), dtype=torch.bool),
            "orig_size": torch.tensor([32, 24]),
            "file": "empty.xlsx",
            "sheet": "Sheet1",
        }]
        # Should not raise
        losses, _ = self.model([img], targets=targets)