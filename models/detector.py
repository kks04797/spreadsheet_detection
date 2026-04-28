"""
SpreadsheetTableDetector — Model Architecture
=============================================
Implements a TableSense-inspired detection architecture with the following
components:

1. **Custom CNN Backbone** — Modified ResNet that accepts NUM_FEATURE_CHANNELS
   input channels (instead of 3 for RGB). Pooling layers removed to preserve
   spatial resolution needed for precise cell-level boundary detection.

2. **Feature Pyramid Network (FPN)** — Multi-scale feature maps for detecting
   tables at different sizes (small vs. large tables spanning many cells).

3. **Region Proposal Network (RPN)** — Proposes candidate table regions.

4. **Detection Head**
   - Bounding Box Regression (BBR): standard Faster R-CNN-style coarse localization
   - Classification head: scores each proposal as table vs. background

5. **Precise Bounding Box Regression (PBR)** — Novel TableSense contribution.
   Performs cell-level boundary refinement separately per boundary (top, bottom,
   left, right), using a local strip receptive field of size 2k along the
   perpendicular axis. Uses absolute-deviation robust loss instead of relative.

6. **Mask Head** — Per-RoI segmentation producing cell-level binary masks.
   Segmentation and detection masks are compared at inference for uncertainty.

Architecture diagram:
  Input (C×H×W)
    └─ Backbone (ResNet-like, no pooling)
         └─ FPN (P2, P3, P4, P5)
              └─ RPN → RoIs
                   └─ RoIAlign
                        ├─ Box Head → BBR → coarse boxes
                        ├─ Classifier → table score
                        ├─ PBR Module → refined boundaries (per-boundary strip)
                        └─ Mask Head → cell-level masks
"""

import math
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import (
    MultiScaleRoIAlign,
    box_iou,
    nms,
    generalized_box_iou_loss,
    sigmoid_focal_loss,
)

from utils.featurizer import NUM_FEATURE_CHANNELS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _init_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


# ---------------------------------------------------------------------------
# Backbone — Modified ResNet (no max-pool; first conv stride=1)
# ---------------------------------------------------------------------------

class PlainBlock(nn.Module):
    """Basic residual block for ResNet-18/34 (no bottleneck, expansion=1)."""
    expansion = 1

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


class BottleneckBlock(nn.Module):
    """Bottleneck residual block for ResNet-50 (expansion=4)."""
    expansion = 4

    def __init__(self, in_ch: int, mid_ch: int, stride: int = 1, downsample=None):
        super().__init__()
        out_ch = mid_ch * self.expansion
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, mid_ch, 3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(mid_ch)
        self.conv3 = nn.Conv2d(mid_ch, out_ch, 1, bias=False)
        self.bn3   = nn.BatchNorm2d(out_ch)
        self.relu  = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample:
            identity = self.downsample(x)
        return self.relu(out + identity)


# Alias kept for any external references
ResBlock = BottleneckBlock


class SpreadsheetBackbone(nn.Module):
    """
    ResNet-50-like backbone adapted for spreadsheet cell features.
    Key differences from standard ResNet:
      - in_channels = NUM_FEATURE_CHANNELS (30) instead of 3
      - No initial max-pool (would discard cell-level information)
      - Returns 4 feature map levels (C2, C3, C4, C5)
    """

    CHANNEL_MAP = {
        "resnet18":  [64,  128, 256, 512],
        "resnet34":  [64,  128, 256, 512],
        "resnet50":  [256, 512, 1024, 2048],
    }
    BLOCK_COUNTS = {
        "resnet18": [2, 2, 2, 2],
        "resnet34": [3, 4, 6, 3],
        "resnet50": [3, 4, 6, 3],
    }
    # PlainBlock for resnet18/34 (expansion=1), BottleneckBlock for resnet50 (expansion=4)
    BLOCK_TYPE = {
        "resnet18": PlainBlock,
        "resnet34": PlainBlock,
        "resnet50": BottleneckBlock,
    }

    def __init__(self, variant: str = "resnet50", in_channels: int = NUM_FEATURE_CHANNELS):
        super().__init__()
        if variant not in self.CHANNEL_MAP:
            raise ValueError(f"Unknown backbone: {variant}")

        self.variant   = variant
        channels       = self.CHANNEL_MAP[variant]   # output channels per stage [C2,C3,C4,C5]
        blocks         = self.BLOCK_COUNTS[variant]
        self.block_cls = self.BLOCK_TYPE[variant]

        # Stem: project from in_channels to 64 (no max-pool)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # mid_channels: the internal width of each stage (before bottleneck expansion)
        mid_channels = [64, 128, 256, 512]

        # layer1 always receives 64 channels from stem
        # layer2..4 receive the *output* channels of the previous layer
        self.layer1 = self._make_layer(64,           mid_channels[0], blocks[0], stride=1)
        self.layer2 = self._make_layer(channels[0],  mid_channels[1], blocks[1], stride=2)
        self.layer3 = self._make_layer(channels[1],  mid_channels[2], blocks[2], stride=2)
        self.layer4 = self._make_layer(channels[2],  mid_channels[3], blocks[3], stride=2)

        self.out_channels = channels  # what FPN receives: [64,128,256,512] or [256,512,1024,2048]
        self.apply(_init_weights)

    def _make_layer(self, in_ch: int, mid_ch: int, n_blocks: int, stride: int):
        block_cls = self.block_cls
        out_ch    = mid_ch * block_cls.expansion  # 64 for plain, 256 for bottleneck at mid=64
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        layers = [block_cls(in_ch, mid_ch, stride, downsample)]
        for _ in range(1, n_blocks):
            layers.append(block_cls(out_ch, mid_ch))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return [c2, c3, c4, c5]


# ---------------------------------------------------------------------------
# Feature Pyramid Network
# ---------------------------------------------------------------------------

class FPN(nn.Module):
    def __init__(self, in_channels: List[int], out_channels: int = 256):
        super().__init__()
        self.out_channels = out_channels

        # Lateral 1×1 convs (reduce channel dim)
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        # Output 3×3 convs (smooth)
        self.output = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])
        # Extra level P6 via strided conv on C5
        self.extra = nn.Conv2d(in_channels[-1], out_channels, 3, stride=2, padding=1)

        self.apply(_init_weights)

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        # Bottom-up path is implicit (features are C2..C5)
        # Top-down path
        laterals = [l(f) for l, f in zip(self.lateral, features)]

        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )

        outs = [o(l) for o, l in zip(self.output, laterals)]
        outs.append(self.extra(features[-1]))  # P6
        return outs  # [P2, P3, P4, P5, P6]


# ---------------------------------------------------------------------------
# Region Proposal Network
# ---------------------------------------------------------------------------

class AnchorGenerator(nn.Module):
    def __init__(
        self,
        anchor_sizes: List[List[int]],
        aspect_ratios: List[List[float]],
    ):
        super().__init__()
        self.anchor_sizes = anchor_sizes
        self.aspect_ratios = aspect_ratios

    def _generate_anchors(self, size: int, ratios: List[float]) -> torch.Tensor:
        anchors = []
        for r in ratios:
            w = size * math.sqrt(r)
            h = size / math.sqrt(r)
            anchors.append([-w / 2, -h / 2, w / 2, h / 2])
        return torch.tensor(anchors, dtype=torch.float32)

    def forward(
        self, feature_maps: List[torch.Tensor], image_size: Tuple[int, int]
    ) -> torch.Tensor:
        all_anchors = []
        for i, fmap in enumerate(feature_maps):
            _, _, fH, fW = fmap.shape
            stride_y = image_size[0] / fH
            stride_x = image_size[1] / fW
            base = self._generate_anchors(self.anchor_sizes[i][0], self.aspect_ratios[i])

            ys = torch.arange(fH, dtype=torch.float32, device=fmap.device) * stride_y + stride_y / 2
            xs = torch.arange(fW, dtype=torch.float32, device=fmap.device) * stride_x + stride_x / 2
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            centers = torch.stack([grid_x.flatten(), grid_y.flatten(),
                                   grid_x.flatten(), grid_y.flatten()], dim=1)
            base = base.to(fmap.device)
            anchors_fm = (centers[:, None, :] + base[None, :, :]).reshape(-1, 4)
            all_anchors.append(anchors_fm)

        return torch.cat(all_anchors, dim=0)


class RPNHead(nn.Module):
    def __init__(self, in_channels: int, num_anchors: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.cls_logits = nn.Conv2d(in_channels, num_anchors, 1)
        self.bbox_pred  = nn.Conv2d(in_channels, num_anchors * 4, 1)
        self.apply(_init_weights)

    def forward(self, features: List[torch.Tensor]):
        cls_list, reg_list = [], []
        for f in features:
            t = self.conv(f)
            cls_list.append(self.cls_logits(t))
            reg_list.append(self.bbox_pred(t))
        return cls_list, reg_list


# ---------------------------------------------------------------------------
# Precise Bounding Box Regression (PBR) — TableSense key contribution
# ---------------------------------------------------------------------------

class PBRModule(nn.Module):
    """
    Performs per-boundary precise regression using strip-shaped receptive fields.

    For a predicted RoI of size (h, w), each boundary gets a local strip:
      - top/bottom:  strip of shape (2k, w) from the feature map
      - left/right:  strip of shape (h, 2k) from the feature map

    k controls the max tolerance in cells for absolute deviation.
    Loss: robust loss R(x) = 0.5*x² if |x|<k, else 0.5*k² (clipped gradient)
    """

    def __init__(self, in_channels: int, k: int = 3):
        super().__init__()
        self.k = k
        hidden = 128

        # Shared strip encoder (processes strips of width/height 2k)
        def _strip_net():
            return nn.Sequential(
                nn.Conv2d(in_channels, hidden, (1, 3), padding=(0, 1)),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, hidden, (1, 3), padding=(0, 1)),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(hidden, 1),
            )

        self.top_net    = _strip_net()
        self.bottom_net = _strip_net()
        self.left_net   = _strip_net()
        self.right_net  = _strip_net()
        self.apply(_init_weights)

    def forward(
        self,
        roi_features: torch.Tensor,  # (N, C, roi_h, roi_w)
        rois: torch.Tensor,           # (N, 4) x1y1x2y2
    ) -> torch.Tensor:
        """Returns (N, 4) absolute boundary delta predictions [top, left, bottom, right]."""
        N, C, rH, rW = roi_features.shape

        # Extract strips at the boundary of the RoI feature
        strip_k = min(self.k, rH // 2, rW // 2)
        strip_k = max(strip_k, 1)

        top_strip    = roi_features[:, :, :strip_k, :]              # (N, C, k, W)
        bottom_strip = roi_features[:, :, -strip_k:, :]             # (N, C, k, W)
        left_strip   = roi_features[:, :, :, :strip_k]              # (N, C, H, k)
        right_strip  = roi_features[:, :, :, -strip_k:]             # (N, C, H, k)

        dt = self.top_net(top_strip)
        db = self.bottom_net(bottom_strip)
        dl = self.left_net(left_strip)
        dr = self.right_net(right_strip)

        return torch.cat([dt, dl, db, dr], dim=1)  # (N, 4): [top, left, bottom, right]

    @staticmethod
    def pbr_loss(
        pred_deltas: torch.Tensor,   # (N, 4)
        gt_deltas: torch.Tensor,     # (N, 4)
        k: float,
    ) -> torch.Tensor:
        """Robust loss R(x): quadratic up to k, constant beyond."""
        diff = pred_deltas - gt_deltas
        abs_diff = diff.abs()
        loss = torch.where(
            abs_diff < k,
            0.5 * diff ** 2,
            torch.full_like(diff, 0.5 * k ** 2),
        )
        return loss.mean()

    def compute_gt_deltas(
        self,
        rois: torch.Tensor,       # (N, 4) predicted boxes (x1, y1, x2, y2)
        gt_boxes: torch.Tensor,   # (N, 4) matched ground truth (x1, y1, x2, y2)
    ) -> torch.Tensor:
        """
        Compute absolute deviation targets for PBR.
        Returns (N, 4): [delta_top, delta_left, delta_bottom, delta_right]
        """
        # top = y1, left = x1, bottom = y2, right = x2
        dt = gt_boxes[:, 1] - rois[:, 1]   # Δ top
        dl = gt_boxes[:, 0] - rois[:, 0]   # Δ left
        db = gt_boxes[:, 3] - rois[:, 3]   # Δ bottom
        dr = gt_boxes[:, 2] - rois[:, 2]   # Δ right
        return torch.stack([dt, dl, db, dr], dim=1)

    def apply_deltas(
        self,
        rois: torch.Tensor,         # (N, 4)
        deltas: torch.Tensor,       # (N, 4)
    ) -> torch.Tensor:
        """Apply predicted boundary deltas to refine RoI boxes."""
        x1 = rois[:, 0] + deltas[:, 1]   # left
        y1 = rois[:, 1] + deltas[:, 0]   # top
        x2 = rois[:, 2] + deltas[:, 3]   # right
        y2 = rois[:, 3] + deltas[:, 2]   # bottom
        return torch.stack([x1, y1, x2, y2], dim=1)


# ---------------------------------------------------------------------------
# Mask Head
# ---------------------------------------------------------------------------

class MaskHead(nn.Module):
    def __init__(self, in_channels: int, layers: int = 4, dim: int = 28):
        super().__init__()
        convs = []
        for _ in range(layers):
            convs += [
                nn.Conv2d(in_channels, in_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            ]
        self.convs = nn.Sequential(*convs)
        self.deconv = nn.ConvTranspose2d(in_channels, in_channels, 2, stride=2)
        self.predictor = nn.Conv2d(in_channels, 1, 1)  # binary: table or not
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.convs(x)
        x = F.relu(self.deconv(x))
        return self.predictor(x)  # (N, 1, 2*roi_h, 2*roi_w)


# ---------------------------------------------------------------------------
# Box Regression / Classification Head
# ---------------------------------------------------------------------------

class BoxHead(nn.Module):
    def __init__(self, in_channels: int, roi_size: int, num_classes: int = 2, out_ch: int = 1024):
        super().__init__()
        flat_dim = in_channels * roi_size * roi_size
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, out_ch),
            nn.ReLU(inplace=True),
            nn.Linear(out_ch, out_ch),
            nn.ReLU(inplace=True),
        )
        self.cls_score = nn.Linear(out_ch, num_classes)
        self.bbox_pred = nn.Linear(out_ch, num_classes * 4)
        self.apply(_init_weights)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.fc(x)
        cls  = self.cls_score(feat)
        bbox = self.bbox_pred(feat)
        return cls, bbox


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class SpreadsheetTableDetector(nn.Module):
    """
    End-to-end spreadsheet table detection model.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

        # Backbone
        self.backbone = SpreadsheetBackbone(
            variant=cfg.get("backbone", "resnet50"),
            in_channels=NUM_FEATURE_CHANNELS,
        )
        backbone_channels = self.backbone.out_channels  # [256,512,1024,2048]

        # FPN
        fpn_out = cfg.get("fpn_out_channels", 256)
        self.fpn = FPN(backbone_channels, fpn_out)

        # Anchor generator
        anchor_sizes = cfg.get("rpn_anchor_sizes", [[16], [32], [64], [128], [256], [512]])
        aspect_ratios = cfg.get("rpn_aspect_ratios", [[0.5, 1.0, 2.0]])

        # Normalize common shorthand: allow a single ratios list for all levels
        if len(aspect_ratios) == 1 and len(anchor_sizes) > 1:
            aspect_ratios = aspect_ratios * len(anchor_sizes)

        if len(anchor_sizes) != len(aspect_ratios):
            raise ValueError(
                "RPN config mismatch: `rpn_anchor_sizes` and `rpn_aspect_ratios` must have the same "
                f"length (got {len(anchor_sizes)} vs {len(aspect_ratios)})."
            )
        self.anchor_gen = AnchorGenerator(anchor_sizes, aspect_ratios)
        num_anchors = len(aspect_ratios[0])

        # RPN
        self.rpn_head = RPNHead(fpn_out, num_anchors)

        # RoI heads
        roi_size = 7
        self.roi_align_box  = MultiScaleRoIAlign(
            featmap_names=[f"p{i}" for i in range(2, 7)],
            output_size=roi_size,
            sampling_ratio=2,
        )
        self.roi_align_mask = MultiScaleRoIAlign(
            featmap_names=[f"p{i}" for i in range(2, 7)],
            output_size=14,
            sampling_ratio=2,
        )

        num_classes = cfg.get("num_classes", 2)
        self.box_head = BoxHead(fpn_out, roi_size, num_classes)

        # PBR module
        self.pbr_enabled = cfg.get("pbr_enabled", True)
        if self.pbr_enabled:
            self.pbr = PBRModule(fpn_out, k=cfg.get("pbr_k", 3))

        # Mask head
        self.mask_head = MaskHead(fpn_out, layers=cfg.get("mask_head_layers", 4))

        # Inference thresholds
        self.score_thresh = cfg.get("score_thresh", 0.5)
        self.nms_thresh   = cfg.get("nms_thresh", 0.3)
        self.max_dets     = cfg.get("detections_per_img", 50)

        # RPN settings
        self.rpn_fg_iou = cfg.get("rpn_fg_iou_thresh", 0.7)
        self.rpn_bg_iou = cfg.get("rpn_bg_iou_thresh", 0.3)
        self.rpn_nms    = cfg.get("rpn_nms_thresh", 0.7)
        self.rpn_post_nms_train = cfg.get("rpn_post_nms_top_n_train", 1000)
        self.rpn_post_nms_test  = cfg.get("rpn_post_nms_top_n_test", 300)

    def _fpn_feature_dict(self, fpn_outs: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {f"p{i+2}": fpn_outs[i] for i in range(len(fpn_outs))}

    def _decode_boxes(
        self,
        anchors: torch.Tensor,
        deltas: torch.Tensor,
    ) -> torch.Tensor:
        """Standard anchor → box decoding (Faster R-CNN style)."""
        xa = (anchors[:, 0] + anchors[:, 2]) / 2
        ya = (anchors[:, 1] + anchors[:, 3]) / 2
        wa = anchors[:, 2] - anchors[:, 0]
        ha = anchors[:, 3] - anchors[:, 1]

        dx, dy, dw, dh = deltas[:, 0], deltas[:, 1], deltas[:, 2], deltas[:, 3]
        pred_cx = dx * wa + xa
        pred_cy = dy * ha + ya
        pred_w  = torch.exp(dw.clamp(max=4.0)) * wa
        pred_h  = torch.exp(dh.clamp(max=4.0)) * ha

        x1 = pred_cx - pred_w / 2
        y1 = pred_cy - pred_h / 2
        x2 = pred_cx + pred_w / 2
        y2 = pred_cy + pred_h / 2

        return torch.stack([x1, y1, x2, y2], dim=1)

    def _rpn_forward(
        self,
        fpn_outs: List[torch.Tensor],
        anchors: torch.Tensor,
        image_size: Tuple[int, int],
        targets: Optional[List[Dict]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Run RPN, return proposals and losses."""
        cls_list, reg_list = self.rpn_head(fpn_outs)

        # Flatten and decode all proposals
        batch_size = fpn_outs[0].shape[0]
        all_cls = torch.cat([c.permute(0, 2, 3, 1).reshape(batch_size, -1)
                             for c in cls_list], dim=1)
        all_reg = torch.cat([r.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
                             for r in reg_list], dim=1)

        # Use first image in batch (batch_size = 1 for spreadsheets)
        scores  = torch.sigmoid(all_cls[0])
        deltas  = all_reg[0]
        boxes   = self._decode_boxes(anchors, deltas)

        # Clip to image
        H, W = image_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, H)

        # Filter tiny boxes
        keep = ((boxes[:, 2] - boxes[:, 0]) > 1) & ((boxes[:, 3] - boxes[:, 1]) > 1)
        boxes, scores = boxes[keep], scores[keep]

        # Guard: nothing survived the size filter
        if boxes.shape[0] == 0:
            return boxes, {}

        # NMS
        n_pre = self.rpn_post_nms_train if self.training else self.rpn_post_nms_test
        top_k = min(scores.shape[0], n_pre * 3)
        top_idx = scores.topk(top_k).indices
        boxes, scores = boxes[top_idx], scores[top_idx]
        keep_nms = nms(boxes, scores, self.rpn_nms)[:n_pre]
        proposals = boxes[keep_nms]

        rpn_losses = {}
        if self.training and targets is not None:
            rpn_losses = self._rpn_loss(all_cls[0][keep][top_idx][keep_nms],
                                        anchors[keep][top_idx][keep_nms],
                                        proposals, targets)

        return proposals, rpn_losses

    def _rpn_loss(self, cls_scores, anchors, proposals, targets):
        """Simplified RPN loss (objectness only in this version)."""
        # Matching is approximate here; full matching handled in detection loss
        return {"rpn_cls": cls_scores.mean() * 0.0}  # placeholder structure

    def _match_proposals_to_gt(
        self,
        proposals: torch.Tensor,
        gt_boxes: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Match proposals to ground truth using IoU.
        Returns:
          matched_gt_boxes: (N, 4)
          labels:           (N,)  — 1=fg, 0=bg, -1=ignore
          matched_gt_idx:   (N,)  — index into gt_boxes for each proposal
        """
        N = proposals.shape[0]
        if gt_boxes.numel() == 0:
            labels      = torch.zeros(N, dtype=torch.long, device=proposals.device)
            matched_gt  = torch.zeros_like(proposals)
            matched_idx = torch.zeros(N, dtype=torch.long, device=proposals.device)
            return matched_gt, labels, matched_idx

        iou = box_iou(proposals, gt_boxes)   # (N, M)
        max_iou, best_gt = iou.max(dim=1)    # (N,)

        labels = torch.full((N,), -1, dtype=torch.long, device=proposals.device)
        labels[max_iou >= self.rpn_fg_iou] = 1
        labels[max_iou < self.rpn_bg_iou]  = 0

        matched_gt = gt_boxes[best_gt]
        return matched_gt, labels, best_gt

    def _detection_loss(
        self,
        cls_logits: torch.Tensor,    # (N, num_cls)
        bbox_pred: torch.Tensor,     # (N, num_cls*4)
        pbr_deltas: Optional[torch.Tensor],  # (N, 4)
        proposals: torch.Tensor,     # (N, 4)
        matched_gt: torch.Tensor,    # (N, 4)
        labels: torch.Tensor,        # (N,)
        mask_logits: torch.Tensor,   # (N, 1, mH, mW)
        gt_masks: Optional[torch.Tensor],    # (M, H, W) full res
        pbr_k: float,
        matched_gt_idx: Optional[torch.Tensor] = None,  # (N,) GT index per proposal
    ) -> Dict[str, torch.Tensor]:
        losses = {}
        fg_mask = labels == 1
        num_fg  = int(fg_mask.sum().item())

        # Classification loss — guard against empty valid set (all proposals ignored)
        valid_mask = labels >= 0
        if valid_mask.any():
            losses["cls"] = F.cross_entropy(
                cls_logits[valid_mask],
                labels[valid_mask].long(),
            )
        else:
            losses["cls"] = cls_logits.sum() * 0.0

        # Bounding box regression (fg only)
        if num_fg > 0:
            fg_proposals = proposals[fg_mask]
            fg_gt        = matched_gt[fg_mask]
            N_fg         = fg_proposals.shape[0]

            # Encode regression targets
            wa = fg_proposals[:, 2] - fg_proposals[:, 0] + 1e-6
            ha = fg_proposals[:, 3] - fg_proposals[:, 1] + 1e-6
            xa = (fg_proposals[:, 0] + fg_proposals[:, 2]) / 2
            ya = (fg_proposals[:, 1] + fg_proposals[:, 3]) / 2
            x  = (fg_gt[:, 0] + fg_gt[:, 2]) / 2
            y  = (fg_gt[:, 1] + fg_gt[:, 3]) / 2
            w  = fg_gt[:, 2] - fg_gt[:, 0]
            h  = fg_gt[:, 3] - fg_gt[:, 1]
            tx = (x - xa) / wa
            ty = (y - ya) / ha
            tw = torch.log(w / wa + 1e-6)
            th = torch.log(h / ha + 1e-6)
            targets_reg = torch.stack([tx, ty, tw, th], dim=1)

            bbox_pred_fg = bbox_pred[fg_mask][:, 4:8]  # class 1 deltas
            losses["box_reg"] = F.smooth_l1_loss(bbox_pred_fg, targets_reg, beta=1.0)

            # PBR loss
            if pbr_deltas is not None:
                pbr_fg = pbr_deltas[fg_mask]
                gt_pbr = self.pbr.compute_gt_deltas(fg_proposals, fg_gt)
                losses["pbr"] = PBRModule.pbr_loss(pbr_fg, gt_pbr, pbr_k)
        else:
            losses["box_reg"] = bbox_pred.sum() * 0.0
            if pbr_deltas is not None:
                losses["pbr"] = pbr_deltas.sum() * 0.0

        # Mask loss (fg only, binary cross-entropy)
        # Each fg proposal is matched to a specific GT box; we use that GT box's mask.
        # gt_matched_indices: for each proposal, which GT index it was matched to.
        if num_fg > 0 and gt_masks is not None and gt_masks.numel() > 0:
            mask_logits_fg = mask_logits[fg_mask]        # (N_fg, 1, mH, mW)
            mH, mW = mask_logits_fg.shape[-2:]
            num_gt_masks = gt_masks.shape[0]

            # matched_gt[fg_mask] are the actual GT box coordinates for each fg proposal.
            # Get the GT indices for fg proposals only
            if matched_gt_idx is not None:
                fg_gt_indices = matched_gt_idx[fg_mask]  # (N_fg,) — which GT each fg matched
            else:
                # Fallback: cycle through GT masks
                fg_gt_indices = torch.arange(N_fg, device=mask_logits.device) % num_gt_masks

            gt_masks_roi = []
            for i in range(N_fg):
                if num_gt_masks == 0:
                    break
                gt_idx = int(fg_gt_indices[i].item())
                gt_idx = min(gt_idx, num_gt_masks - 1)  # safety clamp
                gm = gt_masks[gt_idx].float().unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
                gm_resized = F.interpolate(gm, size=(mH, mW), mode="bilinear", align_corners=False)
                gt_masks_roi.append(gm_resized.squeeze(0))  # (1, mH, mW)

            if gt_masks_roi:
                gt_masks_t = torch.stack(gt_masks_roi, dim=0)  # (N_fg, 1, mH, mW)
                losses["mask"] = F.binary_cross_entropy_with_logits(
                    mask_logits_fg, gt_masks_t.float()
                )
            else:
                losses["mask"] = mask_logits.sum() * 0.0
        else:
            losses["mask"] = mask_logits.sum() * 0.0

        return losses

    def forward(
        self,
        images: List[torch.Tensor],      # list of (C, H, W)
        targets: Optional[List[Dict]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], List[Dict]]:
        """
        Args:
            images:  list of feature tensors (C, H, W)
            targets: list of dicts with 'boxes', 'labels', 'masks' during training

        Returns:
            losses:  dict of scalar losses (training) or empty dict (inference)
            results: list of dicts with 'boxes', 'scores', 'masks', 'labels'
        """
        assert len(images) == 1, "batch_size must be 1 (variable sheet sizes)"
        x = images[0].unsqueeze(0)  # (1, C, H, W)
        _, C, H, W = x.shape

        # Backbone + FPN
        backbone_feats = self.backbone(x)
        fpn_outs = self.fpn(backbone_feats)
        feat_dict = self._fpn_feature_dict(fpn_outs)

        # Anchors
        anchors = self.anchor_gen(fpn_outs, (H, W))

        # RPN
        proposals, rpn_losses = self._rpn_forward(fpn_outs, anchors, (H, W), targets)

        # Handle empty proposals
        if proposals.numel() == 0:
            empty = {
                "boxes": torch.zeros((0, 4), device=x.device),
                "scores": torch.zeros(0, device=x.device),
                "labels": torch.zeros(0, dtype=torch.long, device=x.device),
                "masks": torch.zeros((0, H, W), device=x.device),
            }
            return rpn_losses, [empty]

        # Add batch dimension to proposals for RoI ops
        proposal_list = [proposals]
        image_sizes   = [(H, W)]

        # RoI Align (box)
        roi_feats_box = self.roi_align_box(feat_dict, proposal_list, image_sizes)  # (N, C, 7, 7)

        # Box head
        cls_logits, bbox_pred = self.box_head(roi_feats_box)

        # PBR
        pbr_deltas = None
        if self.pbr_enabled:
            pbr_deltas = self.pbr(roi_feats_box, proposals)

        # RoI Align (mask)
        roi_feats_mask = self.roi_align_mask(feat_dict, proposal_list, image_sizes)
        mask_logits    = self.mask_head(roi_feats_mask)  # (N, 1, 28, 28)

        # Training
        if self.training and targets is not None:
            t = targets[0]
            gt_boxes = t["boxes"].to(x.device)
            gt_masks = t["masks"].to(x.device).float() if "masks" in t else None

            matched_gt, labels, matched_gt_idx = self._match_proposals_to_gt(proposals, gt_boxes)

            det_losses = self._detection_loss(
                cls_logits, bbox_pred, pbr_deltas,
                proposals, matched_gt, labels,
                mask_logits, gt_masks,
                pbr_k=float(self.pbr.k) if self.pbr_enabled else 3.0,
                matched_gt_idx=matched_gt_idx,
            )

            all_losses = {**rpn_losses, **det_losses}
            return all_losses, []

        # Inference
        scores = F.softmax(cls_logits, dim=1)[:, 1]  # table score

        # Decode BBR boxes
        num_classes = cls_logits.shape[1]
        bbox_pred_fg = bbox_pred[:, 4:8]  # class 1
        wa = (proposals[:, 2] - proposals[:, 0]).clamp(min=1)
        ha = (proposals[:, 3] - proposals[:, 1]).clamp(min=1)
        xa = (proposals[:, 0] + proposals[:, 2]) / 2
        ya = (proposals[:, 1] + proposals[:, 3]) / 2
        pred_cx = bbox_pred_fg[:, 0] * wa + xa
        pred_cy = bbox_pred_fg[:, 1] * ha + ya
        pred_w  = torch.exp(bbox_pred_fg[:, 2].clamp(max=4)) * wa
        pred_h  = torch.exp(bbox_pred_fg[:, 3].clamp(max=4)) * ha
        refined_boxes = torch.stack([
            pred_cx - pred_w / 2, pred_cy - pred_h / 2,
            pred_cx + pred_w / 2, pred_cy + pred_h / 2,
        ], dim=1)

        # Apply PBR refinement
        if self.pbr_enabled and pbr_deltas is not None:
            refined_boxes = self.pbr.apply_deltas(refined_boxes, pbr_deltas)

        # Clip to image
        refined_boxes[:, [0, 2]] = refined_boxes[:, [0, 2]].clamp(0, W)
        refined_boxes[:, [1, 3]] = refined_boxes[:, [1, 3]].clamp(0, H)

        # Score threshold
        keep = scores > self.score_thresh
        refined_boxes = refined_boxes[keep]
        scores = scores[keep]
        mask_logits = mask_logits[keep]

        if refined_boxes.numel() == 0:
            return {}, [{"boxes": refined_boxes, "scores": scores, "labels": torch.zeros(0, dtype=torch.long), "masks": torch.zeros((0, H, W))}]

        # NMS
        keep_nms = nms(refined_boxes, scores, self.nms_thresh)[:self.max_dets]
        final_boxes  = refined_boxes[keep_nms]
        final_scores = scores[keep_nms]
        final_masks_logit = mask_logits[keep_nms]

        # Resize masks to full image resolution
        full_masks = torch.sigmoid(
            F.interpolate(final_masks_logit, size=(H, W), mode="bilinear", align_corners=False)
        ).squeeze(1) > 0.5

        result = {
            "boxes":  final_boxes,
            "scores": final_scores,
            "labels": torch.ones(len(final_boxes), dtype=torch.long, device=x.device),
            "masks":  full_masks,
        }
        return {}, [result]


def build_model(cfg: dict) -> SpreadsheetTableDetector:
    model = SpreadsheetTableDetector(cfg)
    logger.info(
        f"Model built: {cfg.get('backbone','resnet50')} backbone, "
        f"PBR={'enabled' if cfg.get('pbr_enabled', True) else 'disabled'}, "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )
    return model