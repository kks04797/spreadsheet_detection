# Architecture Reference

Detailed description of every component in `SpreadsheetTableDetector`.

---

## Overview

The model treats a spreadsheet sheet as a 2D cell matrix — analogous to a 2D pixel grid in an image — and applies a Mask R-CNN-style two-stage detection pipeline with three key domain-specific adaptations:

1. **30-channel cell featurization** instead of 3-channel RGB
2. **No initial max-pool in the backbone** to preserve cell-level spatial resolution
3. **Precise Bounding Box Regression (PBR)** for exact boundary detection

---

## 1. Cell Featurization (Input Layer)

```
Sheet cells (H × W)  →  Feature tensor (H × W × 30)
```

Unlike image pixels which have a fixed 3-channel (RGB) representation, spreadsheet cells carry rich heterogeneous information. The featurizer extracts 30 scalar features per cell spanning four information categories:

| Group | Channels | What it captures |
|---|---|---|
| Value string | 0–6 | Presence, length, digit/letter ratios, percent, decimal, numeric |
| Data format | 7–11 | Numeric, date, time, currency, template length |
| Cell format | 12–23 | Background color, font color, bold, italic, four borders, merged h/v, indent, wrap |
| Structural | 24–29 | Formula, hyperlink, row height outlier, column width outlier, empty row flag, empty column flag |

**Design rationale:** Tables exhibit strong *cohesion* within rows and columns (same data types, consistent formats) and *contrast* at boundaries (bold headers, border lines, color changes, empty separator rows). The feature set is chosen to make both signals explicit and spatially local — allowing convolutions to capture them naturally.

See [`FEATURES.md`](FEATURES.md) for per-channel specifications.

---

## 2. Backbone — Modified ResNet

```
Input (1, 30, H, W)
  → Stem (Conv 3×3 → Conv 3×3, stride=1, no max-pool)
  → Layer1 (ResBlocks, stride=1)  → C2  (channels: 64/256)
  → Layer2 (ResBlocks, stride=2)  → C3  (channels: 128/512)
  → Layer3 (ResBlocks, stride=2)  → C4  (channels: 256/1024)
  → Layer4 (ResBlocks, stride=2)  → C5  (channels: 512/2048)
```

**Key departure from standard ResNet:**

Standard ResNet begins with a 7×7 conv at stride 2 followed by a 3×3 max-pool at stride 2, giving a total stem downsampling factor of 4× before any residual blocks. For image classification this is fine — coarse spatial features are sufficient. For spreadsheet table detection it would mean the model cannot distinguish which exact cell a feature came from.

Instead, the stem uses two 3×3 convolutions at stride 1, preserving full spatial resolution through the first two layers. Downsampling only begins at layer 2 (stride 2) through layer 4.

Supported variants:

| Variant | Parameters | Channels (C2–C5) |
|---|---|---|
| resnet18 | ~11M | 64, 128, 256, 512 |
| resnet34 | ~21M | 64, 128, 256, 512 |
| resnet50 | ~25M | 256, 512, 1024, 2048 |

---

## 3. Feature Pyramid Network (FPN)

```
[C2, C3, C4, C5]  →  [P2, P3, P4, P5, P6]
```

FPN creates a multi-scale feature pyramid via lateral connections and top-down upsampling. All output levels have the same channel depth (`fpn_out_channels`, default 256).

- **P2–P5**: from lateral 1×1 + smooth 3×3 convolutions over C2–C5
- **P6**: strided 3×3 conv on C5 (for detecting very large tables)

This allows the RPN and detection head to detect tables at very different scales simultaneously — a 3-row header table in one corner and a 200-row data table in another.

---

## 4. Region Proposal Network (RPN)

The RPN slides a small network over each FPN level to generate candidate bounding boxes (proposals/RoIs).

```
For each FPN level Pi:
  Input: (1, 256, Hi, Wi)
  → 3×3 conv → ReLU
  → [cls branch] → (1, num_anchors, Hi, Wi)   — objectness score
  → [reg branch] → (1, 4*num_anchors, Hi, Wi) — box deltas
```

**Anchors:** 5 levels × 3 aspect ratios (0.5, 1.0, 2.0) = up to 15 anchor shapes. Anchor sizes grow geometrically with FPN level (16, 32, 64, 128, 256, 512 cells).

**Matching:** IoU threshold 0.7 for foreground, 0.3 for background. Proposals between thresholds are ignored.

**NMS:** Applied with IoU threshold 0.7. During training 1000 proposals survive; at inference 300.

---

## 5. RoIAlign

For each proposal, RoIAlign extracts a fixed-size feature map from the appropriate FPN level (chosen by the proposal's size).

- **Box head**: 7×7 aligned features
- **Mask head**: 14×14 aligned features

RoIAlign (vs. RoIPool) uses bilinear interpolation to avoid quantization artifacts — critical for precise boundary detection where a one-cell error matters.

---

## 6. Bounding Box Regression Head (BBR)

```
RoI features (N, 256, 7, 7)
  → Flatten
  → FC(1024) → ReLU → FC(1024) → ReLU
  → [cls_score]  (N, 2)          — background vs. table
  → [bbox_pred]  (N, 8)          — 4 deltas per class
```

Uses the standard Faster R-CNN encoding:
```
tx = (x - xa) / wa     tw = log(w / wa)
ty = (y - ya) / ha     th = log(h / ha)
```

Loss: smooth-L1 on foreground proposals.

**Limitation of BBR alone:** The gradient of the regression loss with respect to position is inversely proportional to anchor size. Large tables (many cells) receive weaker position gradients, leading to coarser localization. The PBR module addresses this.

---

## 7. Precise Bounding Box Regression (PBR) — Key Contribution

PBR is the novel TableSense mechanism for cell-level boundary accuracy.

### Motivation

Standard BBR minimizes relative error and naturally produces larger absolute errors for larger tables. For spreadsheet table detection, being off by even one row or column row invalidates subsequent table structure analysis.

### Mechanism

After BBR produces a coarse box, PBR refines each of the four boundaries independently using a **strip receptive field**:

```
For a predicted RoI of size (h, w) cells:
  top    strip: RoI_features[:, :k, :]     shape (N, C, k, w)
  bottom strip: RoI_features[:, -k:, :]    shape (N, C, k, w)
  left   strip: RoI_features[:, :, :k]     shape (N, C, h, k)
  right  strip: RoI_features[:, :, -k:]    shape (N, C, h, k)

Each strip is processed by a small ConvNet → scalar absolute boundary delta
```

`k` (default 3) controls the maximum absolute boundary deviation the PBR can correct.

### PBR Loss

The PBR uses an absolute-deviation robust loss instead of relative:

```
R(x) = 0.5 * x²       if |x| < k
       0.5 * k²        if |x| ≥ k     (clipped gradient)
```

This means the gradient magnitude depends only on the absolute deviation, not the box size — solving the gradient shrinkage problem.

### Training

BBR and PBR are trained jointly. BBR first produces a coarse localization; PBR then refines within a ±k cell window. The combined loss is:

```
L_total = L_rpn_cls + L_rpn_reg + L_cls + L_bbr + λ * L_pbr + L_mask
```

Default: λ = 0.5 (`loss_pbr_weight` in config).

---

## 8. Mask Head

```
RoI features (N, 256, 14, 14)
  → Conv 3×3 (×4) → ReLU
  → ConvTranspose 2×2, stride=2    (upscale to 28×28)
  → Conv 1×1 → sigmoid
  → Binary mask (N, 1, 28, 28)
```

Produces a per-table cell-level binary mask. At inference, this is upsampled to full sheet resolution.

The segmentation mask serves two purposes:
1. Richer table boundary — cells partially inside the box can be excluded
2. Uncertainty scoring: mismatch between detection mask and segmentation mask is one of the six uncertainty measures used for active learning

---

## 9. Non-Maximum Suppression (NMS)

After PBR refinement, NMS is applied with the final detection score:
- Score threshold: 0.5 (configurable)
- IoU threshold: 0.3 (lower than typical 0.5 because tables rarely genuinely overlap)
- Maximum detections per sheet: 50

---

## 10. Active Learning Uncertainty Measures

Six uncertainty measures are combined into an L2-norm scalar:

| Measure | Source |
|---|---|
| Classification uncertainty | 1 − avg_confidence |
| Seg/det mask mismatch | 1 − IoU(seg_mask, det_mask) |
| Table-level sparsity | min fraction of blank cells in any table |
| Overlapping regions | 1 if any two predictions overlap |
| Boundary mismatch | 1 if any boundary falls on empty row/column |
| Out-of-region coverage | fraction of non-blank cells outside all tables |

Sheets with high overall uncertainty are the most informative to label next.

---

## Loss Summary

| Loss term | Description | Weight |
|---|---|---|
| `rpn_cls` | RPN objectness (BCE) | 1.0 |
| `cls` | Detection classification (CE) | 1.0 |
| `box_reg` | BBR smooth-L1 | 1.0 |
| `pbr` | PBR absolute-deviation robust | 0.5 |
| `mask` | Binary mask BCE | 1.0 |

All weights are configurable in `configs/config.yaml` under `training.loss_*_weight`.