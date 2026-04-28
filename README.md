# SpreadsheetTableDetector

An end-to-end deep learning pipeline for detecting tables in **xlsx**, **xlsm**, and **csv** files.

Implements and extends the [TableSense](https://arxiv.org/abs/2106.13500) architecture (Dong et al., AAAI 2019) with:
- **30-channel cell featurization** (vs. 20 in the original paper)
- **ResNet backbone with FPN** for multi-scale table detection
- **Precise Bounding Box Regression (PBR)** for cell-level boundary accuracy
- **Instance segmentation mask head** for per-table cell masks
- **Active learning** uncertainty scoring for efficient data labeling

---

## Table of Contents

- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Active Learning](#active-learning)
- [Architecture](#architecture)
- [Feature Engineering](#feature-engineering)
- [Metrics](#metrics)
- [Configuration Reference](#configuration-reference)

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic data and run the full pipeline end-to-end
python scripts/demo.py --epochs 2

# Predict on your own file (after training)
python predict.py --checkpoint outputs/checkpoints/best.pt \
                  --input myreport.xlsx \
                  --html --html-dir reports/
```

---

## Project Structure

```
spreadsheet_table_detector/
├── configs/
│   └── config.yaml             # All hyperparameters and settings
├── data/
│   ├── __init__.py
│   └── dataset.py              # PyTorch Dataset, DataLoader, collate_fn
├── models/
│   ├── __init__.py
│   └── detector.py             # Full model: Backbone + FPN + RPN + BBR + PBR + Mask
├── utils/
│   ├── __init__.py
│   ├── featurizer.py           # 30-channel cell featurization + file parsers
│   ├── metrics.py              # EoB metric, IoU, precision/recall, F1
│   └── extraction.py           # Table masking, content extraction, uncertainty scoring
├── scripts/
│   ├── prepare_data.py         # Annotation helpers, train/val/test split, synthetic gen
│   ├── active_learning.py      # Active learning loop controller
│   └── demo.py                 # End-to-end quick-start demo
├── tests/
│   ├── conftest.py
│   ├── test_featurizer.py
│   ├── test_metrics.py
│   ├── test_model.py
│   └── test_extraction.py
├── notebooks/
│   └── exploration.ipynb       # Interactive exploration and visualization
├── train.py                    # Training script
├── evaluate.py                 # Evaluation / benchmark script
├── predict.py                  # Inference script
├── requirements.txt
└── README.md
```

---

## Installation

**Requirements:** Python ≥ 3.9, CUDA ≥ 11.8 (optional but strongly recommended)

```bash
# Clone and install
git clone <repo-url>
cd spreadsheet_table_detector

# Create virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests to verify installation
pytest tests/ -v
```

---

## Data Preparation

### Annotation Format

Annotations are stored as JSON arrays. Each entry describes one sheet and its table regions:

```json
[
  {
    "file": "data/raw/quarterly_report.xlsx",
    "sheet": "Summary",
    "tables": [
      { "row_min": 0, "col_min": 0, "row_max": 14, "col_max": 5 },
      { "row_min": 17, "col_min": 0, "row_max": 28, "col_max": 5 }
    ]
  }
]
```

All indices are **0-based** and **inclusive** on both ends.

### Generating Synthetic Data (bootstrap without labels)

```bash
python scripts/prepare_data.py synthetic \
    --output-dir data/synthetic \
    --num-files 200 \
    --annotation data/annotations_synthetic.json
```

### Splitting into Train / Val / Test

```bash
python scripts/prepare_data.py split \
    --input data/annotations.json \
    --output data/ \
    --train 0.7 --val 0.15 --test 0.15
```

``` For synthetic data split
python scripts/prepare_data.py split \
    --input data/annotations_synthetic.json \
    --output data/ \
    --train 0.7 --val 0.15 --test 0.15
```

This creates `annotations_train.json`, `annotations_val.json`, `annotations_test.json`.

### Validating Your Annotation File

```bash
python scripts/prepare_data.py validate --input data/annotations.json
```

``` For synthetic data validation
python scripts/prepare_data.py validate --input data/annotations_synthetic.json
```

---

## Training

```bash
python train.py --config configs/config.yaml
```

Resume from a checkpoint:
```bash
python train.py --config configs/config.yaml \
                --resume outputs/checkpoints/epoch_020.pt
```

Monitor with TensorBoard:
```bash
tensorboard --logdir outputs/logs
```

Key config options in `configs/config.yaml`:

| Setting | Default | Description |
|---|---|---|
| `model.backbone` | `resnet50` | `resnet18` / `resnet34` / `resnet50` |
| `model.pbr_enabled` | `true` | Enable Precise Bounding Box Regression |
| `model.pbr_k` | `3` | PBR tolerance in cells |
| `training.epochs` | `50` | Total training epochs |
| `training.learning_rate` | `0.001` | Initial learning rate |
| `training.optimizer` | `adamw` | `sgd` / `adamw` / `adam` |
| `training.lr_scheduler` | `cosine` | `step` / `cosine` / `plateau` |
| `data.max_sheet_rows` | `512` | Maximum sheet rows (larger → more memory) |
| `data.max_sheet_cols` | `256` | Maximum sheet columns |

---

## Evaluation

Evaluate on the test set:
```bash
python evaluate.py \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best.pt \
    --annotation data/annotations_test.json \
    --output results/eval.json
```

Sweep score thresholds to find the optimal operating point:
```bash
python evaluate.py \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best.pt \
    --annotation data/annotations_test.json \
    --sweep
```

---

## Inference

```bash
# Single file
python predict.py --checkpoint outputs/checkpoints/best.pt \
                  --input report.xlsx

# Multiple files with JSON output
python predict.py --checkpoint outputs/checkpoints/best.pt \
                  --input data/raw/*.xlsx \
                  --output results/predictions.json

# Generate HTML reports
python predict.py --checkpoint outputs/checkpoints/best.pt \
                  --input report.xlsx \
                  --html --html-dir reports/

# Export each detected table as a separate CSV
python predict.py --checkpoint outputs/checkpoints/best.pt \
                  --input report.xlsx \
                  --extract-csv --extract-dir extracted_tables/
```

### Python API

```python
import torch, yaml
from models.detector import build_model
from predict import predict_file

with open("configs/config.yaml") as f:
    cfg = yaml.safe_load(f)

device = torch.device("cuda")
model = build_model(cfg["model"])
ckpt  = torch.load("outputs/checkpoints/best.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model.to(device).eval()

results = predict_file("report.xlsx", model, device)
for sheet_result in results:
    for table in sheet_result.tables:
        print(f"Table at {table.cell_range}, score={table.score:.3f}")
        print(table.content[:3])   # first 3 rows
```

---

## Active Learning

When labeled data is scarce, use active learning to prioritize which sheets a human should annotate:

```bash
# Score all unlabeled files and select the most uncertain ones
python scripts/active_learning.py \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best.pt \
    --unlabeled-dir data/unlabeled/ \
    --labeled-ann data/annotations_train.json \
    --output-dir outputs/active_learning/ \
    --budget 50 \
    --threshold 0.4
```

This writes a ranked JSON list of sheets to annotate next. After labeling, merge the new annotations and retrain.

---

## Architecture

The model is a Mask R-CNN variant customized for spreadsheet data:

```
Input Cell Features (C=30, H, W)
        │
   Backbone (ResNet-18/34/50, no max-pool)
   [C2, C3, C4, C5]
        │
   Feature Pyramid Network (FPN)
   [P2, P3, P4, P5, P6]
        │
   Region Proposal Network (RPN)
   → Proposals (RoIs)
        │
   RoIAlign (box, 7×7)          RoIAlign (mask, 14×14)
        │                               │
   Box Head (FC × 2)             Mask Head (Conv × 4 + Deconv)
        │                               │
   ┌────┴────┐                    Mask logits
   │         │
  BBR       Classifier
   │
  PBR (per-boundary strip)
   │
  Refined Boxes → NMS → Final Detections
```

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for a detailed breakdown.

---

## Feature Engineering

Each cell is represented as a **30-dimensional feature vector**. See [`FEATURES.md`](FEATURES.md) for the complete specification and the rationale behind each feature group.

---

## Metrics

This project reports two complementary metrics:

**Error-of-Boundary (EoB)** — the primary metric from the TableSense paper:
```
EoB = max(|col_left_pred − col_left_gt|,  |row_top_pred − row_top_gt|,
           |col_right_pred − col_right_gt|, |row_bottom_pred − row_bottom_gt|)
```
A detection is correct if `EoB ≤ threshold`.

- **EoB-0**: exact boundary match
- **EoB-2**: up to 2 cells off per boundary (accounts for titles/footnotes)

**IoU@0.5** — standard object detection metric for comparison with non-spreadsheet baselines.

---

## Configuration Reference

See [`CONFIGURATION.md`](CONFIGURATION.md) for a complete description of every config parameter.