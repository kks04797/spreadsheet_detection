# Training Guide

Practical tips for training SpreadsheetTableDetector effectively.

---

## Prerequisites

- Python ≥ 3.9
- PyTorch ≥ 2.1 with CUDA (highly recommended)
- At least 8 GB GPU VRAM for resnet50 with max_sheet_rows=512
- Labeled annotation file split into train/val/test

---

## Step-by-Step Training

### 1. Prepare data

```bash
# Generate synthetic data to start (optional bootstrap)
python scripts/prepare_data.py synthetic \
    --output-dir data/synthetic --num-files 500

# Or use your own annotations
python scripts/prepare_data.py split \
    --input data/annotations.json --output data/

python scripts/prepare_data.py validate --input data/annotations_train.json
```

### 2. Configure

Edit `configs/config.yaml`. Key decisions:

- **Backbone:** Start with `resnet18` for fast iteration, move to `resnet50` for production.
- **`max_sheet_rows` / `max_sheet_cols`:** Match the typical size of sheets in your domain. Setting these too large wastes memory; too small crops large sheets.
- **`score_thresh`:** During training, the validation score threshold (`0.5` default) determines precision/recall trade-off. Tune this at evaluation time with `evaluate.py --sweep`.

### 3. Train

```bash
python train.py --config configs/config.yaml
```

Monitor with TensorBoard:
```bash
tensorboard --logdir outputs/logs
```

### 4. Evaluate

```bash
python evaluate.py \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best.pt \
    --annotation data/annotations_test.json
```

### 5. Iterate

If metrics are unsatisfactory:
- Add more labeled data (use active learning to choose what to label)
- Tune hyperparameters (see recommendations below)
- Check for data quality issues (run `validate`, visually inspect low-scoring predictions)

---

## Hardware Recommendations

| Setup | Recommended config |
|---|---|
| Single GPU, 8 GB VRAM | resnet18, max_rows=256, max_cols=128 |
| Single GPU, 16 GB VRAM | resnet50, max_rows=384, max_cols=192 |
| Single GPU, 24+ GB VRAM | resnet50, max_rows=512, max_cols=256 (default) |
| CPU only | resnet18, max_rows=128, max_cols=64, epochs≤20 |

Batch size is fixed at 1 due to variable sheet sizes. If you have very large sheets, reduce `max_sheet_rows`/`max_sheet_cols` — sheets larger than these are cropped, not resized, so detected tables remain at original cell coordinates.

---

## Hyperparameter Tuning

### Learning Rate

The default `0.001` with AdamW + cosine schedule works well across most datasets. If training loss oscillates:
- Reduce to `0.0005`
- Increase warmup epochs to 5

If training loss plateaus early:
- Try `0.002` with a shorter warmup
- Switch to SGD with momentum

### PBR k Parameter

`pbr_k` controls how many cells of boundary deviation PBR tries to correct:
- **k=2:** Suitable for highly structured, consistent datasets
- **k=3** (default): Good general-purpose setting
- **k=4-5:** For datasets with high structural variety

Setting k too large risks confusing nearby table boundaries. If your sheets have tables separated by only 1-2 rows, keep k ≤ 2.

### Loss Weights

The PBR loss weight (`loss_pbr_weight`, default 0.5) should be tuned relative to the BBR weight. PBR is a refinement step, so it should not dominate:
- If EoB-0 is significantly worse than EoB-2, increase `loss_pbr_weight` to 0.7–1.0
- If training is unstable, decrease to 0.2–0.3

### Score Threshold

Do not tune `score_thresh` by looking at training loss — tune it on validation data using the threshold sweep:

```bash
python evaluate.py --checkpoint best.pt --annotation val.json --sweep
```

This prints F1 across the full range of thresholds. Pick the value maximizing F1 on validation, then apply it at test time.

---

## Expected Training Dynamics

| Epoch range | What to expect |
|---|---|
| 1–3 (warmup) | Loss decreasing quickly from a high initial value |
| 4–15 | Steady loss decrease; val recall_eob should reach 0.5–0.7 |
| 15–30 | Slower improvement; recall should approach 0.8–0.9 |
| 30–50 | Fine-tuning; EoB-0 improves as PBR learns precise boundaries |

If validation metrics do not improve after epoch 20, consider:
- Checking data quality (are annotations correct?)
- Lowering learning rate
- Enabling active learning to add more diverse training examples

---

## Troubleshooting

### Loss is NaN or Inf

- Reduce learning rate by 10×
- Increase gradient clipping (`grad_clip: 2.0`)
- Check for malformed annotation entries (`prepare_data.py validate`)
- Check for extremely large or empty sheets in training data

### Very low recall (< 0.4) after 20+ epochs

- Add more labeled training data
- Verify annotations are correct (use `to_ascii` to visualize)
- Check that `max_sheet_rows` / `max_sheet_cols` are large enough for your data
- Try a larger backbone (resnet34 or resnet50)

### Very low precision (many false positives)

- Increase `score_thresh` in the config
- Run the threshold sweep to find the optimal operating point
- Reduce `rpn_post_nms_top_n_test` to produce fewer proposals
- Check for sheets with very little content (model may confuse single-row data as tables)

### Out of memory errors

- Reduce `max_sheet_rows` and `max_sheet_cols`
- Use `resnet18` backbone
- Reduce `fpn_out_channels` to 128
- Set `num_workers: 0` (disable DataLoader parallelism)

### Training is very slow (CPU)

- Set `device: cuda` in config (if GPU available)
- Reduce `max_sheet_rows: 128`, `max_sheet_cols: 64`
- Use `resnet18` backbone
- Set `num_workers: 0` (on some platforms multiprocessing is slower than single-threaded for small datasets)

---

## Active Learning Workflow

When labeled data is limited, active learning maximizes label efficiency:

```bash
# Round 1: Train on seed set (even 50-100 sheets is enough to start)
python train.py --config configs/config.yaml

# Score unlabeled pool
python scripts/active_learning.py \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best.pt \
    --unlabeled-dir data/unlabeled/ \
    --labeled-ann data/annotations_train.json \
    --budget 50 \
    --threshold 0.3

# Human labels the selected sheets, adds them to annotations_train.json

# Round 2: Retrain on expanded set
python train.py --config configs/config.yaml \
                --resume outputs/checkpoints/best.pt

# Repeat until target recall is reached
```

Typical active learning curves reach 85%+ EoB-2 recall with 200-300 labeled sheets versus 800-1000 needed with random sampling.

---

## Checkpoints

Checkpoints are saved in `outputs/checkpoints/`:
- `best.pt` — best checkpoint by `val_recall_eob` (overwritten when improved)
- `epoch_NNN.pt` — periodic checkpoints every `save_every_n_epochs` epochs

Checkpoint contents:
```python
{
    "epoch": int,
    "model_state_dict": {...},
    "optimizer_state_dict": {...},
    "scheduler_state_dict": {...},
    "metrics": {"recall_eob": ..., "precision_eob": ..., ...},
}
```

To inspect a checkpoint:
```python
import torch
ckpt = torch.load("outputs/checkpoints/best.pt", map_location="cpu")
print(f"Epoch: {ckpt['epoch']}")
print(f"Metrics: {ckpt['metrics']}")
```