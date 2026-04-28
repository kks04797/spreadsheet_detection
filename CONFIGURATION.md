# Configuration Reference

All hyperparameters are stored in `configs/config.yaml`. Every section is described below.

---

## `data`

Controls how spreadsheet files are loaded and preprocessed.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `train_dir` | str | `"data/train"` | Directory of training files (informational only; actual loading is from annotation JSON) |
| `val_dir` | str | `"data/val"` | Directory of validation files |
| `test_dir` | str | `"data/test"` | Directory of test files |
| `annotation_file` | str | `"data/annotations.json"` | Base path; actual splits resolved as `_train.json`, `_val.json`, `_test.json` |
| `supported_formats` | list | `[xlsx, xlsm, csv]` | File types to accept |
| `max_sheet_rows` | int | `512` | Sheets larger than this are cropped. Larger values increase memory usage quadratically. |
| `max_sheet_cols` | int | `256` | Sheets wider than this are cropped. |
| `min_sheet_rows` | int | `8` | Sheets smaller than this are padded with empty cells. |
| `min_sheet_cols` | int | `8` | Sheets narrower than this are padded. |

**Memory guidance:** A sheet of size 512×256 with 30 channels requires ~15 MB per batch element as float32. With batch_size=1, this is the dominant memory consumer.

---

## `features`

Controls which of the 30 feature channels are active. All are enabled by default.

| Parameter | Channels affected |
|---|---|
| `use_value_nonempty` through `use_value_is_numeric` | 0–6 |
| `use_fmt_is_numeric` through `use_fmt_is_currency` | 7–11 |
| `use_bg_color` through `use_merged_v` | 12–21 |
| `use_indent_level` through `use_row_height_outlier` | 22–26 |
| `use_col_width_outlier` through `use_is_empty_col` | 27–29 |

Setting any to `false` zeros out that channel. Useful for ablation studies.

---

## `model`

Controls the neural network architecture.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `backbone` | str | `"resnet50"` | Backbone variant: `resnet18`, `resnet34`, or `resnet50`. ResNet18 trains faster; ResNet50 has higher capacity. |
| `pretrained` | bool | `false` | Whether to initialize backbone with ImageNet weights. Set to `false` because our input (30 channels) is incompatible with ImageNet's 3-channel initialization. |
| `fpn_out_channels` | int | `256` | Channels in all FPN output levels. Higher = more capacity, more memory. |
| `rpn_anchor_sizes` | list | `[[16],[32],[64],[128],[256]]` | One list per FPN level. Each sub-list contains the base anchor size(s) in cell units. |
| `rpn_aspect_ratios` | list | `[[0.5,1.0,2.0]]×5` | Aspect ratios per FPN level. `0.5` = wide tables, `2.0` = tall tables. |
| `rpn_fg_iou_thresh` | float | `0.7` | Proposals with IoU ≥ this vs. GT are labeled foreground for RPN training. |
| `rpn_bg_iou_thresh` | float | `0.3` | Proposals with IoU < this are labeled background. Between thresholds = ignored. |
| `rpn_nms_thresh` | float | `0.7` | NMS threshold inside RPN for proposal deduplication. |
| `rpn_post_nms_top_n_train` | int | `1000` | Max proposals to keep after RPN NMS during training. |
| `rpn_post_nms_top_n_test` | int | `300` | Max proposals to keep during inference. |
| `num_classes` | int | `2` | 1 (background) + 1 (table). Do not change unless you add new object types. |
| `pbr_k` | int | `3` | PBR tolerance: the maximum absolute cell deviation the PBR module is trained to correct. Larger k → larger strip receptive field but higher risk of boundary confusion. |
| `pbr_enabled` | bool | `true` | Toggle PBR module. Disable to run baseline BBR-only comparison. |
| `mask_head_layers` | int | `4` | Number of 3×3 convolutional layers in the mask head. |
| `mask_dim` | int | `28` | Output spatial dimension of the mask head (before upsampling to full resolution). |
| `score_thresh` | float | `0.5` | Minimum detection confidence to report at inference. Lower = more recall, more false positives. |
| `nms_thresh` | float | `0.3` | NMS threshold for final detections. Lower than typical (0.5) because overlapping tables are unusual. |
| `detections_per_img` | int | `50` | Maximum number of tables to report per sheet. |
| `box_head_out_channels` | int | `1024` | Hidden units in the box head FC layers. |

---

## `training`

Controls the training loop.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `epochs` | int | `50` | Total training epochs. |
| `batch_size` | int | `1` | Must be 1 due to variable sheet sizes. Do not change. |
| `learning_rate` | float | `0.001` | Initial learning rate after warmup. |
| `lr_scheduler` | str | `"cosine"` | LR schedule: `step`, `cosine`, or `plateau`. |
| `lr_step_size` | int | `20` | For `step` scheduler: decay every N epochs. |
| `lr_gamma` | float | `0.1` | For `step` scheduler: multiplicative decay factor. |
| `weight_decay` | float | `0.0001` | L2 regularization. |
| `momentum` | float | `0.9` | Momentum for SGD optimizer. |
| `optimizer` | str | `"adamw"` | Optimizer: `sgd`, `adam`, or `adamw`. AdamW generally performs best. |
| `grad_clip` | float | `5.0` | Gradient clipping max norm. Prevents explosive gradients from large-sheet outliers. |
| `warmup_epochs` | int | `3` | Linear LR warmup duration. Learning rate goes from `lr/warmup_epochs` to `lr`. |
| `loss_rpn_cls_weight` | float | `1.0` | Weight for RPN classification loss. |
| `loss_rpn_bbox_weight` | float | `1.0` | Weight for RPN box regression loss. |
| `loss_cls_weight` | float | `1.0` | Weight for detection classification loss. |
| `loss_box_reg_weight` | float | `1.0` | Weight for BBR smooth-L1 loss. |
| `loss_mask_weight` | float | `1.0` | Weight for mask BCE loss. |
| `loss_pbr_weight` | float | `0.5` | Weight for PBR robust loss. Set lower than BBR weight because PBR is a refinement on top of BBR. |
| `save_dir` | str | `"outputs/checkpoints"` | Directory for checkpoint files. |
| `save_every_n_epochs` | int | `5` | Frequency of periodic checkpoints. |
| `best_metric` | str | `"val_recall_eob2"` | Metric used to decide the "best" checkpoint. |

---

## `validation`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `eob_threshold` | int | `2` | EoB threshold for a correct detection. `0` = exact match; `2` = ±2 cells on any boundary. |
| `iou_threshold` | float | `0.5` | IoU threshold for the complementary IoU metric. |
| `score_threshold` | float | `0.5` | Score threshold used at inference during evaluation. |

---

## `active_learning`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enabled` | bool | `false` | Toggle active learning scoring after each epoch. |
| `uncertainty_threshold` | float | `0.6` | Minimum overall uncertainty score to flag a sheet for annotation. |
| `batch_size` | int | `100` | Maximum sheets to select per round. |

---

## `logging`

| Parameter | Type | Default | Description |
|---|---|---|---|
| `log_dir` | str | `"outputs/logs"` | TensorBoard log directory. |
| `log_every_n_steps` | int | `10` | Console logging frequency (in batches). |
| `tensorboard` | bool | `true` | Enable/disable TensorBoard writing. |

---

## Top-level parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `seed` | int | `42` | Random seed for reproducibility. |
| `device` | str | `"cuda"` | PyTorch device. Falls back to CPU if CUDA is unavailable. Also accepts `"mps"` for Apple Silicon. |
| `num_workers` | int | `4` | DataLoader worker processes. Set to `0` if you encounter multiprocessing issues. |

---

## Recommended Configurations

### Fast experimentation (resnet18, small sheets)

```yaml
model:
  backbone: resnet18
  fpn_out_channels: 128
data:
  max_sheet_rows: 128
  max_sheet_cols: 64
training:
  epochs: 20
  learning_rate: 0.002
```

### Balanced quality/speed (default resnet50)

Use the defaults in `configs/config.yaml`.

### Maximum accuracy (longer training)

```yaml
model:
  backbone: resnet50
  pbr_k: 4
training:
  epochs: 100
  lr_scheduler: cosine
  warmup_epochs: 5
  loss_pbr_weight: 0.7
```