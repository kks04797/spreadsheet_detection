"""
Training Script
===============
Full training pipeline for SpreadsheetTableDetector.

Usage:
    python train.py --config configs/config.yaml
    python train.py --config configs/config.yaml --resume outputs/checkpoints/best.pt
"""

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from data.dataset import build_dataloader, collate_fn
from models.detector import build_model
from utils.metrics import compute_metrics, EoBMetric

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_optimizer(model, cfg_train: dict):
    params = [p for p in model.parameters() if p.requires_grad]
    opt_name = cfg_train.get("optimizer", "adamw").lower()
    lr = cfg_train.get("learning_rate", 1e-3)
    wd = cfg_train.get("weight_decay", 1e-4)

    if opt_name == "sgd":
        return optim.SGD(params, lr=lr, momentum=cfg_train.get("momentum", 0.9), weight_decay=wd)
    elif opt_name == "adamw":
        return optim.AdamW(params, lr=lr, weight_decay=wd)
    elif opt_name == "adam":
        return optim.Adam(params, lr=lr, weight_decay=wd)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def get_scheduler(optimizer, cfg_train: dict, num_epochs: int):
    sched_name = cfg_train.get("lr_scheduler", "cosine").lower()
    if sched_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif sched_name == "step":
        return StepLR(optimizer, step_size=cfg_train.get("lr_step_size", 20),
                      gamma=cfg_train.get("lr_gamma", 0.1))
    elif sched_name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)
    else:
        raise ValueError(f"Unknown scheduler: {sched_name}")


# ---------------------------------------------------------------------------
# Loss aggregation with configurable weights
# ---------------------------------------------------------------------------

LOSS_KEYS = ["cls", "box_reg", "mask", "pbr", "rpn_cls"]

def aggregate_loss(loss_dict: Dict[str, torch.Tensor], cfg_train: dict) -> torch.Tensor:
    weights = {
        "cls":      cfg_train.get("loss_cls_weight", 1.0),
        "box_reg":  cfg_train.get("loss_box_reg_weight", 1.0),
        "mask":     cfg_train.get("loss_mask_weight", 1.0),
        "pbr":      cfg_train.get("loss_pbr_weight", 0.5),
        "rpn_cls":  cfg_train.get("loss_rpn_cls_weight", 1.0),
    }
    total = sum(
        weights.get(k, 1.0) * v
        for k, v in loss_dict.items()
        if isinstance(v, torch.Tensor) and v.requires_grad
    )
    return total


# ---------------------------------------------------------------------------
# Training epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    epoch: int,
    cfg_train: dict,
    writer: Optional[SummaryWriter] = None,
    log_every: int = 10,
) -> Dict[str, float]:
    model.train()
    running_losses = {k: 0.0 for k in LOSS_KEYS}
    running_total = 0.0
    num_batches = 0
    grad_clip = cfg_train.get("grad_clip", 5.0)

    t0 = time.time()
    for batch_idx, (images, targets) in enumerate(dataloader):
        images = [img.to(device) for img in images]
        targets_d = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in t.items()} for t in targets]

        optimizer.zero_grad()

        try:
            loss_dict, _ = model(images, targets_d)
        except Exception as e:
            logger.warning(f"Forward pass error at batch {batch_idx}: {e}")
            continue

        if not loss_dict:
            continue

        total_loss = aggregate_loss(loss_dict, cfg_train)
        total_loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        for k in LOSS_KEYS:
            if k in loss_dict:
                running_losses[k] += loss_dict[k].item()
        running_total += total_loss.item()
        num_batches += 1

        if batch_idx % log_every == 0:
            elapsed = time.time() - t0
            loss_str = " | ".join(
                f"{k}={loss_dict.get(k, torch.tensor(0)).item():.4f}"
                for k in LOSS_KEYS if k in loss_dict
            )
            logger.info(
                f"Epoch {epoch:03d} | Batch {batch_idx:04d}/{len(dataloader):04d} | "
                f"Total={total_loss.item():.4f} | {loss_str} | {elapsed:.1f}s"
            )
            t0 = time.time()

    if num_batches == 0:
        return {k: 0.0 for k in LOSS_KEYS + ["total"]}

    avg = {k: v / num_batches for k, v in running_losses.items()}
    avg["total"] = running_total / num_batches

    if writer:
        for k, v in avg.items():
            writer.add_scalar(f"train/{k}_loss", v, epoch)

    return avg


# ---------------------------------------------------------------------------
# Validation epoch
# ---------------------------------------------------------------------------

def validate(
    model,
    dataloader,
    device,
    epoch: int,
    cfg_val: dict,
    cfg_model: dict,
    writer: Optional[SummaryWriter] = None,
) -> Dict[str, float]:
    model.eval()
    all_pred_boxes: List[List] = []
    all_gt_boxes:   List[List] = []
    all_scores:     List[List] = []

    eob_thresh = cfg_val.get("eob_threshold", 2)

    with torch.no_grad():
        for images, targets in dataloader:
            images_d = [img.to(device) for img in images]
            targets_d = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                          for k, v in t.items()} for t in targets]

            try:
                _, results = model(images_d, None)
            except Exception as e:
                logger.warning(f"Validation error: {e}")
                continue

            for i, res in enumerate(results):
                pred_b = res["boxes"].cpu().numpy().tolist() if res["boxes"].numel() > 0 else []
                pred_s = res["scores"].cpu().numpy().tolist() if res["scores"].numel() > 0 else []
                gt_b   = targets_d[i]["boxes"].cpu().numpy().tolist() if targets_d[i]["boxes"].numel() > 0 else []

                all_pred_boxes.append(pred_b)
                all_scores.append(pred_s)
                all_gt_boxes.append(gt_b)

    metrics = compute_metrics(all_pred_boxes, all_gt_boxes, all_scores, eob_thresh=eob_thresh)

    logger.info(
        f"[Validation Epoch {epoch}] "
        f"Recall@EoB-{eob_thresh}={metrics['recall_eob']:.4f} | "
        f"Precision@EoB-{eob_thresh}={metrics['precision_eob']:.4f} | "
        f"F1={metrics['f1_eob']:.4f} | "
        f"Recall@IoU50={metrics['recall_iou50']:.4f} | "
        f"Precision@IoU50={metrics['precision_iou50']:.4f}"
    )

    if writer:
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

    return metrics


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def save_checkpoint(model, optimizer, scheduler, epoch, metrics, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
        "metrics": metrics,
    }, path)
    logger.info(f"Checkpoint saved → {path}")


def load_checkpoint(path: str, model, optimizer=None, scheduler=None):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler and ckpt.get("scheduler_state_dict"):
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    logger.info(f"Resumed from epoch {ckpt['epoch']} | {path}")
    return ckpt.get("epoch", 0), ckpt.get("metrics", {})


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(cfg: dict, resume: Optional[str] = None):
    set_seed(cfg.get("seed", 42))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    # Data
    data_cfg  = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    val_cfg   = cfg["validation"]

    train_loader = build_dataloader(
        annotation_file=data_cfg["annotation_file"].replace(".json", "_train.json"),
        max_rows=data_cfg["max_sheet_rows"],
        max_cols=data_cfg["max_sheet_cols"],
        batch_size=train_cfg.get("batch_size", 1),
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        augment=True,
    )
    val_loader = build_dataloader(
        annotation_file=data_cfg["annotation_file"].replace(".json", "_val.json"),
        max_rows=data_cfg["max_sheet_rows"],
        max_cols=data_cfg["max_sheet_cols"],
        batch_size=1,
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        augment=False,
    )

    # Model
    model = build_model(model_cfg).to(device)
    optimizer  = get_optimizer(model, train_cfg)
    num_epochs = train_cfg.get("epochs", 50)
    scheduler  = get_scheduler(optimizer, train_cfg, num_epochs)

    # Resume
    start_epoch = 0
    best_metric = -1.0
    if resume:
        start_epoch, prev_metrics = load_checkpoint(resume, model, optimizer, scheduler)
        best_metric = prev_metrics.get(train_cfg.get("best_metric", "recall_eob"), -1.0)
        start_epoch += 1

    # Warmup
    warmup_epochs = train_cfg.get("warmup_epochs", 3)
    base_lr = train_cfg.get("learning_rate", 1e-3)

    # Logging
    log_cfg = cfg.get("logging", {})
    log_dir = log_cfg.get("log_dir", "outputs/logs")
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    writer  = SummaryWriter(log_dir) if log_cfg.get("tensorboard", True) else None

    save_dir    = train_cfg.get("save_dir", "outputs/checkpoints")
    save_every  = train_cfg.get("save_every_n_epochs", 5)
    best_metric_key = train_cfg.get("best_metric", "recall_eob")

    logger.info(f"Starting training for {num_epochs} epochs from epoch {start_epoch}")

    for epoch in range(start_epoch, num_epochs):
        logger.info(f"DEBUG: Epoch{epoch} of {num_epochs}")
        # LR warmup
        if epoch < warmup_epochs:
            warmup_factor = (epoch + 1) / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * warmup_factor

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, epoch, train_cfg,
            writer=writer, log_every=log_cfg.get("log_every_n_steps", 10),
        )

        val_metrics = validate(
            model, val_loader, device, epoch, val_cfg, model_cfg, writer=writer
        )

        # LR step
        if epoch >= warmup_epochs:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_metrics.get(best_metric_key, 0))
            else:
                scheduler.step()

        cur_metric = val_metrics.get(best_metric_key, 0.0)
        is_best = cur_metric > best_metric

        if is_best:
            best_metric = cur_metric
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                os.path.join(save_dir, "best.pt"),
            )

        if (epoch + 1) % save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_metrics,
                os.path.join(save_dir, f"epoch_{epoch:03d}.pt"),
            )

        if writer:
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

    logger.info(f"Training complete. Best {best_metric_key}={best_metric:.4f}")
    if writer:
        writer.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SpreadsheetTableDetector")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, resume=args.resume)