"""
Quick-Start Demo
================
Demonstrates the full pipeline end-to-end on synthetic data:
  1. Generate synthetic xlsx files with known table positions
  2. Create train/val/test annotation splits
  3. Build the model
  4. Run one training step (to verify the pipeline works)
  5. Run inference and print results

This is NOT a substitute for real training — it just validates that all
components work together correctly on your installation.

Usage:
    python scripts/demo.py
    python scripts/demo.py --epochs 3 --device cpu
"""

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import torch
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("demo")


def run_demo(device_name: str = "cpu", epochs: int = 1, output_dir: str = "outputs/demo"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Step 1: Load config
    # ------------------------------------------------------------------ #
    logger.info("=" * 55)
    logger.info("SpreadsheetTableDetector — Quick-Start Demo")
    logger.info("=" * 55)

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    # Override for speed
    cfg["model"]["backbone"] = "resnet18"
    cfg["model"]["pbr_enabled"] = True
    cfg["model"]["score_thresh"] = 0.01
    cfg["training"]["epochs"] = epochs
    cfg["training"]["learning_rate"] = 1e-3
    cfg["data"]["max_sheet_rows"] = 64
    cfg["data"]["max_sheet_cols"] = 32
    cfg["logging"]["tensorboard"] = False

    device = torch.device(device_name if torch.cuda.is_available() or device_name == "cpu" else "cpu")
    logger.info(f"Device: {device}")

    # ------------------------------------------------------------------ #
    # Step 2: Generate synthetic data
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 1] Generating synthetic training data...")
    synth_dir = str(output_dir / "synthetic_files")
    ann_path  = str(output_dir / "annotations.json")

    from scripts.prepare_data import generate_synthetic_annotations, split_annotations
    generate_synthetic_annotations(
        output_dir=synth_dir,
        num_files=20,
        annotation_output=ann_path,
    )

    # ------------------------------------------------------------------ #
    # Step 3: Split into train / val / test
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 2] Splitting data into train/val/test...")
    splits = split_annotations(
        annotation_file=ann_path,
        output_dir=str(output_dir),
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    cfg["data"]["annotation_file"] = ann_path

    # ------------------------------------------------------------------ #
    # Step 4: Build model
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 3] Building model...")
    from models.detector import build_model
    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model parameters: {n_params:,}")

    # ------------------------------------------------------------------ #
    # Step 5: One training epoch
    # ------------------------------------------------------------------ #
    logger.info(f"\n[Step 4] Training for {epochs} epoch(s)...")
    from data.dataset import build_dataloader
    import torch.optim as optim

    train_loader = build_dataloader(
        annotation_file=splits["train"],
        max_rows=cfg["data"]["max_sheet_rows"],
        max_cols=cfg["data"]["max_sheet_cols"],
        batch_size=1,
        shuffle=True,
        num_workers=0,
        augment=False,
    )

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()

    for epoch in range(epochs):
        total_loss = 0.0
        n = 0
        for images, targets in train_loader:
            images_d  = [img.to(device) for img in images]
            targets_d = [{k: v.to(device) if isinstance(v, torch.Tensor) else v
                          for k, v in t.items()} for t in targets]
            optimizer.zero_grad()
            loss_dict, _ = model(images_d, targets_d)
            if loss_dict:
                loss = sum(v for v in loss_dict.values() if v.requires_grad)
                if isinstance(loss, torch.Tensor):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()
                    total_loss += loss.item()
                    n += 1
        avg = total_loss / max(n, 1)
        logger.info(f"  Epoch {epoch+1}/{epochs}  avg_loss={avg:.4f}")

    # ------------------------------------------------------------------ #
    # Step 6: Save checkpoint
    # ------------------------------------------------------------------ #
    ckpt_path = str(output_dir / "demo_checkpoint.pt")
    torch.save({"epoch": epochs - 1, "model_state_dict": model.state_dict()}, ckpt_path)
    logger.info(f"\n[Step 5] Checkpoint saved → {ckpt_path}")

    # ------------------------------------------------------------------ #
    # Step 7: Inference on a sample file
    # ------------------------------------------------------------------ #
    logger.info("\n[Step 6] Running inference on a sample file...")
    ann_data = json.loads(Path(splits["test"]).read_text())
    if not ann_data:
        ann_data = json.loads(Path(splits["val"]).read_text())

    if ann_data:
        sample_file = ann_data[0]["file"]
        from predict import predict_file
        model.eval()
        results = predict_file(
            sample_file, model, device,
            max_rows=cfg["data"]["max_sheet_rows"],
            max_cols=cfg["data"]["max_sheet_cols"],
            score_thresh=0.01,
        )
        total_detected = sum(len(r.tables) for r in results)
        gt_tables      = len(ann_data[0].get("tables", []))

        logger.info(f"  File: {sample_file}")
        logger.info(f"  GT tables: {gt_tables}  |  Detected: {total_detected}")

        for r in results:
            for i, t in enumerate(r.tables):
                logger.info(f"    Table {i+1}: {t.cell_range}  score={t.score:.3f}")
    else:
        logger.warning("No test samples available.")

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    logger.info("\n" + "=" * 55)
    logger.info("Demo complete!")
    logger.info(f"  All outputs in: {output_dir}")
    logger.info("  Next steps:")
    logger.info("    1. Label your own data (or use synthetic to start)")
    logger.info("    2. Run: python train.py --config configs/config.yaml")
    logger.info("    3. Evaluate: python evaluate.py --checkpoint outputs/checkpoints/best.pt")
    logger.info("    4. Predict: python predict.py --checkpoint ... --input file.xlsx")
    logger.info("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--output", default="outputs/demo")
    args = parser.parse_args()
    run_demo(device_name=args.device, epochs=args.epochs, output_dir=args.output)