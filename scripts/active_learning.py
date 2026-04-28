"""
Active Learning Module
======================
Implements the TableSense active learning loop for efficiently building a
labeled training dataset with minimal human annotation effort.

Workflow:
  1. Train an initial model on a small seed set.
  2. Run the model on the unlabeled pool.
  3. Score each sheet with the six uncertainty measures.
  4. Select the most uncertain sheets for human labeling.
  5. Add newly labeled sheets to training set and retrain.
  6. Repeat until stopping criteria (accuracy threshold / budget) met.

Usage:
    python scripts/active_learning.py \
        --config configs/config.yaml \
        --unlabeled-dir data/unlabeled/ \
        --labeled-ann data/annotations_train.json \
        --output-dir outputs/active_learning/
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Uncertainty scorer (runs model on unlabeled pool)
# ---------------------------------------------------------------------------

class ActiveLearningScorer:
    """
    Scores unlabeled sheets using the six uncertainty measures from TableSense.
    """

    def __init__(self, model, device: torch.device, cfg: dict):
        self.model  = model
        self.device = device
        self.cfg    = cfg
        self.model.eval()

    @torch.no_grad()
    def score_files(
        self,
        file_paths: List[str],
        max_rows: int = 512,
        max_cols: int = 256,
    ) -> List[Dict]:
        """
        Score all sheets in the given files.
        Returns a list of dicts: {file, sheet, uncertainty, measures, ...}
        """
        from utils.featurizer import load_file, CellFeaturizer, NUM_FEATURE_CHANNELS
        from utils.extraction import compute_uncertainty_scores

        featurizer = CellFeaturizer()
        results = []

        for fp in file_paths:
            try:
                sheet_list = load_file(fp)
            except Exception as e:
                logger.error(f"Cannot load {fp}: {e}")
                continue

            for sd in sheet_list:
                H = len(sd["cells"])
                W = max((len(r) for r in sd["cells"]), default=0)

                feat = featurizer.featurize(sd["cells"], sd.get("row_heights"), sd.get("col_widths"))
                feat_t = torch.zeros(NUM_FEATURE_CHANNELS, max_rows, max_cols)
                H_p, W_p = min(H, max_rows), min(W, max_cols)
                feat_t[:, :H_p, :W_p] = torch.from_numpy(feat[:H_p, :W_p]).permute(2, 0, 1)

                try:
                    _, preds = self.model([feat_t.to(self.device)])
                except Exception as e:
                    logger.warning(f"Inference error on {fp}::{sd['name']}: {e}")
                    continue

                pred = preds[0] if preds else {}
                boxes  = pred.get("boxes",  torch.zeros((0, 4))).cpu().numpy().tolist()
                scores = pred.get("scores", torch.zeros(0)).cpu().numpy().tolist()
                masks  = pred.get("masks",  None)

                seg_masks = None
                if masks is not None and masks.numel() > 0:
                    seg_masks = [masks[i].cpu().numpy()[:H, :W] for i in range(len(masks))]

                # Build nonempty map
                cell_nonempty = np.array(
                    [[bool(sd["cells"][r][c].value.strip()) if c < len(sd["cells"][r]) else False
                      for c in range(W)] for r in range(H)],
                    dtype=bool,
                ) if H > 0 and W > 0 else None

                measures = compute_uncertainty_scores(
                    boxes, scores, seg_masks, H, W, cell_nonempty
                )
                results.append({
                    "file":        fp,
                    "sheet":       sd["name"],
                    "uncertainty": measures["uncertainty"],
                    "measures":    {k: v for k, v in measures.items() if k != "uncertainty"},
                    "num_pred_tables": len(boxes),
                })

        results.sort(key=lambda x: x["uncertainty"], reverse=True)
        return results


# ---------------------------------------------------------------------------
# Active learning loop controller
# ---------------------------------------------------------------------------

class ActiveLearningController:
    """
    Orchestrates multiple rounds of annotation + retraining.
    """

    def __init__(self, cfg: dict, output_dir: str):
        self.cfg        = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.round_num  = 0
        self.history: List[Dict] = []

    def run_round(
        self,
        model,
        device: torch.device,
        unlabeled_files: List[str],
        labeled_annotation: str,
        budget: int = 50,
        uncertainty_threshold: float = 0.4,
    ) -> Tuple[List[Dict], str]:
        """
        Execute one active learning round:
          1. Score all unlabeled files.
          2. Select top uncertain sheets.
          3. Save selection list for human annotation.

        Args:
            model:                 current trained model
            device:                torch device
            unlabeled_files:       list of unlabeled file paths
            labeled_annotation:    current labeled annotation JSON path
            budget:                max sheets to select this round
            uncertainty_threshold: minimum uncertainty to consider

        Returns:
            (selected_sheets, selection_list_path)
        """
        self.round_num += 1
        logger.info(f"Active learning round {self.round_num}: scoring {len(unlabeled_files)} files")

        scorer = ActiveLearningScorer(model, device, self.cfg)
        scored = scorer.score_files(
            unlabeled_files,
            max_rows=self.cfg["data"]["max_sheet_rows"],
            max_cols=self.cfg["data"]["max_sheet_cols"],
        )

        # Filter and select
        candidates = [s for s in scored if s["uncertainty"] >= uncertainty_threshold]
        selected   = candidates[:budget]

        # Save selection list
        selection_path = self.output_dir / f"round_{self.round_num:02d}_selection.json"
        with open(selection_path, "w") as f:
            json.dump(selected, f, indent=2)

        logger.info(
            f"Round {self.round_num}: "
            f"{len(scored)} scored, {len(candidates)} above threshold, "
            f"{len(selected)} selected → {selection_path}"
        )

        # Track history
        self.history.append({
            "round": self.round_num,
            "num_scored": len(scored),
            "num_selected": len(selected),
            "avg_uncertainty_selected": float(np.mean([s["uncertainty"] for s in selected])) if selected else 0.0,
        })
        self._save_history()

        return selected, str(selection_path)

    def _save_history(self):
        path = self.output_dir / "al_history.json"
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    def merge_new_annotations(
        self,
        existing_annotation: str,
        new_annotation: str,
        output_annotation: str,
    ) -> str:
        """
        Merge newly labeled annotations into the existing training set.
        Returns path to merged annotation file.
        """
        with open(existing_annotation) as f:
            existing = json.load(f)
        with open(new_annotation) as f:
            new = json.load(f)

        merged = existing + new
        # Deduplicate by (file, sheet)
        seen = set()
        deduped = []
        for entry in merged:
            key = (entry["file"], entry.get("sheet", ""))
            if key not in seen:
                seen.add(key)
                deduped.append(entry)

        Path(output_annotation).parent.mkdir(parents=True, exist_ok=True)
        with open(output_annotation, "w") as f:
            json.dump(deduped, f, indent=2)

        logger.info(f"Merged {len(existing)} + {len(new)} = {len(deduped)} annotations → {output_annotation}")
        return output_annotation


# ---------------------------------------------------------------------------
# Stopping criteria
# ---------------------------------------------------------------------------

def should_stop(
    val_metrics: Dict[str, float],
    history: List[Dict],
    target_recall: float = 0.90,
    min_rounds: int = 3,
    patience: int = 3,
) -> Tuple[bool, str]:
    """
    Decide whether to stop the active learning loop.

    Args:
        val_metrics:   current validation metrics
        history:       list of {round, val_recall_eob, ...} dicts
        target_recall: stop if recall reaches this
        min_rounds:    minimum rounds before stopping
        patience:      stop if no improvement for this many rounds

    Returns:
        (should_stop: bool, reason: str)
    """
    current_round = len(history)

    if current_round < min_rounds:
        return False, f"Minimum rounds not reached ({current_round}/{min_rounds})"

    recall = val_metrics.get("recall_eob", 0.0)
    if recall >= target_recall:
        return True, f"Target recall reached: {recall:.4f} >= {target_recall}"

    if current_round >= patience:
        recent = history[-patience:]
        recalls = [r.get("val_recall_eob", 0.0) for r in recent]
        if max(recalls) - min(recalls) < 0.005:
            return True, f"No improvement in last {patience} rounds (recall range: {min(recalls):.4f}–{max(recalls):.4f})"

    return False, "Continue training"


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from glob import glob

    parser = argparse.ArgumentParser(description="Active Learning for SpreadsheetTableDetector")
    parser.add_argument("--config",        default="configs/config.yaml")
    parser.add_argument("--checkpoint",    required=True, help="Current model checkpoint")
    parser.add_argument("--unlabeled-dir", required=True, help="Directory of unlabeled files")
    parser.add_argument("--labeled-ann",   required=True, help="Current labeled annotation JSON")
    parser.add_argument("--output-dir",    default="outputs/active_learning")
    parser.add_argument("--budget",        type=int,   default=50)
    parser.add_argument("--threshold",     type=float, default=0.4)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    from models.detector import build_model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"])
    ckpt  = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    unlabeled = (
        glob(os.path.join(args.unlabeled_dir, "*.xlsx")) +
        glob(os.path.join(args.unlabeled_dir, "*.xlsm")) +
        glob(os.path.join(args.unlabeled_dir, "*.csv"))
    )

    controller = ActiveLearningController(cfg, args.output_dir)
    selected, path = controller.run_round(
        model, device, unlabeled, args.labeled_ann,
        budget=args.budget,
        uncertainty_threshold=args.threshold,
    )

    print(f"\nSelected {len(selected)} sheets for annotation.")
    print(f"Selection saved to: {path}")
    print("\nTop 10 most uncertain:")
    for s in selected[:10]:
        print(f"  [{s['uncertainty']:.3f}] {s['file']}::{s['sheet']}")