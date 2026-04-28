"""
Dataset Module
==============
Provides PyTorch Dataset classes for:
  - SpreadsheetDataset: loads annotated xlsx/xlsm/csv files with
    ground-truth table bounding boxes for training and validation.
  - InferenceDataset: loads raw files for inference (no annotations).

Annotation format (JSON):
  [
    {
      "file": "path/to/file.xlsx",
      "sheet": "Sheet1",                   # optional, defaults to first sheet
      "tables": [
        {"row_min": 0, "col_min": 0, "row_max": 9, "col_max": 4},
        ...
      ]
    },
    ...
  ]
  Indices are 0-based. (row_min, col_min) is top-left, (row_max, col_max) is bottom-right inclusive.
"""

import json
import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from utils.featurizer import CellFeaturizer, load_file, NUM_FEATURE_CHANNELS

logger = logging.getLogger(__name__)


def _pad_or_crop(
    feat: np.ndarray,
    max_rows: int,
    max_cols: int,
) -> np.ndarray:
    """
    Pad or crop a feature array (H, W, C) to exactly (max_rows, max_cols, C).
    Padding is done with zeros (empty-cell representation).
    """
    H, W, C = feat.shape
    out = np.zeros((max_rows, max_cols, C), dtype=np.float32)
    r_end = min(H, max_rows)
    c_end = min(W, max_cols)
    out[:r_end, :c_end, :] = feat[:r_end, :c_end, :]
    return out


class SpreadsheetDataset(Dataset):
    """
    Dataset for training/validation. Returns (features_tensor, targets_dict).

    targets_dict keys:
      - boxes  : FloatTensor[N, 4]   — (x1, y1, x2, y2) in col/row coords
      - labels : LongTensor[N]       — all 1 (table class)
      - masks  : BoolTensor[N, H, W] — per-table cell mask
    """

    def __init__(
        self,
        annotation_file: str,
        max_rows: int = 512,
        max_cols: int = 256,
        augment: bool = False,
        sheet_name: Optional[str] = None,
    ):
        self.max_rows = max_rows
        self.max_cols = max_cols
        self.augment = augment
        self.featurizer = CellFeaturizer()

        with open(annotation_file, "r") as f:
            raw = json.load(f)

        self.samples: List[Dict[str, Any]] = []
        for entry in raw:
            fpath = Path(entry["file"])
            if not fpath.exists():
                logger.warning(f"File not found, skipping: {fpath}")
                continue
            self.samples.append(entry)

        logger.info(f"Loaded {len(self.samples)} annotated sheets from {annotation_file}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        entry = self.samples[idx]
        fpath = entry["file"]
        target_sheet = entry.get("sheet", None)
        gt_tables = entry.get("tables", [])

        # Load and featurize
        try:
            sheet_data_list = load_file(fpath)
        except Exception as e:
            logger.error(f"Error loading {fpath}: {e}")
            return self._empty_sample()

        # Select the requested sheet (or first by default)
        sheet_data = None
        if target_sheet:
            for sd in sheet_data_list:
                if sd["name"] == target_sheet:
                    sheet_data = sd
                    break
        if sheet_data is None:
            sheet_data = sheet_data_list[0]

        feat = self.featurizer.featurize(
            sheet_data["cells"],
            sheet_data.get("row_heights"),
            sheet_data.get("col_widths"),
        )
        H_orig, W_orig = feat.shape[:2]

        # Optional data augmentation (row/col drop)
        if self.augment:
            feat, gt_tables = self._augment(feat, gt_tables, H_orig, W_orig)
            H_orig, W_orig = feat.shape[:2]

        feat_padded = _pad_or_crop(feat, self.max_rows, self.max_cols)

        # Build targets
        boxes, masks = [], []
        for tbl in gt_tables:
            r0, c0 = tbl["row_min"], tbl["col_min"]
            r1, c1 = tbl["row_max"], tbl["col_max"]

            # Clamp to sheet boundaries
            r0 = max(0, min(r0, H_orig - 1))
            r1 = max(0, min(r1, H_orig - 1))
            c0 = max(0, min(c0, W_orig - 1))
            c1 = max(0, min(c1, W_orig - 1))

            if r1 <= r0 or c1 <= c0:
                continue

            # Box in (x1, y1, x2, y2) = (col_min, row_min, col_max, row_max)
            boxes.append([float(c0), float(r0), float(c1 + 1), float(r1 + 1)])

            # Cell-level mask
            mask = np.zeros((self.max_rows, self.max_cols), dtype=bool)
            mask[r0:r1 + 1, c0:c1 + 1] = True
            masks.append(mask)

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.ones(len(boxes), dtype=torch.long)
            masks_t = torch.as_tensor(np.stack(masks), dtype=torch.bool)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros(0, dtype=torch.long)
            masks_t = torch.zeros((0, self.max_rows, self.max_cols), dtype=torch.bool)

        # (H, W, C) -> (C, H, W) for PyTorch
        feat_t = torch.from_numpy(feat_padded).permute(2, 0, 1)

        targets = {
            "boxes": boxes_t,
            "labels": labels_t,
            "masks": masks_t,
            "orig_size": torch.tensor([H_orig, W_orig]),
            "file": fpath,
            "sheet": sheet_data["name"],
        }

        return feat_t, targets

    def _augment(
        self,
        feat: np.ndarray,
        gt_tables: List[Dict],
        H: int,
        W: int,
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Simple spatial augmentations that preserve table structure:
          - Random row/col trimming (trim empty periphery)
          - Horizontal flip with probability 0.3
        """
        # Trim trailing empty rows
        non_empty_rows = np.any(feat[:, :, 0] > 0, axis=1)
        if non_empty_rows.any():
            last_row = np.where(non_empty_rows)[0][-1]
            feat = feat[:last_row + 1, :, :]

        # Trim trailing empty cols
        non_empty_cols = np.any(feat[:, :, 0] > 0, axis=0)
        if non_empty_cols.any():
            last_col = np.where(non_empty_cols)[0][-1]
            feat = feat[:, :last_col + 1, :]

        return feat, gt_tables

    def _empty_sample(self) -> Tuple[torch.Tensor, Dict]:
        feat_t = torch.zeros(NUM_FEATURE_CHANNELS, self.max_rows, self.max_cols)
        targets = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros(0, dtype=torch.long),
            "masks": torch.zeros((0, self.max_rows, self.max_cols), dtype=torch.bool),
            "orig_size": torch.tensor([0, 0]),
            "file": "",
            "sheet": "",
        }
        return feat_t, targets


class InferenceDataset(Dataset):
    """Dataset for inference — no annotations required."""

    def __init__(
        self,
        file_paths: List[str],
        max_rows: int = 512,
        max_cols: int = 256,
    ):
        self.max_rows = max_rows
        self.max_cols = max_cols
        self.featurizer = CellFeaturizer()
        self.records: List[Dict] = []

        for fp in file_paths:
            try:
                sheet_list = load_file(fp)
                for sd in sheet_list:
                    self.records.append({"file": fp, "sheet_data": sd})
            except Exception as e:
                logger.error(f"Failed to load {fp}: {e}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        rec = self.records[idx]
        sd = rec["sheet_data"]
        feat = self.featurizer.featurize(
            sd["cells"], sd.get("row_heights"), sd.get("col_widths")
        )
        H_orig, W_orig = feat.shape[:2]
        feat_padded = _pad_or_crop(feat, self.max_rows, self.max_cols)
        feat_t = torch.from_numpy(feat_padded).permute(2, 0, 1)

        meta = {
            "file": rec["file"],
            "sheet": sd["name"],
            "orig_size": torch.tensor([H_orig, W_orig]),
        }
        return feat_t, meta


def collate_fn(batch):
    """Custom collate: keep variable-length targets as a list."""
    feats, targets = zip(*batch)
    return list(feats), list(targets)


def build_dataloader(
    annotation_file: str,
    max_rows: int,
    max_cols: int,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 4,
    augment: bool = False,
) -> DataLoader:
    ds = SpreadsheetDataset(
        annotation_file=annotation_file,
        max_rows=max_rows,
        max_cols=max_cols,
        augment=augment,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )