"""
Table Masking & Extraction Module
==================================
Post-processing utilities for converting model detections into:

1. **Table Masks** — binary cell-level masks (H×W bool array per table)
2. **Table Extraction** — structured table content as nested lists or DataFrames
3. **Uncertainty Scoring** — six uncertainty measures from the TableSense paper
   for active learning / confidence filtering
4. **Visualization** — annotated HTML or ASCII art for quick inspection

Box coordinate convention: (x1, y1, x2, y2) = (col_min, row_min, col_max, row_max)
Indices are in cell space (0-based).
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class DetectedTable:
    """Represents a single detected table on a spreadsheet sheet."""
    row_min: int          # 0-based, inclusive
    col_min: int          # 0-based, inclusive
    row_max: int          # 0-based, inclusive
    col_max: int          # 0-based, inclusive
    score: float          # detection confidence score [0,1]
    mask: Optional[np.ndarray] = field(default=None, repr=False)  # (H, W) bool
    content: Optional[List[List[str]]] = None   # extracted cell values
    uncertainty: Optional[float] = None

    @property
    def num_rows(self) -> int:
        return self.row_max - self.row_min + 1

    @property
    def num_cols(self) -> int:
        return self.col_max - self.col_min + 1

    @property
    def cell_range(self) -> str:
        """Excel-style cell range string."""
        return f"R{self.row_min+1}C{self.col_min+1}:R{self.row_max+1}C{self.col_max+1}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("mask", None)   # non-serializable
        d["cell_range"] = self.cell_range
        return d


@dataclass
class SheetDetectionResult:
    """All detection results for a single sheet."""
    file: str
    sheet: str
    sheet_rows: int
    sheet_cols: int
    tables: List[DetectedTable] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "sheet": self.sheet,
            "sheet_rows": self.sheet_rows,
            "sheet_cols": self.sheet_cols,
            "tables": [t.to_dict() for t in self.tables],
        }


# ---------------------------------------------------------------------------
# Mask generation
# ---------------------------------------------------------------------------

def boxes_to_masks(
    boxes: List[List[float]],
    sheet_rows: int,
    sheet_cols: int,
) -> List[np.ndarray]:
    """
    Convert bounding boxes to binary cell-level masks.

    Args:
        boxes:       list of [x1, y1, x2, y2] (col_min, row_min, col_max, row_max)
        sheet_rows:  total rows in the sheet
        sheet_cols:  total cols in the sheet

    Returns:
        List of boolean numpy arrays of shape (sheet_rows, sheet_cols)
    """
    masks = []
    for box in boxes:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        col_min = max(0, min(x1, sheet_cols - 1))
        row_min = max(0, min(y1, sheet_rows - 1))
        col_max = max(0, min(x2 - 1, sheet_cols - 1))
        row_max = max(0, min(y2 - 1, sheet_rows - 1))

        mask = np.zeros((sheet_rows, sheet_cols), dtype=bool)
        if row_max >= row_min and col_max >= col_min:
            mask[row_min:row_max + 1, col_min:col_max + 1] = True
        masks.append(mask)
    return masks


def combine_masks(masks: List[np.ndarray]) -> np.ndarray:
    """Combine multiple table masks into a single integer-labeled mask."""
    if not masks:
        return np.zeros((0, 0), dtype=np.int32)
    combined = np.zeros(masks[0].shape, dtype=np.int32)
    for i, m in enumerate(masks, start=1):
        combined[m] = i
    return combined


# ---------------------------------------------------------------------------
# Uncertainty scoring (TableSense active learning metrics)
# ---------------------------------------------------------------------------

def compute_uncertainty_scores(
    pred_boxes: List[List[float]],
    pred_scores: List[float],
    pred_seg_masks: Optional[List[np.ndarray]],   # from mask head
    sheet_rows: int,
    sheet_cols: int,
    cell_nonempty: Optional[np.ndarray] = None,   # (H, W) bool
) -> Dict[str, float]:
    """
    Compute the six uncertainty measures from the TableSense paper.

    Returns a dict with an overall 'uncertainty' score (L2 norm of 6 measures).
    """
    n = len(pred_boxes)
    measures = {}

    # 1. Classification uncertainty: 1 - avg_confidence
    if pred_scores:
        measures["cls_uncertainty"] = 1.0 - float(np.mean(pred_scores))
    else:
        measures["cls_uncertainty"] = 1.0

    # 2. Segmentation / detection mask mismatch (IoU between them)
    if pred_seg_masks and pred_boxes:
        seg_combined = np.zeros((sheet_rows, sheet_cols), dtype=bool)
        for m in pred_seg_masks:
            if m.shape == (sheet_rows, sheet_cols):
                seg_combined |= m

        det_combined = np.zeros((sheet_rows, sheet_cols), dtype=bool)
        for box in pred_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            det_combined[max(0,y1):min(sheet_rows,y2), max(0,x1):min(sheet_cols,x2)] = True

        inter = (seg_combined & det_combined).sum()
        union = (seg_combined | det_combined).sum()
        iou   = inter / (union + 1e-9)
        measures["seg_det_mismatch"] = 1.0 - float(iou)
    else:
        measures["seg_det_mismatch"] = 0.0

    # 3. Table-level sparsity (fraction of blank cells in detected region)
    if cell_nonempty is not None and pred_boxes:
        sparsities = []
        for box in pred_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            region = cell_nonempty[max(0,y1):min(sheet_rows,y2), max(0,x1):min(sheet_cols,x2)]
            if region.size > 0:
                sparsities.append(1.0 - region.mean())
        measures["table_sparsity"] = float(np.min(sparsities)) if sparsities else 0.0
    else:
        measures["table_sparsity"] = 0.0

    # 4. Overlapping regions indicator (1 if any two boxes overlap)
    overlap = 0.0
    if n >= 2:
        from utils.metrics import compute_iou
        for i in range(n):
            for j in range(i + 1, n):
                if compute_iou(pred_boxes[i], pred_boxes[j]) > 0.0:
                    overlap = 1.0
                    break
            if overlap:
                break
    measures["overlap_indicator"] = overlap

    # 5. Boundary mismatch: any detected boundary lands on an empty row/col
    boundary_mismatch = 0.0
    if cell_nonempty is not None and pred_boxes:
        for box in pred_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            # Check if the boundary row/col is fully empty
            for r in [max(0, y1), min(sheet_rows - 1, y2 - 1)]:
                if r < sheet_rows and not cell_nonempty[r, :].any():
                    boundary_mismatch = 1.0
                    break
            if boundary_mismatch:
                break
    measures["boundary_mismatch"] = boundary_mismatch

    # 6. Out-of-region coverage: fraction of non-blank cells NOT in any table
    if cell_nonempty is not None and pred_boxes:
        in_region = np.zeros((sheet_rows, sheet_cols), dtype=bool)
        for box in pred_boxes:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            in_region[max(0,y1):min(sheet_rows,y2), max(0,x1):min(sheet_cols,x2)] = True
        total_nonempty = cell_nonempty.sum()
        outside_nonempty = (cell_nonempty & ~in_region).sum()
        measures["outside_coverage"] = float(outside_nonempty / (total_nonempty + 1e-9))
    else:
        measures["outside_coverage"] = 0.0

    # Overall uncertainty = L2 norm of the 6 measures
    vec = np.array(list(measures.values()))
    measures["uncertainty"] = float(np.linalg.norm(vec))

    return measures


# ---------------------------------------------------------------------------
# Table content extraction
# ---------------------------------------------------------------------------

def extract_table_content(
    cells_2d: List[List[Any]],   # sheet cells (row-major, CellInfo objects)
    table: DetectedTable,
) -> List[List[str]]:
    """
    Extract raw cell values for a detected table region.
    Returns a 2D list of strings.
    """
    content = []
    for r in range(table.row_min, table.row_max + 1):
        row_data = []
        for c in range(table.col_min, table.col_max + 1):
            try:
                val = cells_2d[r][c].value if hasattr(cells_2d[r][c], "value") else str(cells_2d[r][c])
                row_data.append(val or "")
            except (IndexError, AttributeError):
                row_data.append("")
        content.append(row_data)
    return content


def extract_all_tables(
    cells_2d: List[List[Any]],
    tables: List[DetectedTable],
) -> List[DetectedTable]:
    """Mutates tables in-place, adding content field."""
    for t in tables:
        t.content = extract_table_content(cells_2d, t)
    return tables


def table_to_dataframe(table: DetectedTable):
    """
    Convert a DetectedTable to a pandas DataFrame.
    First row is used as header if it looks like a header row.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas is required for DataFrame export: pip install pandas")

    if not table.content:
        return pd.DataFrame()

    # Simple heuristic: first row is header if it has no numeric cells
    first_row = table.content[0]
    is_header = all(not _looks_numeric(v) for v in first_row if v.strip())

    if is_header and len(table.content) > 1:
        df = pd.DataFrame(table.content[1:], columns=first_row)
    else:
        df = pd.DataFrame(table.content)

    return df


def _looks_numeric(val: str) -> bool:
    try:
        float(val.replace(",", "").replace("%", "").strip())
        return True
    except (ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# Detection result processing
# ---------------------------------------------------------------------------

def process_detections(
    boxes: List[List[float]],
    scores: List[float],
    seg_masks: Optional[List[np.ndarray]],
    cells_2d: List[List[Any]],
    sheet_name: str,
    file_path: str,
    score_thresh: float = 0.5,
) -> SheetDetectionResult:
    """
    Full post-processing pipeline:
      1. Filter by score
      2. Convert boxes to DetectedTable objects
      3. Generate cell-level masks
      4. Extract content
      5. Compute uncertainty scores

    Args:
        boxes:        list of [x1,y1,x2,y2] detections
        scores:       corresponding confidence scores
        seg_masks:    cell-level segmentation masks from mask head
        cells_2d:     sheet cells (2D list of CellInfo)
        sheet_name:   name of the sheet
        file_path:    path to source file
        score_thresh: minimum confidence to include

    Returns:
        SheetDetectionResult
    """
    H = len(cells_2d)
    W = max((len(r) for r in cells_2d), default=0)

    # Build nonempty map
    cell_nonempty = np.array(
        [[bool(cells_2d[r][c].value.strip()) if c < len(cells_2d[r]) else False
          for c in range(W)] for r in range(H)],
        dtype=bool,
    )

    # Filter by score
    kept = [(b, s, (seg_masks[i] if seg_masks and i < len(seg_masks) else None))
            for i, (b, s) in enumerate(zip(boxes, scores))
            if s >= score_thresh]

    tables = []
    kept_boxes = [k[0] for k in kept]
    kept_scores = [k[1] for k in kept]
    kept_segs  = [k[2] for k in kept]

    # Uncertainty scores
    uncertainty_info = compute_uncertainty_scores(
        kept_boxes, kept_scores, [s for s in kept_segs if s is not None],
        H, W, cell_nonempty,
    )
    overall_uncertainty = uncertainty_info.get("uncertainty", 0.0)

    for box, score, seg_mask in kept:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        col_min = max(0, min(x1, W - 1))
        row_min = max(0, min(y1, H - 1))
        col_max = max(0, min(x2 - 1, W - 1))
        row_max = max(0, min(y2 - 1, H - 1))

        if row_max < row_min or col_max < col_min:
            continue

        # Build or use provided mask
        if seg_mask is not None and seg_mask.shape == (H, W):
            mask = seg_mask
        else:
            mask = np.zeros((H, W), dtype=bool)
            mask[row_min:row_max + 1, col_min:col_max + 1] = True

        dt = DetectedTable(
            row_min=row_min,
            col_min=col_min,
            row_max=row_max,
            col_max=col_max,
            score=float(score),
            mask=mask,
            uncertainty=overall_uncertainty,
        )
        dt.content = extract_table_content(cells_2d, dt)
        tables.append(dt)

    # Sort by top-left position
    tables.sort(key=lambda t: (t.row_min, t.col_min))

    return SheetDetectionResult(
        file=file_path,
        sheet=sheet_name,
        sheet_rows=H,
        sheet_cols=W,
        tables=tables,
    )


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def to_ascii(result: SheetDetectionResult, max_rows: int = 50, max_cols: int = 80) -> str:
    """
    Render a simple ASCII visualization of detected table regions.
    Each table is marked with its 1-based index.
    """
    H = min(result.sheet_rows, max_rows)
    W = min(result.sheet_cols, max_cols)
    grid = [["." for _ in range(W)] for _ in range(H)]

    for i, t in enumerate(result.tables):
        symbol = str(i + 1) if i < 9 else "+"
        for r in range(t.row_min, min(t.row_max + 1, H)):
            for c in range(t.col_min, min(t.col_max + 1, W)):
                grid[r][c] = symbol

    lines = ["  " + "".join(f"{c % 10}" for c in range(W))]
    for r, row in enumerate(grid):
        lines.append(f"{r:2d}|{''.join(row)}")
    return "\n".join(lines)


def to_html_report(result: SheetDetectionResult) -> str:
    """Generate an HTML summary of detected tables."""
    import html as html_mod
    tables_html = ""
    for i, t in enumerate(result.tables):
        rows_html = ""
        if t.content:
            for r_idx, row in enumerate(t.content):
                tag = "th" if r_idx == 0 else "td"
                cells_html = "".join(f"<{tag}>{html_mod.escape(str(v))}</{tag}>" for v in row)
                rows_html += f"<tr>{cells_html}</tr>\n"

        tables_html += f"""
        <div class="table-section">
          <h3>Table {i+1}: {t.cell_range} (score={t.score:.3f})</h3>
          <p>{t.num_rows} rows × {t.num_cols} cols</p>
          <div class="table-wrapper">
            <table border="1" cellpadding="4" cellspacing="0">
              {rows_html}
            </table>
          </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Table Detection Report — {result.sheet}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 20px; }}
    h1 {{ color: #333; }}
    h3 {{ color: #0066cc; }}
    .table-section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
    .table-wrapper {{ overflow-x: auto; }}
    table {{ border-collapse: collapse; font-size: 12px; }}
    th {{ background: #e8f0fe; }}
    td, th {{ padding: 4px 8px; }}
    .meta {{ color: #666; font-size: 13px; }}
  </style>
</head>
<body>
  <h1>Table Detection Report</h1>
  <p class="meta">File: {result.file} | Sheet: {result.sheet} | Tables detected: {len(result.tables)}</p>
  {tables_html}
</body>
</html>"""


def save_results_json(results: List[SheetDetectionResult], output_path: str):
    """Save all detection results to JSON."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    data = [r.to_dict() for r in results]
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"Results saved → {output_path}")