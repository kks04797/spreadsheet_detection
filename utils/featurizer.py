"""
Cell Featurization Module
=========================
Implements the 30-channel cell featurization scheme, extending the
original TableSense 20-feature set with additional structural and
contextual features for improved table boundary detection.

Feature channels (in order):
  [0]  value_nonempty         — cell has content
  [1]  value_length_norm      — normalized string length
  [2]  value_digit_ratio      — fraction of digit characters
  [3]  value_letter_ratio     — fraction of letter characters
  [4]  value_has_percent      — contains '%'
  [5]  value_has_decimal      — contains '.'
  [6]  value_is_numeric       — parseable as number
  [7]  fmt_is_numeric         — data format matches numeric template
  [8]  fmt_is_date            — data format matches date template
  [9]  fmt_is_time            — data format matches time template
  [10] fmt_template_len_norm  — normalized length of format template
  [11] fmt_is_currency        — data format is currency
  [12] bg_color_norm          — normalized background color (grayscale proxy)
  [13] font_color_norm        — normalized font color
  [14] bold                   — bold font applied
  [15] italic                 — italic font applied
  [16] border_left            — has left border
  [17] border_top             — has top border
  [18] border_right           — has right border
  [19] border_bottom          — has bottom border
  [20] merged_h               — horizontally merged
  [21] merged_v               — vertically merged
  [22] indent_level_norm      — normalized indent level
  [23] wrap_text              — text wrapping enabled
  [24] has_formula            — cell contains formula
  [25] has_hyperlink          — cell contains hyperlink
  [26] row_height_outlier     — row height is an outlier vs sheet median
  [27] col_width_outlier      — column width is an outlier vs sheet median
  [28] is_empty_row           — entire row is empty
  [29] is_empty_col           — entire column is empty
"""

import re
import csv
import io
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_FEATURE_CHANNELS = 30
MAX_STRING_LENGTH = 200   # clip for normalization
MAX_TEMPLATE_LENGTH = 50
MAX_INDENT = 10

DATE_PATTERNS = re.compile(
    r"(d{1,4}|m{1,4}|y{2,4}|yyyy|mmm|ddd|"
    r"dd?/mm?/yy(?:yy)?|mm?/dd?/yy(?:yy)?|yy(?:yy)?-mm?-dd?)",
    re.IGNORECASE,
)
TIME_PATTERNS = re.compile(r"h{1,2}:mm|ss|am/pm|AM/PM", re.IGNORECASE)
NUMERIC_PATTERNS = re.compile(r"[#0,.]+(%)?")
CURRENCY_SYMBOLS = set("$€£¥₹₩₽")


def _color_to_float(color_str: Optional[str]) -> float:
    """Convert hex color string like 'FF0000' or 'FFFF0000' to [0,1] grayscale."""
    if not color_str:
        return 0.0
    # Strip alpha channel if present (ARGB → RGB)
    s = color_str.lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) != 6:
        return 0.0
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        # Perceived luminance
        return (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    except ValueError:
        return 0.0


def _is_numeric(val: str) -> bool:
    try:
        float(val.replace(",", "").replace("%", "").strip())
        return True
    except (ValueError, AttributeError):
        return False


def _fmt_is_numeric(fmt: str) -> bool:
    return bool(NUMERIC_PATTERNS.search(fmt)) if fmt else False


def _fmt_is_date(fmt: str) -> bool:
    return bool(DATE_PATTERNS.search(fmt)) if fmt else False


def _fmt_is_time(fmt: str) -> bool:
    return bool(TIME_PATTERNS.search(fmt)) if fmt else False


def _fmt_is_currency(fmt: str) -> bool:
    if not fmt:
        return False
    return any(c in fmt for c in CURRENCY_SYMBOLS) or fmt.startswith('"$"')


# ---------------------------------------------------------------------------
# Sheet-level cell info container
# ---------------------------------------------------------------------------

class CellInfo:
    """Lightweight struct holding all relevant attributes of one cell."""
    __slots__ = [
        "value", "data_format", "bg_color", "font_color",
        "bold", "italic",
        "border_left", "border_top", "border_right", "border_bottom",
        "merged_h", "merged_v",
        "indent", "wrap_text",
        "has_formula", "has_hyperlink",
    ]

    def __init__(self):
        self.value: str = ""
        self.data_format: str = ""
        self.bg_color: Optional[str] = None
        self.font_color: Optional[str] = None
        self.bold: bool = False
        self.italic: bool = False
        self.border_left: bool = False
        self.border_top: bool = False
        self.border_right: bool = False
        self.border_bottom: bool = False
        self.merged_h: bool = False
        self.merged_v: bool = False
        self.indent: int = 0
        self.wrap_text: bool = False
        self.has_formula: bool = False
        self.has_hyperlink: bool = False


# ---------------------------------------------------------------------------
# Featurizer
# ---------------------------------------------------------------------------

class CellFeaturizer:
    """
    Converts a 2D grid of CellInfo objects into a float32 tensor of shape
    (H, W, NUM_FEATURE_CHANNELS).
    """

    def featurize(
        self,
        cells: List[List[CellInfo]],
        row_heights: Optional[List[float]] = None,
        col_widths: Optional[List[float]] = None,
    ) -> np.ndarray:
        """
        Args:
            cells:       2D list [row][col] of CellInfo
            row_heights: Optional list of row heights (len == H)
            col_widths:  Optional list of column widths (len == W)

        Returns:
            numpy array of shape (H, W, 30), dtype float32
        """
        H = len(cells)
        W = max(len(row) for row in cells) if cells else 0

        feat = np.zeros((H, W, NUM_FEATURE_CHANNELS), dtype=np.float32)

        # Pre-compute sheet-level statistics for outlier detection
        rh_arr = np.array(row_heights, dtype=np.float32) if row_heights else np.ones(H)
        cw_arr = np.array(col_widths, dtype=np.float32) if col_widths else np.ones(W)
        rh_median = np.median(rh_arr) if len(rh_arr) else 1.0
        cw_median = np.median(cw_arr) if len(cw_arr) else 1.0
        rh_std = np.std(rh_arr) + 1e-6
        cw_std = np.std(cw_arr) + 1e-6

        # Pre-compute row/col empty flags
        empty_rows = np.zeros(H, dtype=np.float32)
        empty_cols = np.zeros(W, dtype=np.float32)

        for r, row in enumerate(cells):
            if all(not c.value.strip() for c in row):
                empty_rows[r] = 1.0

        for c_idx in range(W):
            col_vals = [
                cells[r][c_idx].value if c_idx < len(cells[r]) else ""
                for r in range(H)
            ]
            if all(not v.strip() for v in col_vals):
                empty_cols[c_idx] = 1.0

        # Fill feature tensor
        for r, row in enumerate(cells):
            rh_outlier = float(abs(rh_arr[r] - rh_median) > 2 * rh_std) if r < len(rh_arr) else 0.0
            for c_idx in range(W):
                cell = row[c_idx] if c_idx < len(row) else CellInfo()
                cw_outlier = float(abs(cw_arr[c_idx] - cw_median) > 2 * cw_std) if c_idx < len(cw_arr) else 0.0

                v = cell.value.strip() if cell.value else ""
                fmt = cell.data_format or ""

                f = feat[r, c_idx]

                # --- Value string features (0-6) ---
                f[0] = float(len(v) > 0)
                f[1] = min(len(v), MAX_STRING_LENGTH) / MAX_STRING_LENGTH
                f[2] = sum(ch.isdigit() for ch in v) / max(len(v), 1)
                f[3] = sum(ch.isalpha() for ch in v) / max(len(v), 1)
                f[4] = float("%" in v)
                f[5] = float("." in v)
                f[6] = float(_is_numeric(v))

                # --- Data format features (7-11) ---
                f[7]  = float(_fmt_is_numeric(fmt))
                f[8]  = float(_fmt_is_date(fmt))
                f[9]  = float(_fmt_is_time(fmt))
                f[10] = min(len(fmt), MAX_TEMPLATE_LENGTH) / MAX_TEMPLATE_LENGTH
                f[11] = float(_fmt_is_currency(fmt))

                # --- Cell format features (12-23) ---
                f[12] = _color_to_float(cell.bg_color)
                f[13] = _color_to_float(cell.font_color)
                f[14] = float(cell.bold)
                f[15] = float(cell.italic)
                f[16] = float(cell.border_left)
                f[17] = float(cell.border_top)
                f[18] = float(cell.border_right)
                f[19] = float(cell.border_bottom)
                f[20] = float(cell.merged_h)
                f[21] = float(cell.merged_v)
                f[22] = min(cell.indent, MAX_INDENT) / MAX_INDENT
                f[23] = float(cell.wrap_text)

                # --- Formula / link (24-25) ---
                f[24] = float(cell.has_formula)
                f[25] = float(cell.has_hyperlink)

                # --- Structural / layout (26-29) ---
                f[26] = rh_outlier
                f[27] = cw_outlier
                f[28] = empty_rows[r]
                f[29] = empty_cols[c_idx]

        return feat


# ---------------------------------------------------------------------------
# File Parsers
# ---------------------------------------------------------------------------

def parse_xlsx(path: Path) -> List[Dict[str, Any]]:
    """
    Parse an xlsx/xlsm file and return a list of sheet dicts:
      { 'name': str, 'cells': [[CellInfo]], 'row_heights': [...], 'col_widths': [...] }
    """
    try:
        import openpyxl
    except ImportError:
        raise ImportError("openpyxl is required: pip install openpyxl")

    wb = openpyxl.load_workbook(str(path), data_only=True, keep_links=False)
    sheets = []

    for ws in wb.worksheets:
        max_row = ws.max_row or 1
        max_col = ws.max_column or 1

        # Collect merged cell ranges
        merged_ranges = {}  # (row, col) -> {'h': bool, 'v': bool}
        for mr in ws.merged_cells.ranges:
            for r in range(mr.min_row, mr.max_row + 1):
                for c in range(mr.min_col, mr.max_col + 1):
                    merged_ranges[(r, c)] = {
                        "h": mr.max_col > mr.min_col,
                        "v": mr.max_row > mr.min_row,
                    }

        cells_2d = []
        for r in range(1, max_row + 1):
            row_cells = []
            for c in range(1, max_col + 1):
                xl_cell = ws.cell(row=r, column=c)
                ci = CellInfo()

                # Value
                val = xl_cell.value
                ci.value = str(val) if val is not None else ""
                ci.has_formula = ci.value.startswith("=") if ci.value else False

                # Data format
                ci.data_format = xl_cell.number_format or ""

                # Fill (background)
                fill = xl_cell.fill
                if fill and fill.fgColor and fill.fgColor.type == "rgb":
                    rgb = fill.fgColor.rgb
                    if rgb and rgb != "00000000":
                        ci.bg_color = rgb

                # Font
                font = xl_cell.font
                if font:
                    ci.bold = bool(font.bold)
                    ci.italic = bool(font.italic)
                    if font.color and font.color.type == "rgb":
                        ci.font_color = font.color.rgb
                    ci.indent = int(xl_cell.alignment.indent or 0) if xl_cell.alignment else 0

                # Borders
                border = xl_cell.border
                if border:
                    ci.border_left   = border.left   and border.left.border_style   not in (None, "none")
                    ci.border_top    = border.top    and border.top.border_style    not in (None, "none")
                    ci.border_right  = border.right  and border.right.border_style  not in (None, "none")
                    ci.border_bottom = border.bottom and border.bottom.border_style not in (None, "none")

                # Merged
                if (r, c) in merged_ranges:
                    ci.merged_h = merged_ranges[(r, c)]["h"]
                    ci.merged_v = merged_ranges[(r, c)]["v"]

                # Wrap
                if xl_cell.alignment:
                    ci.wrap_text = bool(xl_cell.alignment.wrap_text)

                # Hyperlink
                ci.has_hyperlink = xl_cell.hyperlink is not None

                row_cells.append(ci)
            cells_2d.append(row_cells)

        # Row heights (in points)
        row_heights = []
        default_rh = ws.sheet_format.defaultRowHeight or 15.0
        for r in range(1, max_row + 1):
            rd = ws.row_dimensions.get(r)
            row_heights.append(rd.height if rd and rd.height else default_rh)

        # Column widths (in character units)
        col_widths = []
        default_cw = ws.sheet_format.defaultColWidth or 8.0
        for c in range(1, max_col + 1):
            col_letter = openpyxl.utils.get_column_letter(c)
            cd = ws.column_dimensions.get(col_letter)
            col_widths.append(cd.width if cd and cd.width else default_cw)

        sheets.append({
            "name": ws.title,
            "cells": cells_2d,
            "row_heights": row_heights,
            "col_widths": col_widths,
        })

    return sheets


def parse_csv(path: Path) -> List[Dict[str, Any]]:
    """
    Parse a CSV file and return a single-sheet dict.
    CSV has no formatting, so only value-based features are meaningful.
    """
    cells_2d = []

    with open(str(path), "r", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.reader(f)
        for row in reader:
            row_cells = []
            for val in row:
                ci = CellInfo()
                ci.value = val
                row_cells.append(ci)
            cells_2d.append(row_cells)

    # Pad rows to uniform width
    if cells_2d:
        max_w = max(len(r) for r in cells_2d)
        for row in cells_2d:
            while len(row) < max_w:
                row.append(CellInfo())

    H = len(cells_2d)
    W = max((len(r) for r in cells_2d), default=0)

    return [{
        "name": path.stem,
        "cells": cells_2d,
        "row_heights": [15.0] * H,
        "col_widths": [8.0] * W,
    }]


def load_file(path: str) -> List[Dict[str, Any]]:
    """
    Auto-detect file format and return list of sheet dicts.
    """
    p = Path(path)
    suffix = p.suffix.lower()

    if suffix in (".xlsx", ".xlsm"):
        return parse_xlsx(p)
    elif suffix == ".csv":
        return parse_csv(p)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Supported: xlsx, xlsm, csv")