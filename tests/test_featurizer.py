"""
Tests for utils/featurizer.py
"""

import numpy as np
import pytest

from utils.featurizer import (
    CellInfo,
    CellFeaturizer,
    NUM_FEATURE_CHANNELS,
    _color_to_float,
    _is_numeric,
    _fmt_is_date,
    _fmt_is_time,
    _fmt_is_numeric,
    _fmt_is_currency,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def make_cell(
    value="",
    data_format="",
    bg_color=None,
    font_color=None,
    bold=False,
    italic=False,
    border_left=False,
    border_top=False,
    border_right=False,
    border_bottom=False,
    merged_h=False,
    merged_v=False,
    indent=0,
    wrap_text=False,
    has_formula=False,
    has_hyperlink=False,
) -> CellInfo:
    ci = CellInfo()
    ci.value       = value
    ci.data_format = data_format
    ci.bg_color    = bg_color
    ci.font_color  = font_color
    ci.bold        = bold
    ci.italic      = italic
    ci.border_left   = border_left
    ci.border_top    = border_top
    ci.border_right  = border_right
    ci.border_bottom = border_bottom
    ci.merged_h    = merged_h
    ci.merged_v    = merged_v
    ci.indent      = indent
    ci.wrap_text   = wrap_text
    ci.has_formula = has_formula
    ci.has_hyperlink = has_hyperlink
    return ci


def make_grid(rows, cols, fill_fn=None) -> list:
    """Create a 2D grid of CellInfo objects."""
    return [
        [fill_fn(r, c) if fill_fn else make_cell() for c in range(cols)]
        for r in range(rows)
    ]


# ---------------------------------------------------------------------------
# _color_to_float
# ---------------------------------------------------------------------------

class TestColorToFloat:
    def test_empty_returns_zero(self):
        assert _color_to_float(None) == 0.0
        assert _color_to_float("") == 0.0

    def test_white(self):
        assert _color_to_float("FFFFFF") == pytest.approx(1.0, abs=1e-3)

    def test_black(self):
        assert _color_to_float("000000") == pytest.approx(0.0, abs=1e-3)

    def test_argb_strip_alpha(self):
        # FF prefix (alpha) should be stripped
        val = _color_to_float("FFFFFFFF")
        assert val == pytest.approx(1.0, abs=1e-3)

    def test_red(self):
        # Pure red: R=255, G=0, B=0 → luminance ≈ 0.299
        val = _color_to_float("FF0000")
        assert 0.28 < val < 0.32

    def test_invalid_returns_zero(self):
        assert _color_to_float("ZZZZZZ") == 0.0
        assert _color_to_float("123")    == 0.0


# ---------------------------------------------------------------------------
# _is_numeric
# ---------------------------------------------------------------------------

class TestIsNumeric:
    def test_integer(self):
        assert _is_numeric("42") is True

    def test_float(self):
        assert _is_numeric("3.14") is True

    def test_negative(self):
        assert _is_numeric("-100.5") is True

    def test_with_comma(self):
        assert _is_numeric("1,234.56") is True

    def test_percentage(self):
        assert _is_numeric("75%") is True

    def test_text(self):
        assert _is_numeric("hello") is False

    def test_empty(self):
        assert _is_numeric("") is False

    def test_mixed(self):
        assert _is_numeric("12abc") is False


# ---------------------------------------------------------------------------
# Format detection helpers
# ---------------------------------------------------------------------------

class TestFormatDetectors:
    def test_numeric_format(self):
        assert _fmt_is_numeric("#,##0.00") is True
        assert _fmt_is_numeric("0.00%")   is True
        assert _fmt_is_numeric("General") is False

    def test_date_format(self):
        assert _fmt_is_date("DD/MM/YYYY") is True
        assert _fmt_is_date("YYYY-MM-DD") is True
        assert _fmt_is_date("General")    is False

    def test_time_format(self):
        assert _fmt_is_time("HH:MM")      is True
        assert _fmt_is_time("h:mm AM/PM") is True
        assert _fmt_is_time("General")    is False

    def test_currency_format(self):
        assert _fmt_is_currency('"$"#,##0.00') is True
        assert _fmt_is_currency("€#,##0")      is True
        assert _fmt_is_currency("General")      is False

    def test_empty_format(self):
        assert _fmt_is_numeric("") is False
        assert _fmt_is_date("")    is False
        assert _fmt_is_time("")    is False
        assert _fmt_is_currency("") is False


# ---------------------------------------------------------------------------
# CellFeaturizer
# ---------------------------------------------------------------------------

class TestCellFeaturizer:
    def setup_method(self):
        self.featurizer = CellFeaturizer()

    def test_output_shape(self):
        grid = make_grid(5, 8)
        feat = self.featurizer.featurize(grid)
        assert feat.shape == (5, 8, NUM_FEATURE_CHANNELS)

    def test_output_dtype(self):
        grid = make_grid(3, 4)
        feat = self.featurizer.featurize(grid)
        assert feat.dtype == np.float32

    def test_empty_cell_all_zeros(self):
        grid = [[make_cell()]]
        feat = self.featurizer.featurize(grid)
        # Channel 0 (value_nonempty) should be 0 for empty cell
        assert feat[0, 0, 0] == 0.0

    def test_nonempty_cell(self):
        grid = [[make_cell(value="hello")]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 0] == 1.0   # nonempty
        assert feat[0, 0, 3] > 0.0    # letter ratio

    def test_numeric_value(self):
        grid = [[make_cell(value="1234.56")]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 6] == 1.0   # is_numeric

    def test_percent_in_value(self):
        grid = [[make_cell(value="75%")]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 4] == 1.0   # has_percent

    def test_bold_flag(self):
        grid = [[make_cell(bold=True)]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 14] == 1.0

    def test_border_flags(self):
        grid = [[make_cell(border_left=True, border_top=True)]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 16] == 1.0  # border_left
        assert feat[0, 0, 17] == 1.0  # border_top
        assert feat[0, 0, 18] == 0.0  # border_right (not set)

    def test_merged_cell(self):
        grid = [[make_cell(merged_h=True, merged_v=False)]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 20] == 1.0  # merged_h
        assert feat[0, 0, 21] == 0.0  # merged_v

    def test_formula_flag(self):
        grid = [[make_cell(has_formula=True)]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 24] == 1.0

    def test_empty_row_flag(self):
        # Row 0 is all empty, row 1 has content
        grid = [
            [make_cell(), make_cell()],
            [make_cell(value="data"), make_cell()],
        ]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 28] == 1.0   # is_empty_row for row 0
        assert feat[1, 0, 28] == 0.0   # row 1 not empty

    def test_empty_col_flag(self):
        grid = [
            [make_cell(value="data"), make_cell()],
            [make_cell(value="more"), make_cell()],
        ]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 29] == 0.0   # col 0 not empty
        assert feat[0, 1, 29] == 1.0   # col 1 empty

    def test_row_height_outlier(self):
        grid = make_grid(3, 2)
        # Row 2 has a very different height
        row_heights = [15.0, 15.0, 150.0]
        col_widths  = [8.0, 8.0]
        feat = self.featurizer.featurize(grid, row_heights, col_widths)
        assert feat[2, 0, 26] == 1.0   # row_height_outlier
        assert feat[0, 0, 26] == 0.0   # normal row

    def test_value_length_normalized(self):
        val = "A" * 100
        grid = [[make_cell(value=val)]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 1] == pytest.approx(100 / 200, abs=1e-6)

    def test_color_encoding(self):
        grid = [[make_cell(bg_color="FFFFFF", font_color="000000")]]
        feat = self.featurizer.featurize(grid)
        assert feat[0, 0, 12] == pytest.approx(1.0, abs=1e-3)   # white bg
        assert feat[0, 0, 13] == pytest.approx(0.0, abs=1e-3)   # black font

    def test_all_channels_in_range(self):
        """All feature values should be in [0, 1]."""
        def varied_cell(r, c):
            return make_cell(
                value=f"cell_{r}_{c}",
                bold=(r % 2 == 0),
                border_left=(c % 2 == 0),
                border_top=True,
                has_formula=(r == 0),
                bg_color="4472C4" if r == 0 else None,
            )
        grid = make_grid(10, 10, varied_cell)
        feat = self.featurizer.featurize(grid)
        assert feat.min() >= 0.0
        assert feat.max() <= 1.0

    def test_different_grid_sizes(self):
        for H, W in [(1, 1), (5, 5), (50, 30), (100, 50)]:
            grid = make_grid(H, W)
            feat = self.featurizer.featurize(grid)
            assert feat.shape == (H, W, NUM_FEATURE_CHANNELS)

    def test_ragged_rows_handled(self):
        """Rows of different lengths should not crash."""
        grid = [
            [make_cell(value="a"), make_cell(value="b"), make_cell(value="c")],
            [make_cell(value="x")],  # shorter row
            [make_cell(), make_cell()],
        ]
        feat = self.featurizer.featurize(grid)
        assert feat.shape[2] == NUM_FEATURE_CHANNELS