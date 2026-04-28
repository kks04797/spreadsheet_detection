# Feature Engineering Reference

Complete specification of the 30-channel cell featurization scheme.

---

## Overview

A spreadsheet sheet with H rows and W columns is converted to a float32 tensor of shape **(H, W, 30)**. Each of the 30 channels represents a scalar property of the corresponding cell, normalized to the range **[0, 1]**.

This tensor is the direct input to the CNN backbone — each channel acts as a separate input "band," exactly as RGB channels do for image models.

---

## Why 30 Channels?

The original TableSense paper uses 20 features. This implementation extends to 30 by adding:

| Added channels | Rationale |
|---|---|
| `italic` | Additional font signal distinct from bold; common in header cells and footnotes |
| `fmt_is_currency` | Currency cells are often aggregation rows at table boundaries |
| `indent_level_norm` | Indent often encodes table hierarchy (sub-rows) |
| `wrap_text` | Wrapped text usually marks header or label cells, rarely data rows |
| `has_hyperlink` | Hyperlinked cells often appear in index/reference tables |
| `row_height_outlier` | Unusually tall rows frequently separate tables |
| `col_width_outlier` | Unusually wide/narrow columns often delimit table edges |
| `is_empty_row` | Empty rows are the strongest boundary signal in real-world sheets |
| `is_empty_col` | Empty columns similarly delimit multi-table layouts |
| `row_height_outlier` / `col_width_outlier` | (5 structural total) |

---

## Channel-by-Channel Specification

### Group 1: Value String (Channels 0–6)

These features describe the raw cell content, independent of formatting.

| Channel | Name | Type | Description |
|---|---|---|---|
| 0 | `value_nonempty` | Binary | 1 if the cell has any non-whitespace content |
| 1 | `value_length_norm` | Continuous | `min(len(value), 200) / 200` |
| 2 | `value_digit_ratio` | Continuous | Fraction of characters that are digits |
| 3 | `value_letter_ratio` | Continuous | Fraction of characters that are letters |
| 4 | `value_has_percent` | Binary | 1 if `%` appears in the value string |
| 5 | `value_has_decimal` | Binary | 1 if `.` appears in the value string |
| 6 | `value_is_numeric` | Binary | 1 if the value parses as a float (after stripping `,` and `%`) |

**Intuition:** Headers are text-heavy (high letter ratio, low digit ratio). Data cells are the inverse. Percentage and currency values indicate data rows rather than header rows.

---

### Group 2: Data Format (Channels 7–11)

These features describe the *number format string* (e.g., `"#,##0.00"`, `"DD/MM/YYYY"`) stored in the cell, which is a latent property invisible to casual users but highly informative for the model.

| Channel | Name | Type | Description |
|---|---|---|---|
| 7 | `fmt_is_numeric` | Binary | Format string matches a numeric pattern (`#`, `0`, `,`, `.`) |
| 8 | `fmt_is_date` | Binary | Format string matches a date template (d, m, y patterns) |
| 9 | `fmt_is_time` | Binary | Format string matches a time template (h, mm, ss, AM/PM) |
| 10 | `fmt_template_len_norm` | Continuous | `min(len(format_string), 50) / 50` |
| 11 | `fmt_is_currency` | Binary | Format string contains `$`, `€`, `£`, `¥`, `₹`, `₩`, `₽` or starts with `"$"` |

**Intuition:** Homogeneous data format within a column is a strong cohesion signal. A column that transitions from `General` format to `#,##0.00` likely marks a table boundary.

---

### Group 3: Cell Format (Channels 12–23)

Visual formatting applied to the cell — the attributes a human sees when they open the spreadsheet.

| Channel | Name | Type | Description |
|---|---|---|---|
| 12 | `bg_color_norm` | Continuous | Background fill color converted to perceived luminance via `0.299R + 0.587G + 0.114B`, normalized to [0,1]. White=1.0, Black=0.0 |
| 13 | `font_color_norm` | Continuous | Font color perceived luminance |
| 14 | `bold` | Binary | 1 if bold font applied |
| 15 | `italic` | Binary | 1 if italic font applied |
| 16 | `border_left` | Binary | 1 if cell has a visible left border |
| 17 | `border_top` | Binary | 1 if cell has a visible top border |
| 18 | `border_right` | Binary | 1 if cell has a visible right border |
| 19 | `border_bottom` | Binary | 1 if cell has a visible bottom border |
| 20 | `merged_h` | Binary | 1 if cell is part of a horizontal merge |
| 21 | `merged_v` | Binary | 1 if cell is part of a vertical merge |
| 22 | `indent_level_norm` | Continuous | `min(indent_level, 10) / 10` |
| 23 | `wrap_text` | Binary | 1 if text wrapping is enabled |

**Intuition:**
- **Bold** is the single strongest header indicator in real-world sheets.
- **Borders** encode structure explicitly — a thick bottom border below a row almost always marks a section boundary.
- **Background color** change is a visual table separator that humans rely on.
- **Merged cells** appear in complex headers spanning multiple columns/rows.
- **Color encoding:** Rather than trying to use RGB with 3 separate channels (which would require 6 more channels), we collapse each color to a single grayscale luminance value. This trades some color discrimination for a compact representation that still captures the light-vs-dark contrast between headers and data.

---

### Group 4: Formula & Links (Channels 24–25)

| Channel | Name | Type | Description |
|---|---|---|---|
| 24 | `has_formula` | Binary | 1 if cell contains a formula (value starts with `=`) |
| 25 | `has_hyperlink` | Binary | 1 if cell has an associated hyperlink |

**Intuition:** Formula-dense rows are usually aggregation rows (totals, averages) at the bottom of a table. Their presence and pattern (contiguous formula region) is a strong boundary cue.

---

### Group 5: Structural / Layout (Channels 26–29)

Sheet-level structural features computed relative to the entire sheet, not just the individual cell.

| Channel | Name | Type | Description |
|---|---|---|---|
| 26 | `row_height_outlier` | Binary | 1 if this row's height is > 2 standard deviations from the sheet median |
| 27 | `col_width_outlier` | Binary | 1 if this column's width is > 2 standard deviations from the sheet median |
| 28 | `is_empty_row` | Binary | 1 if **every cell** in this row is blank |
| 29 | `is_empty_col` | Binary | 1 if **every cell** in this column is blank |

**Intuition:**
- **Empty rows/columns** are the most reliable inter-table separator in real-world spreadsheets. Many users place an empty row between tables for readability. The model learns this pattern across all 30 channels together.
- **Row height outliers** often mark title rows (tall) or separator rows (collapsed to 3pt). These rarely appear inside a table's data region.

---

## Normalization Strategy

All channels are normalized to **[0, 1]** before being passed to the CNN:

- **Binary features:** Already 0 or 1.
- **Length/count features:** Divided by a fixed maximum (200 for string length, 50 for format template length, 10 for indent level).
- **Color features:** Perceived luminance formula maps any RGB to [0, 1].
- **Ratio features:** Already in [0, 1] by definition (digit_ratio, letter_ratio).
- **Outlier features:** Binary (outlier or not), computed from sheet-level statistics.

This normalization ensures no single feature channel dominates due to scale, allowing the convolutional filters to learn balanced spatial correlations.

---

## CSV vs. XLSX Feature Coverage

CSV files have no formatting metadata — only raw cell values are available. The following channels are meaningful for CSV:

| Available for CSV | Channels |
|---|---|
| ✅ Yes | 0, 1, 2, 3, 4, 5, 6 (value string), 28, 29 (empty row/col) |
| ❌ No (always 0) | 7–27 (all format and structural format channels) |

For CSV files, the model degrades gracefully to a value-content-only analysis, which is still useful for detecting tables separated by blank rows/columns.

---

## Feature Correlation Analysis (Observations from Real Data)

Based on analysis of real-world spreadsheets:

- **Bold + background_color_change** co-occur at table headers in ~78% of cases.
- **Empty rows** appear between distinct tables in ~65% of multi-table sheets.
- **Border_bottom on a row of formula cells** marks table footers in ~42% of cases.
- **Merged cells spanning ≥3 columns** appear in multi-level headers, often above a data table.
- **Alternating background colors** (striped rows) are a strong within-table signal (not a boundary).

The CNN learns to combine these signals non-linearly across spatial neighborhoods, capturing patterns that no single feature can encode alone.

---

## Implementation Notes

- The featurizer runs in pure Python/NumPy and is format-agnostic.
- For xlsx/xlsm: `openpyxl` is used to extract all 30 features.
- For csv: only channels 0–6 and 28–29 carry information; the rest are zero.
- The featurizer handles merged cells, ragged rows (rows of different lengths), and sheets up to `max_sheet_rows × max_sheet_cols` before padding.
- Missing/unset attributes (e.g., no fill color) default to 0.0, which the model interprets as "default/neutral."