# Annotation Guide

How to create and manage training labels for SpreadsheetTableDetector.

---

## What to Annotate

A **table** is a contiguous rectangular region of cells that:
- Has a clear semantic purpose (data, summary, reference)
- Has identifiable row and/or column structure
- Is distinct from surrounding content

### Include as a table
- Data grids with column headers
- Summary tables with row labels and numeric data
- Cross-tabulations / pivot-style layouts
- Multi-header tables (headers spanning multiple rows)
- Tables with sub-headers or heterogeneous data fields
- Tables with intentional blank rows/columns inserted for alignment

### Do NOT include as a table
- Single isolated values or labels
- Navigation or decorative elements (e.g., a company logo label)
- Table of contents entries
- Lone formula cells

---

## Boundary Rules

A table's bounding box should be **tight** — no extra rows or columns.

```
✅ Correct:
   Row 0: [Header A] [Header B] [Header C]    ← row_min = 0
   Row 1: [Value]    [Value]    [Value]
   Row 2: [Value]    [Value]    [Value]        ← row_max = 2
   Col 0: ← col_min = 0                 Col 2: ← col_max = 2

❌ Incorrect (too loose):
   Row 0: (empty)                             ← don't include empty preceding row
   Row 1: [Header A] [Header B] [Header C]
   ...
```

**What to do with titles:** If a table has a title cell directly above it (row of explanatory text), do **not** include the title row in the annotation. The EoB-2 metric allows up to 2 cells of deviation precisely to account for this ambiguity.

**What to do with footnotes:** Similarly, footnote rows immediately below the data should not be included.

---

## Multi-Table Sheets

Annotate **every** table on each sheet, even if they share a row or column boundary:

```
Sheet layout:                    Annotation:
[Table 1: rows 0-9, cols 0-4]   {"row_min":0, "col_min":0, "row_max":9,  "col_max":4}
[Table 2: rows 0-9, cols 6-10]  {"row_min":0, "col_min":6, "row_max":9,  "col_max":10}
[Table 3: rows 12-20, cols 0-4] {"row_min":12,"col_min":0, "row_max":20, "col_max":4}
```

---

## Annotation Format

```json
[
  {
    "file": "data/raw/quarterly_report.xlsx",
    "sheet": "Q3 Summary",
    "tables": [
      {
        "row_min": 2,
        "col_min": 1,
        "row_max": 18,
        "col_max": 7
      },
      {
        "row_min": 22,
        "col_min": 1,
        "row_max": 30,
        "col_max": 7
      }
    ]
  },
  {
    "file": "data/raw/quarterly_report.xlsx",
    "sheet": "Details",
    "tables": [
      {
        "row_min": 0,
        "col_min": 0,
        "row_max": 150,
        "col_max": 12
      }
    ]
  }
]
```

**Important:**
- All indices are **0-based** (first row = 0, first column = 0)
- `row_max` and `col_max` are **inclusive** (the last row/column that belongs to the table)
- If `sheet` is omitted, the first sheet in the file is used
- Multiple entries with the same file but different sheets are fine

---

## Tooling Options

### Option 1: Manual JSON editing

For small datasets or spot-checking, you can write or edit the JSON file directly. Use `scripts/prepare_data.py validate` to check for errors:

```bash
python scripts/prepare_data.py validate --input data/annotations.json
```

### Option 2: OpenRefine / spreadsheet as annotation tool

1. Open the xlsx file in Excel or LibreOffice
2. Note the row/column numbers of each table (Excel is 1-based — subtract 1 for our 0-based format)
3. Record them in the JSON

**Excel → 0-based conversion:**
- Excel row 3, column B → `row_min = 2`, `col_min = 1`
- Excel notation `B3:H15` → `row_min=2, col_min=1, row_max=14, col_max=7`

### Option 3: Python inspection

```python
import openpyxl

wb = openpyxl.load_workbook("myfile.xlsx")
ws = wb["Sheet1"]

# Find first non-empty row (0-based)
for i, row in enumerate(ws.iter_rows()):
    values = [c.value for c in row if c.value is not None]
    if values:
        print(f"Row {i}: {values[:5]}")
```

---

## Quality Control

Two-pass labeling is strongly recommended for consistent quality:

1. **Labeler A** annotates each sheet independently
2. **Labeler B** reviews and corrects Labeler A's annotations

Agreement can be measured with the EoB-0 metric applied to the two annotation sets — high disagreement on a sheet indicates ambiguity that should be resolved.

---

## Handling Ambiguous Cases

### Tables with embedded sub-tables

If a large table contains a smaller summary region, annotate each independently if they have clearly separate structures.

### Blank rows inside tables

Intentionally blank rows inserted for visual clarity (common in financial reports) should be **included** in the table's bounding box — they are part of the table's intended range.

### Overflowing merged cells

If a merged header cell extends beyond the data columns, include it in the bounding box — use the wider extent.

### Truly ambiguous cases

If you genuinely cannot decide where a table starts or ends, skip the sheet and mark it with a note. Do not annotate uncertain boundaries — they add noise that hurts model quality more than omitting the sample.

---

## Verifying Your Annotations

After creating an annotation file, run:

```bash
python scripts/prepare_data.py validate --input data/annotations.json
```

This checks:
- All referenced files exist on disk
- All required fields are present
- No degenerate boxes (where `row_max ≤ row_min` or `col_max ≤ col_min`)

Then visually spot-check a sample with the ASCII visualization:

```python
from utils.featurizer import load_file
from utils.extraction import to_ascii, SheetDetectionResult, DetectedTable
import json

ann = json.load(open("data/annotations.json"))
entry = ann[0]
sheet_data = load_file(entry["file"])[0]

tables = [DetectedTable(
    row_min=t["row_min"], col_min=t["col_min"],
    row_max=t["row_max"], col_max=t["col_max"], score=1.0
) for t in entry["tables"]]

result = SheetDetectionResult(
    file=entry["file"], sheet=entry.get("sheet",""),
    sheet_rows=len(sheet_data["cells"]),
    sheet_cols=len(sheet_data["cells"][0]) if sheet_data["cells"] else 0,
    tables=tables,
)
print(to_ascii(result))
```