"""Hand classification of leaks: a sheet to fill in, and the code to read it back.

The sheet is an ``.xlsx`` file, which Google Sheets edits in place from Drive. One row
is one thing left visible in one report. If two models leave the same thing visible,
it appears once. The sheet does not say which model leaked it, so the labels cannot be
swayed by that; ``leak_sample`` keeps the link.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd

CAUSES = {
    "clear miss": "ordinary personal data, written in an ordinary way: the model should have caught it",
    "unusual form": "rare type or odd wording: a brand, an acronym, a partial date",
    "link word": "the data itself is masked; only connecting words are left (de, y, años)",
    "annotation": "the gold label is wrong or debatable: this is not personal data",
    "source text": "broken source: glued words, typos, wrong offsets",
    "other": "none of the above (explain in notes)",
}
IDENTIFIES = {
    "yes": "points to a person or lets someone be contacted by itself: name, ID, phone, address, e-mail",
    "combined": "narrows the person down only together with other data: date, age, place, hospital",
    "no": "tells nothing useful about who the person is",
}
SHOWN = ["row", "gold_label", "gold_text", "visible", "context"]
TO_FILL = ["cause", "identifies", "notes"]
_KEY = ["doc_id", "start", "end", "visible"]


def leak_sample(leaks: Mapping[str, pd.DataFrame], sizes: Mapping[str, int | None], seed: int = 0) -> pd.DataFrame:
    """Pick the leaks to classify. ``leaks`` holds each model's leaked rows of ``error_cases``.

    ``sizes[model]`` is how many to draw at random (``None``: all of them). Returns one
    row per ``(model, leak)``, where ``row`` numbers the distinct things to classify.
    """
    drawn = []
    for name, size in sizes.items():
        df = leaks[name]
        if size is not None and size < len(df):
            df = df.sample(size, random_state=seed)
        drawn.append(df.assign(model=name))
    sample = pd.concat(drawn, ignore_index=True)
    items = sample[_KEY].drop_duplicates().sort_values(_KEY).sample(frac=1, random_state=seed)
    items["row"] = range(1, len(items) + 1)
    return sample.merge(items, on=_KEY, validate="many_to_one")


def write_sheet(sample: pd.DataFrame, path: str | Path) -> bool:
    """Create the sheet, with drop-down lists. Never overwrites one that exists."""
    from openpyxl import Workbook
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    path = Path(path)
    if path.exists():
        return False
    items = sample.drop_duplicates("row").sort_values("row")
    wb = Workbook()
    ws = wb.active
    ws.title = "leaks"
    ws.append(SHOWN + TO_FILL)
    for r, item in enumerate(items[SHOWN].itertuples(index=False), 2):
        for c, value in enumerate(item, 1):
            cell = ws.cell(row=r, column=c)
            if c == 1:
                cell.value = int(value)
            else:
                cell.value = ILLEGAL_CHARACTERS_RE.sub("", str(value))
                cell.data_type = "s"  # text starting with "=" is not a formula
    for column, options in (("F", CAUSES), ("G", IDENTIFIES)):
        rule = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
        ws.add_data_validation(rule)
        rule.add(f"{column}2:{column}{len(items) + 1}")
    for column, width in zip("ABCDEFGH", (6, 30, 32, 32, 80, 15, 12, 30)):
        ws.column_dimensions[column].width = width
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "A2"

    guide = wb.create_sheet("guide")
    for title, options in (("cause", CAUSES), ("identifies", IDENTIFIES)):
        guide.append([title, ""])
        guide.cell(row=guide.max_row, column=1).font = Font(bold=True)
        for option, meaning in options.items():
            guide.append([option, meaning])
        guide.append([])
    guide.column_dimensions["A"].width = 16
    guide.column_dimensions["B"].width = 100
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return True


def read_sheet(sample: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """``sample`` with the labels from the sheet. Rows not filled in yet have missing labels."""
    sheet = pd.read_excel(path, sheet_name="leaks", keep_default_na=False)
    for column, options in (("cause", CAUSES), ("identifies", IDENTIFIES)):
        values = sheet[column].astype(str).str.strip().str.lower()
        unknown = sorted(set(values) - set(options) - {""})
        if unknown:
            raise ValueError(f"unknown values in {column!r}: {unknown}; use {list(options)}")
        sheet[column] = values.where(values != "", None)
    if set(sheet["row"]) != set(sample["row"]):
        raise ValueError("the sheet does not have the same rows as the sample: was it made from other predictions?")
    out = sample.merge(sheet[["row", "gold_label", *TO_FILL]], on="row", suffixes=("", "_sheet"), validate="many_to_one")
    if (out.gold_label != out.gold_label_sheet).any():
        raise ValueError("the sheet does not match the sample: was it made from other predictions?")
    return out.drop(columns="gold_label_sheet")
