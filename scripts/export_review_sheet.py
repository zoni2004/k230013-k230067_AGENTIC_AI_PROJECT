"""Export curriculum content as a spreadsheet for teacher review.

Usage:
    python scripts/export_review_sheet.py                    # -> data/teacher_review.xlsx
    python scripts/export_review_sheet.py --out review.csv   # CSV (UTF-8 with BOM, opens in Excel)

The teacher fills the yellow columns, then run scripts/apply_review_sheet.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import config  # noqa: E402
from taleemai.review_sheet import COLUMNS, REVIEW_COLUMNS, export_rows  # noqa: E402

INSTRUCTIONS = [
    ("TaleemAI curriculum review", ""),
    ("Who", "A teacher of the subject, ideally one who teaches it in Urdu."),
    ("What", "Each row is one piece of text: a topic name, a lesson note, a question, "
             "an answer option, or an explanation. Check the English and the Urdu."),
    ("content_ok", "yes = the English is correct, grade-appropriate and matches the "
                   "curriculum. no = something is wrong (fix it in corrected_english or explain in comments)."),
    ("urdu_ok", "yes = the Urdu is accurate, natural and uses standard textbook terms. "
                "no = fix it in corrected_urdu. Leave blank for rows marked '(same in both languages)'."),
    ("corrected_english / corrected_urdu", "Only fill these if you want the text replaced. "
                                           "Write the full replacement, not just the changed words."),
    ("answer_key", "Shows which option is correct. If the marked answer is wrong, set "
                   "content_ok = no and explain in comments; the answer key is not changed automatically."),
    ("reviewer", "Your name or initials (stored with the reviewed item)."),
    ("Do not edit", "row_id, english, urdu and the other grey columns. Do not add, delete or reorder rows."),
]


def write_xlsx(rows, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Review"
    sheet.append(COLUMNS)
    for row in rows:
        sheet.append([str(row[c]) if row[c] != "" else None for c in COLUMNS])

    widths = {"row_id": 22, "item_type": 10, "topic": 16, "grade": 6, "subject": 12,
              "part": 13, "answer_key": 22, "english": 60, "urdu": 60,
              "content_ok": 11, "urdu_ok": 9, "corrected_english": 45,
              "corrected_urdu": 45, "comments": 35, "reviewer": 14}
    grey = PatternFill("solid", fgColor="EEEEEE")
    yellow = PatternFill("solid", fgColor="FFF4C2")
    for index, column in enumerate(COLUMNS, start=1):
        letter = sheet.cell(row=1, column=index).column_letter
        sheet.column_dimensions[letter].width = widths.get(column, 14)
        sheet.cell(row=1, column=index).font = Font(bold=True)
        fill = yellow if column in REVIEW_COLUMNS else grey
        urdu_column = column in {"urdu", "corrected_urdu"}
        for cell in sheet[letter]:
            cell.fill = fill
            cell.alignment = Alignment(
                wrap_text=True, vertical="top",
                horizontal="right" if urdu_column else "left",
                readingOrder=2 if urdu_column else 1,
            )
    sheet.freeze_panes = "H2"
    sheet.auto_filter.ref = sheet.dimensions

    verdict = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    sheet.add_data_validation(verdict)
    for column in ("content_ok", "urdu_ok"):
        letter = sheet.cell(row=1, column=COLUMNS.index(column) + 1).column_letter
        verdict.add(f"{letter}2:{letter}{len(rows) + 1}")

    guide = workbook.create_sheet("Instructions", 0)
    for line in INSTRUCTIONS:
        guide.append(list(line))
    guide.column_dimensions["A"].width = 32
    guide.column_dimensions["B"].width = 100
    guide["A1"].font = Font(bold=True, size=14)
    for cell in guide["B"]:
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    workbook.active = 1
    workbook.save(path)


def write_csv(rows, path):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(config.DATA / "teacher_review.xlsx"))
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet")
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists() and not args.force:
        parser.error(f"{out} exists (it may contain a teacher's work); use --force to overwrite")
    curriculum = json.loads((config.DATA / "curriculum.json").read_text(encoding="utf-8"))
    rows = export_rows(curriculum)
    if out.suffix.lower() == ".csv":
        write_csv(rows, out)
    else:
        write_xlsx(rows, out)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
