"""Apply a completed teacher review sheet to data/curriculum.json.

Usage:
    python scripts/apply_review_sheet.py data/teacher_review.xlsx --dry-run   # preview only
    python scripts/apply_review_sheet.py data/teacher_review.xlsx             # write (with backup)

Afterwards re-index: python scripts/ingest.py --rebuild
Items become review_status "teacher_reviewed" when every row is approved or corrected,
"needs_revision" when any row is marked wrong without a correction.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import config  # noqa: E402
from taleemai.review_sheet import COLUMNS, apply_review  # noqa: E402


def read_sheet(path: Path) -> list[dict]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook["Review"]
    rows = sheet.iter_rows(values_only=True)
    header = [str(h) if h is not None else "" for h in next(rows)]
    missing = set(COLUMNS) - set(header)
    if missing:
        raise ValueError(f"sheet is missing columns: {', '.join(sorted(missing))}")
    return [
        {h: ("" if v is None else str(v)) for h, v in zip(header, values)}
        for values in rows
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sheet")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    curriculum_path = config.DATA / "curriculum.json"
    curriculum = json.loads(curriculum_path.read_text(encoding="utf-8"))
    updated, report = apply_review(curriculum, read_sheet(Path(args.sheet)))

    statuses = list(report["items"].values())
    print(f"Corrections applied: {len(report['corrected'])}")
    print(f"Items teacher_reviewed: {statuses.count('teacher_reviewed')}, "
          f"needs_revision: {statuses.count('needs_revision')}")
    for label in ("rejected", "conflicts", "unknown", "errors"):
        if report[label]:
            print(f"{label} ({len(report[label])}):")
            for entry in report[label][:50]:
                print(f"  - {entry}")
    if report["conflicts"]:
        print("Conflicts: curriculum.json changed since export; re-export and re-review those rows.")
    if report["errors"]:
        print("Not written: fix the errors above (usually duplicate or empty option text).")
        return 1
    if args.dry_run:
        print("Dry run: curriculum.json not changed.")
        return 0
    backup = curriculum_path.with_name(
        f"curriculum.backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    )
    shutil.copy2(curriculum_path, backup)
    original = curriculum_path.read_text(encoding="utf-8")
    curriculum_path.write_text(
        json.dumps(updated, ensure_ascii=False, indent=2)
        + ("\n" if original.endswith("\n") else ""),
        encoding="utf-8",
    )
    print(f"Updated {curriculum_path} (backup: {backup.name}).")
    print("Now re-index: python scripts/ingest.py --rebuild")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
