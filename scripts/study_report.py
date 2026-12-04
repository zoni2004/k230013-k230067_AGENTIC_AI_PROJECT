"""Print the learner-evaluation report: paired pre/post test gains and SUS usability.

Usage: python scripts/study_report.py [--json]

Only run real studies after institutional approval and guardian consent
(proposal §12). Results from a handful of learners without a control group are
descriptive and cannot establish that TaleemAI causes learning gains.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import store, study  # noqa: E402


def _fmt(block, pct=True):
    if not block:
        return "no data"
    mean = f"{block['mean']:.1%}" if pct else f"{block['mean']:.1f}"
    sd = "" if block["sd"] is None else (f", SD {block['sd']:.1%}" if pct else f", SD {block['sd']:.1f}")
    return f"{mean}{sd} (n={block['n']})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = study.summarize(store.study_data())
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"Paired pre/post tests: {result['paired_tests']}")
    print(f"Pre-test score:   {_fmt(result['pre'])}")
    print(f"Post-test score:  {_fmt(result['post'])}")
    print(f"Raw gain:         {_fmt(result['gain'])}")
    print(f"Normalised gain:  {_fmt(result['normalized_gain'])}")
    print(f"Improved / unchanged / declined: "
          f"{result['improved']} / {result['unchanged']} / {result['declined']}")
    print(f"SUS usability:    {_fmt(result['sus'], pct=False)}  (68 is the commonly cited average)")
    print("Descriptive only: no control group; items may overlap with practice questions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
