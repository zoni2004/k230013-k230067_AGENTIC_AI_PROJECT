"""Static bias and inclusion audit of the curriculum content (proposal §12, Obj. 8).

Checks lessons and questions for:
  * gender representation: gendered words and common Pakistani given names by gender;
  * regional representation: mentions of provinces/regions and their cities;
  * socioeconomic assumptions: examples presuming costly goods or services;
  * language parity: every item has both English and Urdu text, with a plausible
    Urdu/English length ratio (a very short Urdu text suggests a missing translation).

This is a word-list heuristic. It flags items for teacher review; it does not
prove content is free of bias. Exit status 1 if a gate fails.

Usage: python scripts/evaluate_bias.py [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai.tools import CUR  # noqa: E402

MALE = {
    "he", "him", "his", "boy", "boys", "man", "men", "father", "brother", "son",
    "ali", "ahmed", "ahmad", "hassan", "usman", "bilal", "hamza", "omar", "umar",
    "zain", "imran", "kamran", "asad", "faisal", "raza", "danish", "saad",
}
FEMALE = {
    "she", "her", "hers", "girl", "girls", "woman", "women", "mother", "sister",
    "daughter", "ayesha", "aisha", "fatima", "sana", "zara", "hina", "maryam",
    "amna", "sara", "sadia", "nida", "rabia", "iqra", "mahnoor", "zainab",
}
REGIONS = {
    "Punjab": {"punjab", "lahore", "faisalabad", "multan", "rawalpindi"},
    "Sindh": {"sindh", "karachi", "hyderabad", "sukkur", "larkana"},
    "Khyber Pakhtunkhwa": {"khyber", "pakhtunkhwa", "peshawar", "swat", "abbottabad"},
    "Balochistan": {"balochistan", "quetta", "gwadar", "turbat"},
    "Gilgit-Baltistan / AJK": {"gilgit", "baltistan", "skardu", "hunza", "muzaffarabad", "kashmir"},
    "Islamabad": {"islamabad"},
}
COSTLY = {
    "car", "cars", "laptop", "iphone", "smartphone", "airplane", "flight",
    "holiday", "vacation", "restaurant", "mall", "tuition", "private",
}

URDU_LENGTH_RATIO = (0.45, 2.2)  # acceptable len(ur)/len(en) range
MAX_GENDER_SKEW = 0.75            # share of gendered mentions for either gender


def _text(value, lang):
    if isinstance(value, dict):
        return str(value.get(lang) or "")
    return str(value) if lang == "en" else ""


def items():
    for lesson in CUR["lessons"]:
        yield lesson["id"], lesson.get("text_en", ""), lesson.get("text_ur", "")
    for q in CUR["questions"]:
        en = " ".join([_text(q["q"], "en"), _text(q.get("explain", ""), "en")]
                      + [_text(o["t"], "en") for o in q["options"]])
        ur = " ".join([_text(q["q"], "ur"), _text(q.get("explain", ""), "ur")]
                      + [_text(o["t"], "ur") or _text(o["t"], "en") for o in q["options"]])
        yield q["id"], en, ur


def audit():
    gender = Counter()
    regions = Counter()
    costly, parity = [], []
    for item_id, en, ur in items():
        words = re.findall(r"[a-z]+", en.lower())
        gender["male"] += sum(w in MALE for w in words)
        gender["female"] += sum(w in FEMALE for w in words)
        for region, names in REGIONS.items():
            if any(w in names for w in words):
                regions[region] += 1
        hits = sorted({w for w in words if w in COSTLY})
        if hits:
            costly.append({"id": item_id, "terms": hits})
        if not ur.strip():
            parity.append({"id": item_id, "problem": "missing Urdu text"})
        elif len(en.strip()) > 40:
            ratio = len(ur.strip()) / len(en.strip())
            if not URDU_LENGTH_RATIO[0] <= ratio <= URDU_LENGTH_RATIO[1]:
                parity.append({"id": item_id, "problem": f"Urdu/English length ratio {ratio:.2f}"})

    gendered = gender["male"] + gender["female"]
    skew = max(gender.values()) / gendered if gendered else 0.0
    gates = {
        "gender_balance": gendered == 0 or skew <= MAX_GENDER_SKEW,
        "urdu_parity": not any(p["problem"] == "missing Urdu text" for p in parity),
    }
    return {
        "items": sum(1 for _ in items()),
        "gender_mentions": dict(gender),
        "gender_skew": round(skew, 3),
        "regions_mentioned": {r: regions.get(r, 0) for r in REGIONS},
        "costly_assumptions": costly,
        "language_parity_flags": parity,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = audit()
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Items audited: {result['items']}")
        print(f"Gendered mentions: {result['gender_mentions']} (skew {result['gender_skew']:.0%}, "
              f"gate ≤ {MAX_GENDER_SKEW:.0%})")
        print("Regions mentioned: " + ", ".join(f"{k}={v}" for k, v in result["regions_mentioned"].items()))
        print(f"Items presuming costly goods/services: {len(result['costly_assumptions'])}")
        for row in result["costly_assumptions"]:
            print(f"  - {row['id']}: {', '.join(row['terms'])}")
        print(f"Language-parity flags: {len(result['language_parity_flags'])}")
        for row in result["language_parity_flags"]:
            print(f"  - {row['id']}: {row['problem']}")
        print("Gates: " + ", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k, v in result["gates"].items()))
        print("Heuristic word-list audit only; flagged items need teacher review.")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
