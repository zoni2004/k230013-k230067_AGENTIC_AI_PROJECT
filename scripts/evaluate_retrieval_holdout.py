"""Report final precision and recall on the untouched retrieval holdout split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import config
from taleemai.rag import Retriever


def main() -> int:
    """Evaluate the configured retriever without tuning or writing thresholds."""
    data = json.loads((config.DATA / "retrieval_eval.json").read_text(encoding="utf-8"))
    train_data = json.loads(
        (config.DATA / "retrieval_tune.json").read_text(encoding="utf-8")
    )
    train_queries = {row["query"].casefold() for row in train_data}
    overlap = train_queries & {row["query"].casefold() for row in data}
    if overlap:
        raise ValueError(f"Tuning and holdout sets overlap: {len(overlap)} query/queries")

    retriever = Retriever()
    expected = []
    predicted = []
    for row in data:
        hits = retriever.search(row["query"], k=5)
        expected.append(bool(row["answerable"]))
        predicted.append(any(hit["grounded"] for hit in hits))

    true_positive = sum(actual and guess for actual, guess in zip(expected, predicted))
    false_positive = sum(not actual and guess for actual, guess in zip(expected, predicted))
    false_negative = sum(actual and not guess for actual, guess in zip(expected, predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
    print(
        f"split=held-out mode={retriever.mode} queries={len(data)} "
        f"answerable={sum(expected)} precision={precision:.3f} recall={recall:.3f} "
        f"TP={true_positive} FP={false_positive} FN={false_negative}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
