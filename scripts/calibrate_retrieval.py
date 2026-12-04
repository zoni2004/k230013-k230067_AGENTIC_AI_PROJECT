"""Tune grounding thresholds using only the training split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from taleemai import config
from taleemai.rag import Retriever


def _metrics(expected: list[bool], predicted: list[bool]) -> tuple[float, float, float]:
    true_positive = sum(actual and prediction for actual, prediction in zip(expected, predicted))
    false_positive = sum(not actual and prediction for actual, prediction in zip(expected, predicted))
    false_negative = sum(actual and not prediction for actual, prediction in zip(expected, predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return precision, recall, f1


def main() -> int:
    """Evaluate threshold combinations and write the highest-F1 setting."""
    data = json.loads((config.DATA / "retrieval_tune.json").read_text(encoding="utf-8"))
    retriever = Retriever()
    observations = []
    for row in data:
        hits = retriever.search(row["query"], topic=row.get("topic"), k=5)
        observations.append((row, hits))

    if retriever.mode == "lexical-fallback":
        grids = (
            (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30),
            (0.50, 0.60, 0.70, 0.80),
            (0.03, 0.08, 0.15),
        )
    else:
        grids = (
            (0.15, 0.25, 0.35, 0.45),
            (0.20, 0.35, 0.50, 0.65),
            (0.03, 0.08, 0.15),
        )
    best = None
    for similarity in grids[0]:
        for coverage in grids[1]:
            for margin in grids[2]:
                expected = [bool(row["answerable"]) for row, _ in observations]
                predicted = []
                for _, hits in observations:
                    predicted.append(any(
                        (
                            hit["dense_score"] if retriever.mode == "hybrid" else hit["score"]
                        ) >= similarity
                        and (
                            hit["query_term_coverage"] >= coverage
                            if retriever.mode == "lexical-fallback"
                            else (
                                hit["query_term_coverage"] >= coverage
                                or hit["margin"] >= margin
                            )
                        )
                        for hit in hits
                    ))
                precision, recall, f1 = _metrics(expected, predicted)
                candidate = (f1, precision, recall, similarity, coverage, margin)
                if best is None or candidate > best:
                    best = candidate

    assert best is not None
    f1, precision, recall, similarity, coverage, margin = best
    thresholds = {
        "min_dense_similarity": (
            similarity if retriever.mode == "hybrid" else config.MIN_DENSE_SIMILARITY
        ),
        "min_margin": margin if retriever.mode == "hybrid" else config.MIN_MARGIN,
        "min_query_term_coverage": (
            coverage if retriever.mode == "hybrid" else config.MIN_QUERY_TERM_COVERAGE
        ),
        "lexical_min_similarity": (
            config.LEXICAL_MIN_SIMILARITY if retriever.mode == "hybrid" else similarity
        ),
        "lexical_min_query_term_coverage": (
            config.LEXICAL_MIN_QUERY_TERM_COVERAGE if retriever.mode == "hybrid" else coverage
        ),
    }
    (config.DATA / "retrieval_thresholds.json").write_text(
        json.dumps(thresholds, indent=2) + "\n", encoding="utf-8"
    )
    topic_rows = [
        (row, retriever.search(row["query"], k=5))
        for row in data
        if row.get("topic")
    ]
    recall_at_k = sum(
        any(hit["topic"] == row["topic"] for hit in hits)
        for row, hits in topic_rows
    ) / len(topic_rows) if topic_rows else 0.0
    reciprocal_ranks = []
    for row, hits in topic_rows:
        ranks = [index for index, hit in enumerate(hits, start=1) if hit["topic"] == row["topic"]]
        reciprocal_ranks.append(1 / ranks[0] if ranks else 0)
    mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0.0
    print(
        f"mode={retriever.mode} precision={precision:.3f} recall={recall:.3f} "
        f"F1={f1:.3f} Recall@5={recall_at_k:.3f} MRR={mrr:.3f}"
    )
    print(f"chosen thresholds: {json.dumps(thresholds, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
