#!/usr/bin/env python3
"""Compare paired judgments for MPEP without running models or uploading data."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ("a", "b", "tie")


def summarize(rows):
    """Return agreement, coverage and chance-corrected agreement for paired rows."""
    grouped = defaultdict(list)
    seen = set()
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise TypeError(f"row {i}: expected an object")
        for key in ("language", "prompt_id", "model_a", "model_b"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"row {i}: {key} must be a non-empty string")
        if row["model_a"] == row["model_b"]:
            raise ValueError(f"row {i}: model_a and model_b must differ")
        for key in ("human_preference", "judge_preference"):
            if row.get(key) not in LABELS:
                raise ValueError(f"row {i}: invalid {key}")
        # Opposite presentation orders represent the same comparison.
        a, b = sorted((row["model_a"], row["model_b"]))
        identity = (row["language"], row["prompt_id"], a, b)
        if identity in seen:
            raise ValueError(f"row {i}: duplicate comparison {identity}")
        seen.add(identity)
        h = row["human_preference"]
        j = row["judge_preference"]
        if a != row["model_a"]:
            flipped = {"a": "b", "b": "a", "tie": "tie"}
            h, j = flipped[h], flipped[j]
        grouped[(row["language"], a, b)].append((h, j))
    if not seen:
        raise ValueError("no judgment rows")
    return [
        {"language": language, "model_a": a, "model_b": b, **_metrics(group)}
        for (language, a, b), group in sorted(grouped.items())
    ]


def _metrics(pairs):
    n = len(pairs)
    matrix = Counter(pairs)
    observed = sum(matrix[(x, x)] for x in LABELS) / n
    human = Counter(h for h, _ in pairs)
    judge = Counter(j for _, j in pairs)
    expected = sum(human[x] * judge[x] for x in LABELS) / (n * n)
    decisive = [(h, j) for h, j in pairs if "tie" not in (h, j)]
    return {
        "comparisons": n,
        "agreement": observed,
        "cohen_kappa": (observed - expected) / (1 - expected) if expected < 1 else None,
        "decisive_comparisons": len(decisive),
        "decisive_agreement": (
            sum(h == j for h, j in decisive) / len(decisive) if decisive else None
        ),
        "confusion": {h: {j: matrix[(h, j)] for j in LABELS} for h in LABELS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "judgments", type=Path, help="UTF-8 JSONL file with paired judgments"
    )
    args = parser.parse_args(argv)
    try:
        rows = [
            json.loads(line)
            for line in args.judgments.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = summarize(rows)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
