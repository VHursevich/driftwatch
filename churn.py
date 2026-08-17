"""Estimate next-month cancellations from a single snapshot per subscription."""

import argparse
import csv
import math
import random
from pathlib import Path
from statistics import mean

FEATURES = ("inactive_days", "sessions", "tenure_months", "tickets")


from study.model import Logistic, sigmoid


def sample(seed=17, size=2400):
    """Later cohorts have slightly higher baseline cancellation risk."""
    rng = random.Random(seed)
    for i in range(size):
        idle = rng.randrange(31)
        sessions = rng.randrange(1, 45)
        tenure = rng.randrange(1, 61)
        tickets = rng.randrange(5)
        risk = sigmoid(
            -1.6
            + 0.116 * idle
            - 0.063 * sessions
            - 0.026 * tenure
            + 0.29 * tickets
            + 0.5 * i / size
        )
        yield (idle, sessions, tenure, tickets), int(rng.random() < risk)


def load(path, labeled=True):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.DictReader(stream)
        expected = set(FEATURES) | ({"churn"} if labeled else set())
        fields = rows.fieldnames or []
        if not expected.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("Missing or repeated column")
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {rows.line_num}")
            x = tuple(float(row[k]) for k in FEATURES)
            if any(not math.isfinite(v) or v < 0 for v in x) or (
                labeled and row["churn"] not in ("0", "1")
            ):
                raise ValueError(f"Invalid record on line {rows.line_num}")
            yield x, int(row["churn"]) if labeled else None


def fit(train, epochs=160):
    """Fit statistics only on the training prefix. Keep the intercept unpenalized."""
    if len({y for _, y in train}) != 2:
        raise ValueError("Training requires both classes")
    columns = list(zip(*(x for x, _ in train)))
    centers = [mean(c) for c in columns]
    scales = [
        math.sqrt(mean((v - m) ** 2 for v in c)) or 1 for c, m in zip(columns, centers)
    ]

    def transform(x):
        return [1] + [(v - m) / s for v, m, s in zip(x, centers, scales, strict=True)]

    data = [(transform(x), y) for x, y in train]
    w = [0.0] * (len(centers) + 1)

    def score(x):
        return sigmoid(sum(a * b for a, b in zip(w, x)))

    for _ in range(epochs):
        grad = [0.0] * len(w)
        for x, y in data:
            residual = score(x) - y
            for j, v in enumerate(x):
                grad[j] += v * residual
        for j, g in enumerate(grad):
            w[j] -= 0.5 * (g / len(data) + (0.002 * w[j] if j else 0))
    return Logistic(tuple(centers), tuple(scales), tuple(w))


def evaluate(rows):
    if len(rows) < 20:
        raise ValueError("Need at least 20 chronologically ordered rows")
    split = 4 * len(rows) // 5
    train, test = rows[:split], rows[split:]
    predict = fit(train)
    base = mean(y for _, y in train)
    ranked = sorted(
        ((predict(x), y) for x, y in test), key=lambda r: r[0], reverse=True
    )
    top = ranked[: max(1, len(test) // 10)]
    return {
        "holdout": len(test),
        "prevalence": mean(y for _, y in test),
        "baseline": mean((base - y) ** 2 for _, y in test),
        "brier": mean((p - y) ** 2 for p, y in ranked),
        "precision": mean(y for _, y in top),
    }, ranked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?")
    args = parser.parse_args()
    metrics, _ = evaluate(list(load(args.csv) if args.csv else sample()))
    for key, value in metrics.items():
        print(f"{key:>12}  {value:.4f}")
