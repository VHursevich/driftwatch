"""Use score blocks so arbitrary ordering within ties cannot affect results."""

import itertools, math
from statistics import mean


def curve(rows):
    pos = sum(y for _, y in rows)
    n = len(rows)
    tp = fp = 0
    yield dict(cutoff=None, tp=0, fp=0, tn=n - pos, fn=pos)
    for score, block in itertools.groupby(
        sorted(rows, reverse=True), key=lambda r: r[0]
    ):
        for _, y in block:
            tp += y
            fp += 1 - y
        yield dict(cutoff=score, tp=tp, fp=fp, tn=n - pos - fp, fn=pos - tp)


def metrics(rows):
    if not rows or any(not 0 <= p <= 1 or y not in (0, 1) for p, y in rows):
        raise ValueError("invalid predictions")
    n = len(rows)
    pos = sum(y for _, y in rows)
    area = ap = 0
    prev = next(curve(rows))
    for x in curve(rows):
        dt = x["tp"] - prev["tp"]
        area += (x["fp"] - prev["fp"]) * (x["tp"] + prev["tp"]) / 2
        if dt:
            ap += dt * x["tp"] / (x["tp"] + x["fp"])
        prev = x
    bins = [[] for i in range(10)]
    for p, y in rows:
        bins[min(9, int(p * 10))].append((p, y))
    reliability = [
        dict(
            bin=i, n=len(b), forecast=mean(p for p, y in b), rate=mean(y for p, y in b)
        )
        for i, b in enumerate(bins)
        if b
    ]
    return dict(
        n=n,
        events=pos,
        auc=area / (pos * (n - pos)) if 0 < pos < n else None,
        average_precision=ap / pos if pos else None,
        brier=mean((p - y) ** 2 for p, y in rows),
        log_loss=-mean(math.log(max(1e-15, p if y else 1 - p)) for p, y in rows),
        calibration_gap=sum(
            b["n"] * abs(b["forecast"] - b["rate"]) for b in reliability
        )
        / n,
        reliability=reliability,
    )


def select(validation, miss_cost=4, false_alarm_cost=1):
    if any(not math.isfinite(v) or v < 0 for v in (miss_cost, false_alarm_cost)):
        raise ValueError("invalid cost")
    return min(
        curve(validation),
        key=lambda x: miss_cost * x["fn"] + false_alarm_cost * x["fp"],
    )["cutoff"]


def confusion(rows, cutoff):
    return list(
        itertools.takewhile(
            lambda r: (
                r["cutoff"] is None or (cutoff is not None and r["cutoff"] >= cutoff)
            ),
            curve(rows),
        )
    )[-1]
