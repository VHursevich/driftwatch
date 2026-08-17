from statistics import mean, stdev
import random
from churn import fit
from .metrics import confusion, metrics, select


def split(rows):
    if len(rows) < 50:
        raise ValueError("need at least 50 chronological rows")
    a, b = 3 * len(rows) // 5, 4 * len(rows) // 5
    return rows[:a], rows[a:b], rows[b:]


def run(rows, miss=4, alarm=1):
    train, valid, test = split(rows)
    model = fit(train)
    base = mean(y for _, y in train)
    predictions = [(model(x), y) for x, y in test]
    cutoff = select([(model(x), y) for x, y in valid], miss, alarm)
    decision = confusion(predictions, cutoff)
    del decision["cutoff"]
    return (
        model,
        dict(
            train=len(train),
            validation=len(valid),
            holdout=metrics(predictions),
            constant=metrics([(base, y) for _, y in test]),
            policy=dict(cutoff=cutoff, miss=miss, alarm=alarm, **decision),
        ),
        predictions,
    )


def noisy(train, probability, seed):
    if not 0 <= probability <= 1:
        raise ValueError("expected probability in [0,1]")
    rng = random.Random(seed)
    return [(x, y ^ int(rng.random() < probability)) for x, y in train]


def trial(args):
    train, test, probability, seed, epochs = args
    model = fit(noisy(train, probability, seed), epochs)
    return metrics([(model(x), y) for x, y in test])["brier"]


def sensitivity(rows, levels=(0, 0.05, 0.15, 0.3), repeats=5, epochs=80, mapper=map):
    if repeats < 2:
        raise ValueError("at least two repetitions")
    train, _, test = split(rows)
    for probability in levels:
        jobs = [(train, test, probability, s, epochs) for s in range(repeats)]
        scores = list(mapper(trial, jobs))
        yield dict(
            flip_probability=probability,
            brier=mean(scores),
            sd=stdev(scores),
            by_seed=scores,
        )
