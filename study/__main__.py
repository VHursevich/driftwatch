import argparse, csv, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from churn import FEATURES, sample, load
from .experiment import run, sensitivity
from .model import Logistic


def main():
    p = argparse.ArgumentParser(description="Cancellation risk over time")
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("fit")
    train.add_argument("out", type=Path)
    train.add_argument("--miss", type=float, default=4)
    train.add_argument("--alarm", type=float, default=1)
    noise = sub.add_parser("noise")
    noise.add_argument("--jobs", type=int, default=1)
    noise.add_argument("--repeats", type=int, default=5)
    for s in [train, noise]:
        s.add_argument("--csv", type=Path)
    score = sub.add_parser("score")
    score.add_argument("model", type=Path)
    score.add_argument("data", type=Path)
    args = p.parse_args()
    try:
        if args.command == "score":
            model = Logistic.read(args.model, FEATURES)
            for i, (x, _) in enumerate(load(args.data, labeled=False), 1):
                print(
                    json.dumps(
                        dict(
                            record=i,
                            risk=model(x),
                            intercept=model.weights[0],
                            logit_terms=dict(zip(FEATURES, model.contributions(x))),
                        )
                    )
                )
            return
        rows = list(load(args.csv) if args.csv else sample())
        if args.command == "noise":
            if not 1 <= args.jobs <= 16:
                raise ValueError("expected 1 to 16 jobs")
            with ProcessPoolExecutor(max_workers=args.jobs) as pool:
                for row in sensitivity(rows, repeats=args.repeats, mapper=pool.map):
                    print(json.dumps(row), flush=True)
            return
        model, report, ranked = run(rows, args.miss, args.alarm)
        args.out.mkdir(parents=True, exist_ok=False)
        model.save(args.out / "model.json", FEATURES)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        with (args.out / "holdout.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["risk", "observed"])
            writer.writerows(ranked)
        print(json.dumps(report["policy"]))
    except (ValueError, ArithmeticError, OSError, csv.Error) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
