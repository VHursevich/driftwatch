"""Publish only the deterministic built-in synthetic experiment."""

from .experiment import run
from churn import sample
from pathlib import Path
import json


def render():
    _, report, rows = run(list(sample()))
    data = dict(
        rows=[[round(p, 7), y] for p, y in sorted(rows, key=lambda a: -a[0])],
        validation_count=report["policy"]["tp"] + report["policy"]["fp"],
    )
    template = Path(__file__).with_name("holdout.html").read_text()
    return template.replace("__DATA__", json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    print(render(), end="")
