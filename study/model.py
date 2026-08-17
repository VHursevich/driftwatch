from dataclasses import dataclass, asdict
import math, json
from pathlib import Path


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-50, min(50, z))))


@dataclass(frozen=True)
class Logistic:
    centers: tuple
    scales: tuple
    weights: tuple

    def __post_init__(self):
        n = len(self.centers)
        if not n or len(self.scales) != n or len(self.weights) != n + 1:
            raise ValueError("model dimensions disagree")
        if not all(
            type(v) in (float, int) and math.isfinite(v)
            for seq in (self.centers, self.scales, self.weights)
            for v in seq
        ):
            raise ValueError("model coefficients must be finite numbers")
        if min(self.scales) <= 0:
            raise ValueError("nonpositive scale")

    def contributions(self, x):
        terms = tuple(
            w * ((v - m) / s)
            for v, m, s, w in zip(
                x, self.centers, self.scales, self.weights[1:], strict=True
            )
        )
        if not all(map(math.isfinite, terms)):
            raise ValueError("nonfinite effect")
        return terms

    def __call__(self, x):
        return sigmoid(sum((self.weights[0], *self.contributions(x))))

    def save(self, path, features):
        if len(features) != len(self.centers):
            raise ValueError("wrong feature count")
        Path(path).write_text(
            json.dumps(
                dict(version=1, features=list(features), **asdict(self)), indent=2
            )
            + "\n"
        )

    @classmethod
    def read(cls, path, features):
        data = json.loads(Path(path).read_text())
        if (
            not isinstance(data, dict)
            or data.get("version") != 1
            or data.get("features") != list(features)
        ):
            raise ValueError("model schema mismatch")
        try:
            model = cls(*(tuple(data[k]) for k in ("centers", "scales", "weights")))
        except (TypeError, KeyError) as e:
            raise ValueError("malformed model") from e
        if len(model.centers) != len(features):
            raise ValueError("wrong model dimension")
        return model
