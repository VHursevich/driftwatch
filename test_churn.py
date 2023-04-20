import tempfile
import unittest
from pathlib import Path

from churn import evaluate, fit, load, sample


class ChurnTest(unittest.TestCase):
    def test_constant_columns(self):
        predict = fit([((1,), 0), ((1,), 1)])
        self.assertAlmostEqual(predict((1,)), 0.5)

    def test_holdout_labels_cannot_affect_predictions(self):
        rows = list(sample(size=100))
        _, a = evaluate(rows)
        _, b = evaluate(rows[:80] + [(x, 1 - y) for x, y in rows[80:]])
        self.assertEqual([p for p, _ in a], [p for p, _ in b])

    def test_signal_beats_constant_on_fixture(self):
        m, _ = evaluate(list(sample()))
        self.assertLess(m["brier"], m["baseline"])
        self.assertGreater(m["precision"], m["prevalence"])

    def test_invalid_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "in.csv"
            p.write_text(
                "inactive_days,sessions,tenure_months,tickets,churn\n2,3,nan,4,0\n"
            )
            with self.assertRaises(ValueError):
                list(load(p))

    def test_degenerate_training(self):
        with self.assertRaises(ValueError):
            fit([((1,), 0)])
