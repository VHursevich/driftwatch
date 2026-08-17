import tempfile, unittest
from pathlib import Path
from churn import sample, fit, FEATURES, load
from study.metrics import select, metrics, confusion
from study.model import Logistic, sigmoid
from study.experiment import run, noisy, sensitivity


class Metrics(unittest.TestCase):
    def test_equal_scores(self):
        r = metrics([(0.4, 1), (0.4, 0), (0.4, 0)])
        self.assertEqual(r["auc"], 0.5)
        self.assertAlmostEqual(r["average_precision"], 1 / 3)

    def test_perfect(self):
        r = metrics([(0, 0), (1, 1)])
        self.assertEqual(
            (r["auc"], r["average_precision"], r["calibration_gap"]), (1, 1, 0)
        )

    def test_no_events(self):
        rows = [(0.3, 0)]
        self.assertIsNone(metrics(rows)["auc"])
        self.assertIsNone(select(rows))
        self.assertEqual(confusion(rows, None)["tn"], 1)

    def test_cost(self):
        rows = [(0.8, 0), (0.6, 1), (0.2, 0)]
        self.assertIsNone(select(rows, 1, 2))
        self.assertEqual(select(rows, 3, 1), 0.6)
        self.assertEqual(confusion(rows, 0.6)["fp"], 1)

    def test_calibration(self):
        self.assertAlmostEqual(metrics([(0.2, 0), (0.2, 1)])["calibration_gap"], 0.3)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            metrics([(float("nan"), 0)])
        with self.assertRaises(ValueError):
            select([], miss_cost=-1)


class Experiment(unittest.TestCase):
    def setUp(self):
        self.rows = list(sample(size=100))

    def test_policy_independent_of_future(self):
        a, r, _ = run(self.rows)
        b, s, _ = run(
            self.rows[:80]
            + [(tuple(v * 2 for v in x), 1 - y) for x, y in self.rows[80:]]
        )
        self.assertEqual(a, b)
        self.assertEqual(r["policy"]["cutoff"], s["policy"]["cutoff"])

    def test_training_prefix(self):
        a, r, _ = run(self.rows)
        self.assertEqual(fit(self.rows[:60]), a)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "model.json"
            a = fit(self.rows)
            a.save(f, FEATURES)
            b = Logistic.read(f, FEATURES)
            self.assertEqual(a, b)
            x = self.rows[0][0]
            self.assertAlmostEqual(
                a(x), sigmoid(b.weights[0] + sum(b.contributions(x)))
            )
            with self.assertRaises(ValueError):
                Logistic.read(f, FEATURES[::-1])

    def test_score_csv(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "data.csv"
            f.write_text(",".join(FEATURES) + "\n10,1,2,3\n")
            self.assertEqual(list(load(f, False)), [((10, 1, 2, 3), None)])

    def test_noise(self):
        self.assertEqual(noisy(self.rows, 0, 1), self.rows)
        self.assertEqual(noisy(noisy(self.rows, 1, 2), 1, 2), self.rows)
        trials = list(sensitivity(self.rows, [0, 0.1], 3, 5))
        self.assertEqual(trials[0]["sd"], 0)
        self.assertGreater(trials[1]["sd"], 0)

    def test_bad_scaler(self):
        with self.assertRaises(ValueError):
            Logistic((1,), (0,), (1, 1))
