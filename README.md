# Driftwatch

A logistic regression for next-month cancellations, implemented in Python with no external packages.

On the synthetic holdout, **39 of the 48** subscribers with the highest scores cancelled. That catches 39 of 161 cancellations (24.2% recall). If you only looked at the 81.25% precision, you would miss how many cancellations fall outside that group.

[Change the review budget in the browser](https://vhursevich.github.io/driftwatch/). Every dot comes from the held-out cohort. The slider replays a ranking with known outcomes. Changing it after seeing the results is exploratory.

## Pick a threshold before opening the test set

~~~sh
python3 -m study fit run_outputs/first --miss 4 --alarm 1
python3 -m study score run_outputs/first/model.json next_month.csv
python3 -m study noise --repeats 5 --jobs 4
~~~

Use a fresh output directory. With no --csv argument, the model learns its standardization and weights from the earliest 1,440 synthetic rows. The next 480 choose the cutoff minimizing four times missed cancellations plus false alarms. Equal scores enter together. With equal cost the shorter list wins.

On the final 480 rows this policy flags 223, including 120 of 161 cancellations and 103 false alarms. Its cutoff is about 0.251. The fitted model scores 0.797 ROC AUC, 0.675 average precision and 0.1692 Brier. These results belong to the three-way split used in the interactive demo.

* model.json freezes the column order, centers, scales, intercept and slopes. Score accepts the four feature columns without labels, emitting one JSON object per record. The intercept and per-feature terms add up to the log odds. They describe the model and cannot establish causation.
* metrics.json includes a training-rate baseline, tie-aware ranking metrics, ten fixed probability bins and the validation policy. holdout.csv carries the actual scores and labels, in input order.
* noise independently flips **training** labels at rates of 0, 5, 15 and 30 percent. Each seed reuses the same random draws across rates. The target cohort stays clean. The stress run uses 80 gradient steps per fit, including its zero-noise reference. The reported standard deviation measures variation from label corruption on this one split.

For a chronological file use `python3 -m study fit run_outputs/custom --csv snapshots.csv`. Require at least 50 rows and both outcomes in the first 60%. The caller must enforce mature labels at the split boundaries, for example by leaving a full outcome window between cohorts. Row order alone cannot guarantee this.

## Reproduce the original two-way baseline

Python 3.10+ and the standard library are enough.

```sh
python3 churn.py
python3 report.py
python3 -m unittest -v
```

The seeded generator produces 2,400 **synthetic** subscription snapshots with a gradual increase in cancellation risk. The first 1,920 rows set the feature scales and model weights. The last 480 stay out of training.

| Holdout measurement | Result |
| --- | ---: |
| Cancellation rate | 33.54% |
| Precision among the 48 highest scores | 81.25% |
| Brier score, constant forecast | 0.2243 |
| Brier score, fitted model | 0.1685 |

The Brier score is the mean squared error of the predicted probabilities. Lower is better. The fitted model has an advantage here because the generator itself uses a logistic function.

## Bring a CSV

Run `python3 churn.py snapshots.csv`. Use one row per subscriber, oldest snapshot first. Fields are nonnegative counts, followed by a binary label indicating cancellation in the **following** month.

```csv
inactive_days,sessions,tenure_months,tickets,churn
8,17,9,1,0
23,2,14,3,1
```

Supply at least 20 rows with both outcomes in the first 80%. Compute sessions and tickets over the month ending at the snapshot. Including later support contacts would leak the outcome. The plot always uses the built-in fixture so local input stays out of the published figure.

A high score indicates risk. To estimate whether reaching out changes that risk, run a separate randomized experiment.
