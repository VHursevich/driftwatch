# Driftwatch

If you can only follow up with 10% of subscribers, how much churn will you find?

![Observed cancellation rates for ten equal groups ranked by predicted risk](deciles.svg)

Driftwatch fits logistic regression from scratch in Python. It sorts the newest subscriptions by risk and compares the predictions with a constant forecast based on the training period.

## Reproduce the experiment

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
