# Retraining runbook (stage 8e)

A model is retrained when the monitoring says the world moved on, not on a
whim. Retraining is cheap; changing what is live is not. So every challenger
has to beat the champion on the same recent, labeled transactions before it
goes live, and a person makes the final call.

## When to retrain

| Signal | Where you see it | What it means |
|---|---|---|
| `fraud-live-recall` alarm | CloudWatch, email if subscribed | The model is missing more fraud than it used to. Retrain. |
| `fraud-score-drift` alarm several days in a row | CloudWatch, drift reports | The model sees different traffic. Retrain and compare. |
| A single drifting feature | Drift report | Usually no action. Inputs drift without hurting the model (see the 8b reports). |
| A regular schedule, say monthly | Calendar | Fraud patterns change slowly. Newer data rarely hurts, and the comparison below protects you if it does. |

## Steps

Run these on the machine that has the raw data and `mlflow.db`.

**1. Prepare data with more recent months in training.**

```
python -m fraud_detection.prepare --validation-fraction 0.05
```

The champion trained on the oldest 70% of transactions. This trains on 80% by
shrinking validation to 5% (still about 29,000 rows and 1,000 frauds, enough
for early stopping and the threshold). The test month stays exactly the same,
so it remains unseen.

**2. Train and register the challenger.**

```
python -m fraud_detection.training --model xgboost
python -m fraud_detection.registry register --run-id latest
```

No `--final`: the test month was scored once already. From now on the live,
labeled transactions are the fair test. `register` labels the new version
`challenger`.

**3. Compare on the same live transactions.**

```
python -m fraud_detection.compare --days 30
```

Both models rescore the labeled transactions in the inference log, each with
its own threshold. The report gives PR-AUC, recall, precision and cost for
each, plus 95% intervals for the difference from a paired bootstrap.
Labeled rows from the validation period are left out automatically, because
the challenger trained on them.

| Recommendation | Meaning |
|---|---|
| `PROMOTE` | The challenger is cheaper and the whole cost interval is below zero. |
| `KEEP CHAMPION` | The challenger is reliably more expensive. |
| `KEEP CHAMPION (NO CLEAR DIFFERENCE)` | The data cannot tell them apart. Keep what works, or replay more labeled traffic and compare again. |

**4. Promote (only if you agree).**

```
python -m fraud_detection.registry promote --version N
python -m fraud_detection.registry export --upload
python -m fraud_detection.monitoring profile
```

`export --upload` rewrites `champion.json`, and running Lambdas switch to the
new model within 5 minutes, with no redeploy. `profile` gives drift monitoring
the new model's reference, so tomorrow's drift check compares against the
right baseline.

**Rolling back** is the same three commands with the old version number.

## Why a person makes the call

The comparison is evidence, not a decision. It cannot see things like a
regulator's question about a feature, a known data problem in last week's
labels, or a business change in what a false alarm costs. In larger teams this
step is an approval in a pipeline tool; here it is you, reading the report.
