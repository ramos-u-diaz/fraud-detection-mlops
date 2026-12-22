"""Stage 8b: is the live traffic still like the data the model learned from?

A model is only as good as the match between what it sees now and what it was
trained on. When customers, products or fraudsters change, the inputs shift
("data drift"), and the model's scores can quietly get worse long before the
fraud labels arrive to prove it. Drift checks are the early warning.

Two steps:

    python -m fraud_detection.monitoring profile         # once per champion
    python -m fraud_detection.monitoring drift --days 1  # as often as you like
    python -m fraud_detection.monitoring drift --yesterday --publish  # the daily job

`profile` describes the training data for a handful of features (where the
deciles fall, how common each category is) plus the champion's score
distribution, and saves it to s3://<bucket>/monitoring/reference/v<N>/.

`drift` reads the inference log (what the Lambda actually scored), compares it
with that profile and saves a report to s3://<bucket>/monitoring/drift/. With
--publish it also sends a few numbers to CloudWatch, where alarms watch them
(stage 8c; .github/workflows/drift.yml runs this every day).

Two measures per feature:

- PSI (population stability index): split the reference into bins, then
  compare the share of live rows in each bin. 0 means identical. The usual
  rule of thumb: below 0.1 stable, 0.1 to 0.25 worth a look, above 0.25 a real
  shift. Works for numbers and categories, and counts missing values as their
  own bin, which matters here because missingness carries signal.
- KS statistic (numeric features only): the largest gap between the two
  cumulative distributions, from 0 to 1. We report the statistic, not a
  p-value: with thousands of rows every tiny difference is "significant", so
  the size of the gap is what matters.
"""

from __future__ import annotations

import argparse
import gzip
import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from fraud_detection.config import Settings, get_settings
from fraud_detection.features import add_features

# A short list a person can read in one report. These cover the main signals
# from EDA: amount, time of day, product and card type, email domain, device
# and identity, and the missing-value counts. TransactionDT is left out on
# purpose: it is a timestamp, so it "drifts" by definition.
NUMERIC_FEATURES = (
    "TransactionAmt",
    "hour",
    "C1",
    "C13",
    "D1",
    "dist1",
    "n_missing_D",
    "n_missing_M",
    "n_missing_V",
    "n_missing_id",
)
CATEGORICAL_FEATURES = (
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "DeviceType",
    "has_identity",
    "amt_is_whole_dollars",
)
SCORE = "fraud_probability"

N_BINS = 10
TOP_CATEGORIES = 20
SAMPLE_SIZE = 5_000
EPSILON = 1e-4  # stands in for an empty bin, so PSI never divides by zero
MISSING = "__missing__"
OTHER = "__other__"
MODERATE, SIGNIFICANT = 0.1, 0.25
MIN_ROWS = 500
METRIC_NAMESPACE = "FraudDetection"
METRIC_DIMENSIONS = [{"Name": "Model", "Value": "fraud-detector"}]


# --- the two measures -----------------------------------------------------------


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population stability index between two lists of bin shares."""
    expected = np.clip(np.asarray(expected, dtype=float), EPSILON, None)
    actual = np.clip(np.asarray(actual, dtype=float), EPSILON, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def ks_statistic(reference: np.ndarray, live: np.ndarray) -> float:
    """Largest gap between the two empirical cumulative distributions (0 to 1)."""
    reference, live = np.sort(reference), np.sort(live)
    if len(reference) == 0 or len(live) == 0:
        return float("nan")
    points = np.concatenate([reference, live])
    cdf_reference = np.searchsorted(reference, points, side="right") / len(reference)
    cdf_live = np.searchsorted(live, points, side="right") / len(live)
    return float(np.max(np.abs(cdf_reference - cdf_live)))


def status(value: float) -> str:
    if value >= SIGNIFICANT:
        return "significant"
    if value >= MODERATE:
        return "moderate"
    return "stable"


# --- binning ------------------------------------------------------------------


def numeric_edges(values: pd.Series) -> list[float]:
    """Inner decile cut points of the reference (duplicates removed)."""
    present = values.dropna().astype(float)
    if present.empty:
        return []
    return sorted(set(np.quantile(present, np.linspace(0, 1, N_BINS + 1)[1:-1]).tolist()))


def numeric_shares(values: pd.Series, edges: list[float]) -> list[float]:
    """Share of rows in each bin, plus a last bin for missing values."""
    values = pd.to_numeric(values, errors="coerce").astype(float)
    missing = values.isna()
    bins = np.searchsorted(edges, values[~missing], side="left")
    counts = np.bincount(bins, minlength=len(edges) + 1).tolist() + [int(missing.sum())]
    return (np.array(counts) / max(len(values), 1)).tolist()


def categorical_shares(values: pd.Series, categories: list[str]) -> list[float]:
    """Share of each known category, then 'other' (unseen), then missing."""
    missing = values.isna()
    labels = values[~missing].astype(str)
    known = labels.isin(categories)
    counts = [int((labels == c).sum()) for c in categories]
    counts += [int((~known).sum()), int(missing.sum())]
    return (np.array(counts) / max(len(values), 1)).tolist()


# --- reference profile ----------------------------------------------------------


def monitored_frame(raw: pd.DataFrame, raw_columns: list[str] | None = None) -> pd.DataFrame:
    """Raw inputs -> the columns we monitor, computed the same way for both sides.

    Live payloads leave empty fields out, so a whole column can be absent from
    a batch. Reindexing to the reference's raw columns puts them back as
    missing, so missing-value counts mean the same thing on both sides.
    """
    if raw_columns is not None:
        raw = raw.reindex(columns=raw_columns)
    featured = add_features(raw)
    wanted = [c for c in (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES) if c in featured.columns]
    return featured[wanted]


def build_profile(
    train: pd.DataFrame,
    validation_scores: pd.Series,
    alert_rate: float,
    model_version: str,
    settings: Settings,
    seed: int = 0,
) -> dict:
    """Describe the training inputs and the champion's validation scores.

    Features are profiled on the training period: that is what the model
    learned from. Scores are profiled on the validation period, because scores
    on the model's own training rows are overconfident and would make every
    live day look like drift.
    """
    raw_columns = [c for c in train.columns if c != settings.target_column]
    frame = monitored_frame(train[raw_columns])
    rng = np.random.default_rng(seed)

    def sample(values: pd.Series) -> list[float]:
        present = values.dropna().astype(float).to_numpy()
        if len(present) > SAMPLE_SIZE:
            present = rng.choice(present, SAMPLE_SIZE, replace=False)
        return np.round(present, 6).tolist()

    numeric = {}
    for name in NUMERIC_FEATURES:
        if name in frame:
            edges = numeric_edges(frame[name])
            numeric[name] = {
                "edges": edges,
                "expected": numeric_shares(frame[name], edges),
                "sample": sample(frame[name]),
            }
    categorical = {}
    for name in CATEGORICAL_FEATURES:
        if name in frame:
            top = frame[name].dropna().astype(str).value_counts().head(TOP_CATEGORIES)
            categories = top.index.tolist()
            categorical[name] = {
                "categories": categories,
                "expected": categorical_shares(frame[name], categories),
            }
    score_edges = numeric_edges(validation_scores)
    return {
        "model_version": str(model_version),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": len(train),
        "raw_columns": raw_columns,
        "numeric": numeric,
        "categorical": categorical,
        "score": {
            "edges": score_edges,
            "expected": numeric_shares(validation_scores, score_edges),
            "sample": sample(validation_scores),
            "alert_rate": float(alert_rate),
        },
    }


def validation_metrics(labels: pd.Series, scores: pd.DataFrame) -> dict:
    """The champion's metrics on the validation period, as the live baseline."""
    from fraud_detection.evaluate import decision_metrics, ranking_metrics

    ranking = ranking_metrics(labels, scores["fraud_probability"])
    decision = decision_metrics(labels, scores["is_alert"].astype(float), threshold=0.5)
    keep = ("precision", "recall", "alert_rate")
    return {**ranking, **{k: decision[k] for k in keep}}


def profile_key(settings: Settings, version: str) -> str:
    return f"{settings.monitoring_prefix}/reference/v{version}/profile.json"


# --- drift report -----------------------------------------------------------------


def drift_report(profile: dict, live: pd.DataFrame) -> dict:
    """Compare live rows (raw inputs + fraud_probability + is_alert) with the profile."""
    frame = monitored_frame(live.drop(columns=[SCORE, "is_alert"]), profile["raw_columns"])
    features = []
    for name, ref in profile["numeric"].items():
        live_values = frame[name] if name in frame else pd.Series(np.nan, index=frame.index)
        value = psi(ref["expected"], numeric_shares(live_values, ref["edges"]))
        features.append(
            {
                "feature": name,
                "type": "numeric",
                "psi": round(value, 4),
                "ks": round(ks_statistic(np.array(ref["sample"]), live_values.dropna()), 4),
                "live_missing_share": round(float(live_values.isna().mean()), 4),
                "status": status(value),
            }
        )
    for name, ref in profile["categorical"].items():
        live_values = frame[name] if name in frame else pd.Series(np.nan, index=frame.index)
        value = psi(ref["expected"], categorical_shares(live_values, ref["categories"]))
        features.append(
            {
                "feature": name,
                "type": "categorical",
                "psi": round(value, 4),
                "ks": None,
                "live_missing_share": round(float(live_values.isna().mean()), 4),
                "status": status(value),
            }
        )
    features.sort(key=lambda f: f["psi"], reverse=True)

    score = profile["score"]
    score_psi = psi(score["expected"], numeric_shares(live[SCORE], score["edges"]))
    return {
        "model_version": profile["model_version"],
        "live_rows": len(live),
        "enough_rows": len(live) >= MIN_ROWS,
        "score": {
            "psi": round(score_psi, 4),
            "ks": round(ks_statistic(np.array(score["sample"]), live[SCORE].dropna()), 4),
            "status": status(score_psi),
            "alert_rate_reference": round(score["alert_rate"], 4),
            "alert_rate_live": round(float(live["is_alert"].mean()), 4),
        },
        "max_feature_psi": features[0]["psi"] if features else 0.0,
        "features": features,
    }


def format_report(report: dict) -> str:
    lines = [
        f"Drift report for fraud-detector v{report['model_version']}: "
        f"{report['live_rows']} live transactions",
    ]
    if not report["enough_rows"]:
        lines.append(f"  (fewer than {MIN_ROWS} rows: treat these numbers as rough)")
    score = report["score"]
    lines += [
        f"  Scores: PSI {score['psi']:.3f} ({score['status']}), KS {score['ks']:.3f}; "
        f"alert rate {score['alert_rate_live']:.1%} live vs "
        f"{score['alert_rate_reference']:.1%} on validation",
        "",
        f"  {'feature':<22}{'PSI':>8}{'KS':>8}{'missing':>9}  status",
    ]
    for f in report["features"]:
        ks = f"{f['ks']:.3f}" if f["ks"] is not None else "-"
        lines.append(
            f"  {f['feature']:<22}{f['psi']:>8.3f}{ks:>8}"
            f"{f['live_missing_share']:>9.1%}  {f['status']}"
        )
    return "\n".join(lines)


# --- CloudWatch metrics -----------------------------------------------------------


def metric_data(report: dict | None, live_rows: int) -> list[dict]:
    """The numbers the alarms watch.

    LiveRows is always sent, so a quiet day is visible as a 0 rather than a gap.
    The drift numbers are only sent when there were enough rows: PSI on a
    handful of transactions is mostly noise, and a noisy metric teaches people
    to ignore its alarm.
    """

    def metric(name: str, value: float, unit: str = "None") -> dict:
        return {
            "MetricName": name,
            "Dimensions": METRIC_DIMENSIONS,
            "Value": float(value),
            "Unit": unit,
        }

    data = [metric("LiveRows", live_rows, "Count")]
    if report is not None and report["enough_rows"]:
        data += [
            metric("ScorePSI", report["score"]["psi"]),
            metric("MaxFeaturePSI", report["max_feature_psi"]),
            metric("AlertRate", report["score"]["alert_rate_live"]),
        ]
    return data


def publish_metrics(cloudwatch, report: dict | None, live_rows: int) -> list[str]:
    data = metric_data(report, live_rows)
    cloudwatch.put_metric_data(Namespace=METRIC_NAMESPACE, MetricData=data)
    return [d["MetricName"] for d in data]


# --- reading the inference log --------------------------------------------------


def log_days(end: date, days: int) -> list[date]:
    return [end - timedelta(days=offset) for offset in range(days - 1, -1, -1)]


def read_inference_log(s3, settings: Settings, days: list[date]) -> pd.DataFrame:
    """All logged rows for the given days: raw inputs plus score and decision."""
    rows = []
    prefix = f"{settings.monitoring_prefix}/inference"
    paginator = s3.get_paginator("list_objects_v2")
    for day in days:
        for page in paginator.paginate(Bucket=settings.bucket_name, Prefix=f"{prefix}/date={day}/"):
            for obj in page.get("Contents", []):
                body = s3.get_object(Bucket=settings.bucket_name, Key=obj["Key"])["Body"].read()
                for line in gzip.decompress(body).decode("utf-8").splitlines():
                    record = json.loads(line)
                    rows.append(
                        {
                            **record["inputs"],
                            SCORE: record[SCORE],
                            "is_alert": record["is_alert"],
                            "model_version": record["model_version"],
                        }
                    )
    return pd.DataFrame(rows)


# --- command line ---------------------------------------------------------------------


def _profile_command(args, settings: Settings) -> None:
    import boto3

    from fraud_detection.data import load_raw
    from fraud_detection.serving import Config, ModelCache, load_champion
    from fraud_detection.split import time_split

    s3 = boto3.client("s3", region_name=settings.aws_region)
    scorer, version = load_champion(s3, Config(bucket=settings.bucket_name), ModelCache())
    print(f"Profiling the reference data for champion v{version}...")
    split = time_split(load_raw(settings, nrows=args.nrows))
    validation_inputs = split.validation.drop(columns=[settings.target_column])
    scores = scorer.score(validation_inputs)
    profile = build_profile(
        split.train,
        scores["fraud_probability"],
        alert_rate=float(scores["is_alert"].mean()),
        model_version=version,
        settings=settings,
    )
    # What "good" looked like before launch, for the live performance report (8d).
    profile["validation_metrics"] = validation_metrics(
        split.validation[settings.target_column], scores
    )
    key = profile_key(settings, version)
    s3.put_object(Bucket=settings.bucket_name, Key=key, Body=json.dumps(profile).encode())
    print(f"Saved s3://{settings.bucket_name}/{key}")


def drift_window(args, today: date) -> tuple[date, int]:
    """Which days to read. --yesterday means the last complete UTC day."""
    if args.yesterday:
        return today - timedelta(days=1), 1
    return (date.fromisoformat(args.date) if args.date else today), args.days


def _drift_command(args, settings: Settings) -> None:
    import boto3

    s3 = boto3.client("s3", region_name=settings.aws_region)
    cloudwatch = boto3.client("cloudwatch", region_name=settings.aws_region)
    end, days = drift_window(args, datetime.now(timezone.utc).date())
    live = read_inference_log(s3, settings, log_days(end, days))
    if live.empty:
        message = f"No inference log rows in the {days} day(s) up to {end} (UTC)."
        if not args.publish:
            raise SystemExit(message)
        # A quiet day is not an error for the daily job: record it and stop.
        publish_metrics(cloudwatch, None, 0)
        print(message, "Published LiveRows=0.")
        return

    # Compare each model with its own reference: use the most common version.
    version = str(live["model_version"].mode().iloc[0])
    live = live[live["model_version"].astype(str) == version].drop(columns=["model_version"])
    key = profile_key(settings, version)
    try:
        body = s3.get_object(Bucket=settings.bucket_name, Key=key)["Body"].read()
    except s3.exceptions.NoSuchKey:
        raise SystemExit(
            f"No reference profile at s3://{settings.bucket_name}/{key}. "
            "Run: python -m fraud_detection.monitoring profile"
        ) from None
    report = drift_report(json.loads(body), live)
    report["window"] = {"end": str(end), "days": days}
    print(format_report(report))

    now = datetime.now(timezone.utc)
    out_key = f"{settings.monitoring_prefix}/drift/date={now:%Y-%m-%d}/report-{now:%H%M%S}.json"
    s3.put_object(Bucket=settings.bucket_name, Key=out_key, Body=json.dumps(report).encode())
    print(f"\nSaved s3://{settings.bucket_name}/{out_key}")
    if args.publish:
        names = publish_metrics(cloudwatch, report, len(live))
        print(f"Published to CloudWatch ({METRIC_NAMESPACE}): {', '.join(names)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Drift monitoring for the fraud model.")
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="describe the reference data for the champion")
    profile.add_argument("--nrows", type=int, default=None, help="read only the first N raw rows")
    perf = commands.add_parser(
        "performance", help="join delayed fraud labels to logged predictions"
    )
    perf.add_argument("--days", type=int, default=30, help="how many days of log to read")
    perf.add_argument("--publish", action="store_true", help="send metrics to CloudWatch")
    drift = commands.add_parser("drift", help="compare the inference log with the reference")
    drift.add_argument("--days", type=int, default=1, help="how many days of log to read")
    drift.add_argument("--date", default=None, help="last day to read (YYYY-MM-DD, UTC)")
    drift.add_argument(
        "--yesterday", action="store_true", help="read the last complete UTC day (daily job)"
    )
    drift.add_argument("--publish", action="store_true", help="send metrics to CloudWatch")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.command == "profile":
        _profile_command(args, settings)
    elif args.command == "performance":
        from fraud_detection.performance import performance_command

        performance_command(args, settings)
    else:
        _drift_command(args, settings)


if __name__ == "__main__":
    main()
