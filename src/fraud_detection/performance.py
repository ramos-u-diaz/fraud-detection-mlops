"""Stage 8d: is the live model still catching fraud?

Drift (8b) is an early warning that the inputs changed. This is the real check:
did the model's decisions turn out right? It can only run once the truth is
known, and for fraud that takes weeks, when cardholders dispute charges. So it
always looks back over a window (30 days by default) and only counts the
transactions whose labels have arrived.

    python -m fraud_detection.monitoring performance --days 30

It joins two things by TransactionID:
- the inference log: what the model scored and whether it raised an alert;
- the labels under monitoring/labels/ (written by replay, standing in for
  fraud reports).

Live numbers come from far fewer fraud cases than validation did, so each comes
with a 95% interval. "Recall 0.71 (0.60 to 0.80)" from 73 frauds and "recall
0.71" from 7 frauds are very different statements.
"""

from __future__ import annotations

import io
import json
import math
from datetime import datetime, timezone

import pandas as pd

from fraud_detection.config import Settings
from fraud_detection.evaluate import Costs, decision_metrics, ranking_metrics

MIN_FRAUD = 30  # fewer known frauds than this and recall is too uncertain to alarm on
METRIC_NAMESPACE = "FraudDetection"
METRIC_DIMENSIONS = [{"Name": "Model", "Value": "fraud-detector"}]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion such as recall (caught frauds / all frauds).

    The Wilson interval behaves well for small counts and for values near 0 or 1,
    where the textbook "p ± 1.96·sqrt(p(1-p)/n)" gives nonsense like 105%.
    """
    if total == 0:
        return (float("nan"), float("nan"))
    p = successes / total
    centre = (p + z**2 / (2 * total)) / (1 + z**2 / total)
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return (max(0.0, centre - half), min(1.0, centre + half))


def read_labels(s3, settings: Settings) -> pd.DataFrame:
    """Every label file under monitoring/labels/, newest label per transaction."""
    frames = []
    paginator = s3.get_paginator("list_objects_v2")
    prefix = f"{settings.monitoring_prefix}/labels/"
    for page in paginator.paginate(Bucket=settings.bucket_name, Prefix=prefix):
        for obj in page.get("Contents", []):
            body = s3.get_object(Bucket=settings.bucket_name, Key=obj["Key"])["Body"].read()
            frames.append(pd.read_csv(io.BytesIO(body)))
    if not frames:
        return pd.DataFrame(columns=[settings.id_column, settings.target_column])
    labels = pd.concat(frames, ignore_index=True)
    # Keep which period each label came from: comparing models (stage 8e) must
    # skip transactions that a challenger trained on.
    columns = [settings.id_column, settings.target_column]
    columns += [c for c in ("period",) if c in labels.columns]
    return labels.drop_duplicates(settings.id_column, keep="last")[columns]


def join_labels(live: pd.DataFrame, labels: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Logged predictions that have a label. A transaction scored twice keeps its last score."""
    predictions = live[[settings.id_column, "fraud_probability", "is_alert"]].drop_duplicates(
        settings.id_column, keep="last"
    )
    predictions = predictions.astype({settings.id_column: "int64"})
    labels = labels.astype({settings.id_column: "int64"})
    return predictions.merge(labels, on=settings.id_column, how="inner")


def performance_report(
    joined: pd.DataFrame,
    scored_rows: int,
    settings: Settings,
    reference: dict | None = None,
    costs: Costs | None = None,
) -> dict:
    costs = costs or Costs()
    y = joined[settings.target_column].astype(int).to_numpy()
    alerts = joined["is_alert"].astype(bool).to_numpy()
    frauds = int(y.sum())
    report = {
        "scored_rows": scored_rows,
        "labeled_rows": len(joined),
        "label_coverage": round(len(joined) / scored_rows, 4) if scored_rows else 0.0,
        "frauds": frauds,
        "enough_frauds": frauds >= MIN_FRAUD,
        "reference": reference,
    }
    if len(joined) == 0:
        return report

    decision = decision_metrics(y, alerts.astype(float), threshold=0.5, costs=costs)
    caught = decision["true_positives"]
    report.update(
        {
            "fraud_rate": round(float(y.mean()), 4),
            "precision": round(decision["precision"], 4),
            "precision_95": [round(v, 4) for v in wilson_interval(caught, int(alerts.sum()))],
            "recall": round(decision["recall"], 4),
            "recall_95": [round(v, 4) for v in wilson_interval(caught, frauds)],
            "alert_rate": round(decision["alert_rate"], 4),
            "cost": decision["cost"],
            "cost_no_model": decision["cost_no_model"],
        }
    )
    if 0 < frauds < len(y):
        ranking = ranking_metrics(y, joined["fraud_probability"].to_numpy())
        report["pr_auc"] = round(ranking["pr_auc"], 4)
        report["roc_auc"] = round(ranking["roc_auc"], 4)
    return report


def format_performance(report: dict) -> str:
    lines = [
        f"Live performance: {report['labeled_rows']} of {report['scored_rows']} scored "
        f"transactions have a label ({report['label_coverage']:.0%}), "
        f"{report['frauds']} of them fraud",
    ]
    if report["labeled_rows"] == 0:
        return lines[0] + "\n  Nothing to measure yet: no labels have arrived for this window."
    if not report["enough_frauds"]:
        lines.append(f"  (fewer than {MIN_FRAUD} frauds: the intervals below are wide)")
    ref = report.get("reference") or {}

    def vs(name: str) -> str:
        return f"   validation {ref[name]:.3f}" if name in ref else ""

    lo, hi = report["recall_95"]
    plo, phi = report["precision_95"]
    lines += [
        f"  recall     {report['recall']:.3f}  (95%: {lo:.2f} to {hi:.2f}){vs('recall')}",
        f"  precision  {report['precision']:.3f}  (95%: {plo:.2f} to {phi:.2f}){vs('precision')}",
    ]
    if "pr_auc" in report:
        lines.append(f"  PR-AUC     {report['pr_auc']:.3f}{vs('pr_auc')}")
        lines.append(f"  ROC-AUC    {report['roc_auc']:.3f}{vs('roc_auc')}")
    lines += [
        f"  alert rate {report['alert_rate']:.1%}, fraud rate {report['fraud_rate']:.1%}",
        f"  cost {report['cost']:,.0f} vs {report['cost_no_model']:,.0f} with no model",
    ]
    return "\n".join(lines)


def performance_metrics(report: dict) -> list[dict]:
    """LabeledRows always; recall, precision and PR-AUC only with enough frauds."""

    def metric(name: str, value: float, unit: str = "None") -> dict:
        return {
            "MetricName": name,
            "Dimensions": METRIC_DIMENSIONS,
            "Value": float(value),
            "Unit": unit,
        }

    data = [metric("LabeledRows", report["labeled_rows"], "Count")]
    if report["enough_frauds"]:
        data += [
            metric("LiveRecall", report["recall"]),
            metric("LivePrecision", report["precision"]),
        ]
        if "pr_auc" in report:
            data.append(metric("LivePRAUC", report["pr_auc"]))
    return data


def performance_command(args, settings: Settings) -> None:
    import boto3

    from fraud_detection.monitoring import log_days, profile_key, read_inference_log

    s3 = boto3.client("s3", region_name=settings.aws_region)
    today = datetime.now(timezone.utc).date()
    live = read_inference_log(s3, settings, log_days(today, args.days))
    labels = read_labels(s3, settings)
    joined = join_labels(live, labels, settings) if not live.empty else live

    reference = None
    if not live.empty:
        version = str(live["model_version"].mode().iloc[0])
        try:
            body = s3.get_object(Bucket=settings.bucket_name, Key=profile_key(settings, version))
            reference = json.loads(body["Body"].read()).get("validation_metrics")
        except s3.exceptions.NoSuchKey:
            pass

    report = performance_report(joined, len(live), settings, reference)
    report["window_days"] = args.days
    print(format_performance(report))

    now = datetime.now(timezone.utc)
    key = f"{settings.monitoring_prefix}/performance/date={now:%Y-%m-%d}/report-{now:%H%M%S}.json"
    s3.put_object(
        Bucket=settings.bucket_name, Key=key, Body=json.dumps(report, default=float).encode()
    )
    print(f"\nSaved s3://{settings.bucket_name}/{key}")
    if args.publish:
        data = performance_metrics(report)
        cloudwatch = boto3.client("cloudwatch", region_name=settings.aws_region)
        cloudwatch.put_metric_data(Namespace=METRIC_NAMESPACE, MetricData=data)
        print(f"Published to CloudWatch: {', '.join(d['MetricName'] for d in data)}")
