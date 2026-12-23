"""Everything the dashboard shows, read from S3 and CloudWatch (stage 8f).

The dashboard (dashboard/app.py) is only layout. Loading and reshaping live
here so they can be tested without a browser and reused in a notebook:

    from fraud_detection.dashboard_data import load_reports, history
    history(load_reports(s3, settings, "drift"), "drift")

Nothing here computes a new metric. The daily job, `monitoring performance`
and `compare` already did the work and saved their reports; the dashboard just
reads the latest ones, plus the raw scores from the inference log.
"""

from __future__ import annotations

import gzip
import json
import re
from datetime import date, datetime, timezone

import pandas as pd

from fraud_detection.config import Settings

ALARM_NAMES = ("fraud-score-drift", "fraud-alert-rate", "fraud-live-recall")
REPORT_KINDS = ("drift", "performance", "comparisons")
POINTER_KEY = "models/fraud-detector/champion.json"

_DATED = re.compile(r"date=(\d{4}-\d{2}-\d{2})/report-(\d{6})\.json$")
_STAMPED = re.compile(r"(\d{8}T\d{6})\.json$")


def report_time(key: str) -> datetime | None:
    """When a report was written, from its key (all reports carry it in the name)."""
    if m := _DATED.search(key):
        return datetime.strptime(m[1] + m[2], "%Y-%m-%d%H%M%S").replace(tzinfo=timezone.utc)
    if m := _STAMPED.search(key):
        return datetime.strptime(m[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    return None


def _keys(s3, bucket: str, prefix: str) -> list[str]:
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys += [obj["Key"] for obj in page.get("Contents", [])]
    return sorted(keys)


def load_reports(s3, settings: Settings, kind: str, limit: int = 90) -> list[dict]:
    """The newest `limit` reports of one kind, oldest first, each with a `written_at`."""
    if kind not in REPORT_KINDS:
        raise ValueError(f"kind must be one of {REPORT_KINDS}")
    prefix = f"{settings.monitoring_prefix}/{kind}/"
    reports = []
    for key in _keys(s3, settings.bucket_name, prefix)[-limit:]:
        written = report_time(key)
        if written is None:
            continue
        body = s3.get_object(Bucket=settings.bucket_name, Key=key)["Body"].read()
        reports.append({**json.loads(body), "written_at": written, "key": key})
    return sorted(reports, key=lambda r: r["written_at"])


def history(reports: list[dict], kind: str) -> pd.DataFrame:
    """One row per report with the numbers worth plotting over time."""
    rows = []
    for r in reports:
        row = {"written_at": r["written_at"]}
        if kind == "drift":
            row |= {
                "model_version": r.get("model_version"),
                "live_rows": r.get("live_rows", 0),
                "score_psi": r.get("score", {}).get("psi"),
                "max_feature_psi": r.get("max_feature_psi"),
                "alert_rate": r.get("score", {}).get("alert_rate_live"),
            }
        elif kind == "performance":
            recall_95 = r.get("recall_95") or [None, None]
            row |= {
                "labeled_rows": r.get("labeled_rows", 0),
                "frauds": r.get("frauds", 0),
                "recall": r.get("recall"),
                "recall_low": recall_95[0],
                "recall_high": recall_95[1],
                "precision": r.get("precision"),
                "pr_auc": r.get("pr_auc"),
            }
        else:
            raise ValueError("history is for drift and performance reports")
        rows.append(row)
    return pd.DataFrame(rows)


def read_champion(s3, settings: Settings) -> dict | None:
    """The pointer the Lambda follows: which version is live and since when."""
    try:
        body = s3.get_object(Bucket=settings.bucket_name, Key=POINTER_KEY)["Body"].read()
    except Exception:
        return None
    return json.loads(body)


def read_scores(s3, settings: Settings, days: list[date]) -> pd.DataFrame:
    """Score, decision, model version and time of every logged prediction.

    Leaves the raw inputs out, so a month of traffic stays small in memory.
    """
    rows = []
    prefix = f"{settings.monitoring_prefix}/inference"
    for day in days:
        for key in _keys(s3, settings.bucket_name, f"{prefix}/date={day}/"):
            body = s3.get_object(Bucket=settings.bucket_name, Key=key)["Body"].read()
            for line in gzip.decompress(body).decode("utf-8").splitlines():
                if not line:
                    continue
                record = json.loads(line)
                rows.append(
                    {
                        "transaction_id": record.get("inputs", {}).get(settings.id_column),
                        "scored_at": record.get("scored_at"),
                        "fraud_probability": record["fraud_probability"],
                        "is_alert": bool(record["is_alert"]),
                        "model_version": str(record["model_version"]),
                    }
                )
    frame = pd.DataFrame(
        rows,
        columns=["transaction_id", "scored_at", "fraud_probability", "is_alert", "model_version"],
    )
    frame["scored_at"] = pd.to_datetime(frame["scored_at"], utc=True, format="ISO8601")
    return frame


def daily_traffic(scores: pd.DataFrame) -> pd.DataFrame:
    """Transactions, alerts and alert rate per UTC day."""
    if scores.empty:
        return pd.DataFrame(columns=["day", "transactions", "alerts", "alert_rate"])
    day = scores["scored_at"].dt.floor("D")
    out = (
        scores.assign(day=day)
        .groupby("day")
        .agg(transactions=("is_alert", "size"), alerts=("is_alert", "sum"))
        .reset_index()
    )
    out["alert_rate"] = out["alerts"] / out["transactions"]
    return out


def alarm_states(cloudwatch, names: tuple[str, ...] = ALARM_NAMES) -> list[dict]:
    """State of each monitoring alarm: OK, ALARM or INSUFFICIENT_DATA."""
    found = {
        a["AlarmName"]: a
        for a in cloudwatch.describe_alarms(AlarmNames=list(names)).get("MetricAlarms", [])
    }
    states = []
    for name in names:
        alarm = found.get(name)
        states.append(
            {
                "name": name,
                "state": alarm["StateValue"] if alarm else "MISSING",
                "reason": alarm.get("StateReason", "") if alarm else "Not created yet",
                "metric": alarm.get("MetricName", "") if alarm else "",
            }
        )
    return states
