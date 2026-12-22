"""Tests for live performance on delayed labels."""

import io

import numpy as np
import pandas as pd
import pytest

from fraud_detection.config import Settings
from fraud_detection.performance import (
    MIN_FRAUD,
    format_performance,
    join_labels,
    performance_metrics,
    performance_report,
    read_labels,
    wilson_interval,
)

SETTINGS = Settings(bucket_name="test-bucket")


def test_wilson_interval_is_sensible():
    lo, hi = wilson_interval(7, 10)
    assert lo < 0.7 < hi and 0 <= lo and hi <= 1
    narrow = wilson_interval(700, 1000)
    assert narrow[1] - narrow[0] < hi - lo  # more data, tighter interval
    assert wilson_interval(10, 10)[1] == 1.0  # never above 100%
    assert all(np.isnan(wilson_interval(0, 0)))


def test_join_keeps_only_labeled_and_the_last_score():
    live = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 3],
            "fraud_probability": [0.9, 0.1, 0.2, 0.8],
            "is_alert": [True, False, False, True],
        }
    )
    labels = pd.DataFrame({"TransactionID": [1, 3, 99], "isFraud": [1, 1, 0]})
    joined = join_labels(live, labels, SETTINGS)
    assert joined["TransactionID"].tolist() == [1, 3]
    assert joined["fraud_probability"].tolist() == [0.9, 0.8]  # rescored 3 keeps the last


def make_joined(n: int, frauds: int, caught: int, false_alarms: int) -> pd.DataFrame:
    y = np.zeros(n, dtype=int)
    y[:frauds] = 1
    alert = np.zeros(n, dtype=bool)
    alert[:caught] = True
    alert[frauds : frauds + false_alarms] = True
    rng = np.random.default_rng(0)
    probability = np.where(alert, rng.uniform(0.5, 1, n), rng.uniform(0, 0.5, n))
    return pd.DataFrame(
        {
            "TransactionID": range(n),
            "fraud_probability": probability,
            "is_alert": alert,
            "isFraud": y,
        }
    )


def test_report_counts_decisions_and_compares_with_validation():
    joined = make_joined(n=1_000, frauds=40, caught=30, false_alarms=90)
    reference = {"recall": 0.777, "precision": 0.232, "pr_auc": 0.607, "roc_auc": 0.925}
    report = performance_report(joined, scored_rows=1_250, settings=SETTINGS, reference=reference)

    assert report["label_coverage"] == 0.8
    assert report["frauds"] == 40 and report["enough_frauds"]
    assert report["recall"] == 0.75
    assert report["precision"] == 0.25
    lo, hi = report["recall_95"]
    assert lo < 0.75 < hi
    assert report["cost"] == 10 * 100 + 90 * 5
    text = format_performance(report)
    assert "validation 0.777" in text and "recall" in text


def test_metrics_wait_for_enough_frauds():
    few = performance_report(
        make_joined(n=500, frauds=MIN_FRAUD - 1, caught=10, false_alarms=5), 500, SETTINGS
    )
    assert [m["MetricName"] for m in performance_metrics(few)] == ["LabeledRows"]
    many = performance_report(
        make_joined(n=500, frauds=40, caught=30, false_alarms=5), 500, SETTINGS
    )
    names = [m["MetricName"] for m in performance_metrics(many)]
    assert names == ["LabeledRows", "LiveRecall", "LivePrecision", "LivePRAUC"]


def test_no_labels_yet_is_reported_not_an_error():
    empty = make_joined(n=10, frauds=1, caught=1, false_alarms=0).iloc[0:0]
    report = performance_report(empty, scored_rows=300, settings=SETTINGS)
    assert report["labeled_rows"] == 0
    assert "no labels have arrived" in format_performance(report)
    assert [m["MetricName"] for m in performance_metrics(report)] == ["LabeledRows"]


class FakeS3:
    def __init__(self, objects):
        self.objects = objects

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]}

        return Paginator()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


def test_reads_every_label_file_newest_wins():
    s3 = FakeS3(
        {
            "monitoring/labels/replay-1.csv": b"TransactionID,isFraud,period\n1,0,test\n2,1,test\n",
            "monitoring/labels/replay-2.csv": b"TransactionID,isFraud,period\n2,0,test\n3,1,test\n",
        }
    )
    labels = read_labels(s3, SETTINGS).sort_values("TransactionID")
    assert labels["TransactionID"].tolist() == [1, 2, 3]
    assert labels["isFraud"].tolist() == [0, 0, 1]


def test_validation_metrics_baseline():
    from fraud_detection.monitoring import validation_metrics

    labels = pd.Series([0, 0, 1, 1])
    scores = pd.DataFrame(
        {"fraud_probability": [0.1, 0.6, 0.4, 0.9], "is_alert": [False, True, False, True]}
    )
    baseline = validation_metrics(labels, scores)
    assert baseline["recall"] == pytest.approx(0.5)
    assert baseline["precision"] == pytest.approx(0.5)
    assert {"pr_auc", "roc_auc", "fraud_rate", "alert_rate"} <= set(baseline)
