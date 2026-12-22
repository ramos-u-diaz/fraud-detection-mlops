"""Tests for drift monitoring: the measures, the profile and the report."""

import gzip
import io
import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import make_raw

from fraud_detection.config import Settings
from fraud_detection.monitoring import (
    build_profile,
    categorical_shares,
    drift_report,
    drift_window,
    format_report,
    ks_statistic,
    log_days,
    metric_data,
    numeric_edges,
    numeric_shares,
    psi,
    read_inference_log,
)
from fraud_detection.split import time_split

SETTINGS = Settings(bucket_name="test-bucket")


# --- the measures ---------------------------------------------------------------


def test_psi_is_zero_for_identical_shares_and_grows_with_shift():
    same = [0.25, 0.25, 0.25, 0.25]
    assert psi(same, same) == pytest.approx(0)
    small = psi(same, [0.3, 0.25, 0.25, 0.2])
    big = psi(same, [0.7, 0.1, 0.1, 0.1])
    assert 0 < small < 0.1 < 0.25 < big


def test_psi_survives_empty_bins():
    assert np.isfinite(psi([0.5, 0.5, 0.0], [0.4, 0.4, 0.2]))


def test_ks_statistic_matches_known_cases():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5_000)
    assert ks_statistic(a, a) == 0
    assert ks_statistic(a, rng.normal(0, 1, 5_000)) < 0.05
    assert ks_statistic(np.array([1.0, 2.0]), np.array([10.0, 20.0])) == 1


def test_numeric_shares_have_a_missing_bin_and_sum_to_one():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, np.nan, np.nan], dtype=float)
    edges = numeric_edges(values)
    shares = numeric_shares(values, edges)
    assert len(shares) == len(edges) + 2
    assert shares[-1] == pytest.approx(2 / 12)
    assert sum(shares) == pytest.approx(1)


def test_unseen_categories_count_as_other():
    shares = categorical_shares(pd.Series(["a", "b", "new", None]), ["a", "b"])
    assert shares == pytest.approx([0.25, 0.25, 0.25, 0.25])


# --- profile and report ------------------------------------------------------------


@pytest.fixture(scope="module")
def profile():
    raw = make_raw(4_000)
    split = time_split(raw)
    scores = pd.Series(np.random.default_rng(1).beta(1, 20, len(split.validation)))
    return build_profile(split.train, scores, alert_rate=0.1, model_version="3", settings=SETTINGS)


def live_rows(raw: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """What read_inference_log returns: inputs as sent (no label), score, decision."""
    live = raw.drop(columns=["isFraud"]).copy()
    live["fraud_probability"] = scores
    live["is_alert"] = scores >= 0.2
    return live


def test_profile_describes_features_and_scores(profile):
    assert profile["model_version"] == "3"
    assert "isFraud" not in profile["raw_columns"]
    assert {"TransactionAmt", "hour", "n_missing_V"} <= set(profile["numeric"])
    assert {"ProductCD", "card4", "has_identity"} <= set(profile["categorical"])
    assert sum(profile["numeric"]["TransactionAmt"]["expected"]) == pytest.approx(1)
    json.dumps(profile)  # must be plain JSON to store in S3


def test_traffic_like_the_reference_is_stable(profile):
    raw = make_raw(4_000, seed=11)
    scores = np.random.default_rng(2).beta(1, 20, len(raw))
    report = drift_report(profile, live_rows(raw, scores))
    assert report["max_feature_psi"] < 0.1
    assert report["score"]["status"] == "stable"
    assert all(f["status"] == "stable" for f in report["features"])


def test_shifted_amounts_and_scores_are_flagged(profile):
    raw = make_raw(4_000, seed=12)
    raw["TransactionAmt"] *= 5  # everything suddenly costs five times more
    scores = np.random.default_rng(3).beta(5, 10, len(raw))  # model much more alarmed
    report = drift_report(profile, live_rows(raw, scores))

    top = report["features"][0]
    assert top["feature"] == "TransactionAmt" and top["status"] == "significant"
    assert top["ks"] > 0.5
    assert report["score"]["status"] == "significant"
    assert "TransactionAmt" in format_report(report)


def test_columns_absent_from_live_payloads_count_as_missing(profile):
    raw = make_raw(1_000, seed=13).drop(columns=["V1", "D1"])  # never sent
    report = drift_report(profile, live_rows(raw, np.full(len(raw), 0.01)))
    d1 = next(f for f in report["features"] if f["feature"] == "D1")
    assert d1["live_missing_share"] == 1.0
    assert d1["status"] == "significant"  # half missing in training, all missing live


# --- reading the log -------------------------------------------------------------


class FakeS3:
    def __init__(self, objects):
        self.objects = objects

    def get_paginator(self, name):
        s3 = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for k in s3.objects if k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]} if keys else {}

        return Paginator()

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


def log_file(rows):
    lines = [
        json.dumps({"inputs": r, "fraud_probability": 0.1, "is_alert": False, "model_version": "3"})
        for r in rows
    ]
    return gzip.compress("\n".join(lines).encode())


def test_reads_only_the_requested_days():
    s3 = FakeS3(
        {
            "monitoring/inference/date=2026-01-01/a.jsonl.gz": log_file([{"TransactionAmt": 1}]),
            "monitoring/inference/date=2026-01-02/b.jsonl.gz": log_file(
                [{"TransactionAmt": 2}, {"TransactionAmt": 3}]
            ),
            "monitoring/inference/date=2026-01-03/c.jsonl.gz": log_file([{"TransactionAmt": 4}]),
        }
    )
    days = log_days(date(2026, 1, 2), 2)
    assert days == [date(2026, 1, 1), date(2026, 1, 2)]
    live = read_inference_log(s3, SETTINGS, days)
    assert live["TransactionAmt"].tolist() == [1, 2, 3]
    assert {"fraud_probability", "is_alert", "model_version"} <= set(live.columns)


# --- the daily job ------------------------------------------------------------------


def test_yesterday_means_the_last_complete_utc_day():
    args = SimpleNamespace(yesterday=True, date=None, days=7)
    assert drift_window(args, date(2026, 1, 10)) == (date(2026, 1, 9), 1)
    args = SimpleNamespace(yesterday=False, date="2026-01-05", days=3)
    assert drift_window(args, date(2026, 1, 10)) == (date(2026, 1, 5), 3)


def test_metrics_skip_drift_numbers_when_there_are_too_few_rows(profile):
    raw = make_raw(4_000, seed=11)
    report = drift_report(profile, live_rows(raw, np.full(len(raw), 0.05)))
    names = [m["MetricName"] for m in metric_data(report, report["live_rows"])]
    assert names == ["LiveRows", "ScorePSI", "MaxFeaturePSI", "AlertRate"]

    small = drift_report(profile, live_rows(make_raw(50, seed=3), np.full(50, 0.05)))
    assert [m["MetricName"] for m in metric_data(small, 50)] == ["LiveRows"]
    quiet = metric_data(None, 0)
    assert quiet[0]["Value"] == 0 and quiet[0]["Dimensions"][0]["Value"] == "fraud-detector"
