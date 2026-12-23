"""Tests for the dashboard's data loading (no browser, no AWS)."""

import gzip
import io
import json
from datetime import date, datetime, timezone

import pytest

from fraud_detection.config import Settings
from fraud_detection.dashboard_data import (
    alarm_states,
    daily_traffic,
    history,
    load_reports,
    read_champion,
    read_scores,
    report_time,
)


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
        if Key not in self.objects:
            raise KeyError(Key)
        return {"Body": io.BytesIO(self.objects[Key])}


def js(obj) -> bytes:
    return json.dumps(obj).encode()


def test_report_time_reads_both_key_styles():
    utc = timezone.utc
    assert report_time("monitoring/drift/date=2026-12-20/report-063112.json") == datetime(
        2026, 12, 20, 6, 31, 12, tzinfo=utc
    )
    assert report_time("monitoring/comparisons/20261223T003531.json") == datetime(
        2026, 12, 23, 0, 35, 31, tzinfo=utc
    )
    assert report_time("monitoring/drift/notes.txt") is None


def test_reports_come_back_oldest_first_and_reshape_into_history():
    s3 = FakeS3(
        {
            "monitoring/drift/date=2026-12-21/report-063000.json": js(
                {"model_version": "1", "live_rows": 800, "score": {"psi": 0.2}}
            ),
            "monitoring/drift/date=2026-12-20/report-063000.json": js(
                {"model_version": "1", "live_rows": 500, "score": {"psi": 0.03}}
            ),
            "monitoring/performance/date=2026-12-21/report-063100.json": js({"labeled_rows": 0}),
        }
    )
    drift = load_reports(s3, Settings(), "drift")
    assert [r["live_rows"] for r in drift] == [500, 800]
    trend = history(drift, "drift")
    assert trend["score_psi"].tolist() == [0.03, 0.2]

    # A performance report with no labels yet still makes a row, just without recall.
    perf = history(load_reports(s3, Settings(), "performance"), "performance")
    assert perf["recall"].isna().all() and perf["labeled_rows"].tolist() == [0]

    with pytest.raises(ValueError):
        load_reports(s3, Settings(), "models")


def test_scores_keep_time_and_version_but_not_inputs():
    lines = [
        {
            "inputs": {"TransactionID": i, "TransactionAmt": 10.0},
            "fraud_probability": 0.9 if i == 2 else 0.01,
            "is_alert": i == 2,
            "model_version": "1",
            "scored_at": f"2026-12-2{i}T10:00:00.123456+00:00",
        }
        for i in (1, 2)
    ]
    s3 = FakeS3(
        {
            f"monitoring/inference/date=2026-12-2{i}/x.jsonl.gz": gzip.compress(
                (json.dumps(line) + "\n").encode()
            )
            for i, line in zip((1, 2), lines, strict=True)
        }
    )
    scores = read_scores(s3, Settings(), [date(2026, 12, 21), date(2026, 12, 22)])
    assert scores["transaction_id"].tolist() == [1, 2]
    assert "TransactionAmt" not in scores
    traffic = daily_traffic(scores)
    assert traffic["transactions"].tolist() == [1, 1]
    assert traffic["alert_rate"].tolist() == [0.0, 1.0]

    empty = read_scores(s3, Settings(), [date(2026, 1, 1)])
    assert empty.empty and daily_traffic(empty).empty


def test_champion_pointer_is_optional():
    pointer = {"version": "1", "updated_at": "2026-12-01T00:00:00+00:00"}
    s3 = FakeS3({"models/fraud-detector/champion.json": js(pointer)})
    assert read_champion(s3, Settings()) == pointer
    assert read_champion(FakeS3({}), Settings()) is None


def test_alarm_states_mark_missing_alarms():
    class FakeCloudWatch:
        def describe_alarms(self, AlarmNames):
            return {
                "MetricAlarms": [
                    {"AlarmName": "fraud-score-drift", "StateValue": "OK", "MetricName": "ScorePSI"}
                ]
            }

    states = {a["name"]: a["state"] for a in alarm_states(FakeCloudWatch())}
    assert states == {
        "fraud-score-drift": "OK",
        "fraud-alert-rate": "MISSING",
        "fraud-live-recall": "MISSING",
    }
