"""Tests for the replay command, with a fake Kinesis and S3."""

import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from conftest import make_raw

from fraud_detection.config import Settings
from fraud_detection.replay import labels_table, save_labels, select_window, send, to_payloads
from fraud_detection.split import time_split

SETTINGS = Settings(bucket_name="test-bucket")


class FakeKinesis:
    def __init__(self, fail_first: int = 0):
        self.batches: list[list[dict]] = []
        self.fail_first = fail_first

    def put_records(self, StreamName, Records):
        assert StreamName == "test-stream"
        self.batches.append(Records)
        failed, self.fail_first = self.fail_first, 0
        results = [{"ErrorCode": "Throttled"} if i < failed else {} for i in range(len(Records))]
        return {"FailedRecordCount": failed, "Records": results}


class FakeS3:
    def __init__(self):
        self.objects = {}

    def put_object(self, Bucket, Key, Body):
        assert Bucket == "test-bucket"
        self.objects[Key] = Body


def test_window_comes_from_the_requested_period_in_time_order():
    raw = make_raw(2_000)
    window = select_window(raw, "test", n=50, offset=10)
    test_part = time_split(raw).test
    assert len(window) == 50
    assert window["TransactionDT"].min() >= test_part["TransactionDT"].min()
    assert window["TransactionDT"].is_monotonic_increasing
    pd.testing.assert_frame_equal(window, test_part.iloc[10:60])


def test_bad_period_or_offset_is_rejected():
    raw = make_raw(500)
    with pytest.raises(ValueError, match="period"):
        select_window(raw, "train", n=10)
    with pytest.raises(ValueError, match="offset"):
        select_window(raw, "test", n=10, offset=10_000)


def test_payloads_hide_the_label_and_drop_empty_fields():
    window = make_raw(20).head(5)
    window.loc[window.index[0], "TransactionAmt"] = np.nan
    payloads = to_payloads(window, SETTINGS)
    assert len(payloads) == 5
    assert all("isFraud" not in p for p in payloads)
    assert "TransactionAmt" not in payloads[0]  # missing value left out, not sent as NaN
    json.dumps(payloads)  # plain JSON, no numpy types


def test_send_batches_and_retries_throttled_records():
    payloads = [{"TransactionID": i, "TransactionAmt": 1.0} for i in range(250)]
    kinesis = FakeKinesis(fail_first=3)
    sent = send(kinesis, "test-stream", payloads, batch_size=100, pause=0)
    assert sent == 250
    # 3 batches, plus one retry holding the 3 throttled records.
    assert [len(b) for b in kinesis.batches] == [100, 3, 100, 50]
    assert kinesis.batches[0][0]["PartitionKey"] == "0"


def test_labels_go_to_s3_separately():
    window = make_raw(30).head(10)
    s3 = FakeS3()
    key = save_labels(
        s3,
        labels_table(window, "test", SETTINGS),
        SETTINGS,
        now=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
    )
    assert key == "monitoring/labels/replay-20260102T030405.csv"
    labels = pd.read_csv(io.BytesIO(s3.objects[key]))
    assert list(labels.columns) == ["TransactionID", "isFraud", "period", "replayed_at"]
    assert labels["isFraud"].tolist() == window["isFraud"].tolist()
