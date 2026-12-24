"""Tests for the Lambda handler, with fake AWS services instead of real ones."""

import base64
import gzip
import io
import json
import math

import joblib
import pandas as pd
import pytest
from conftest import make_raw
from sklearn.linear_model import LogisticRegression

from fraud_detection.preprocessing import build_preprocessor
from fraud_detection.scorer import FraudScorer
from fraud_detection.serving import Config, ModelCache, decode_records, handle, load_champion
from fraud_detection.split import time_split

BUCKET = "test-bucket"
POINTER = "models/fraud-detector/champion.json"


# --- fake AWS -----------------------------------------------------------------


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.reads: list[str] = []

    def put(self, key, body: bytes):
        self.objects[key] = body

    def get_object(self, Bucket, Key):
        assert Bucket == BUCKET
        self.reads.append(Key)
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket, Key, Body):
        assert Bucket == BUCKET
        self.objects[Key] = Body


class FakeTable:
    def __init__(self):
        self.items: list[dict] = []

    def batch_writer(self, overwrite_by_pkeys=None):
        table = self

        class Writer:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def put_item(self, Item):
                table.items.append(Item)

        return Writer()


class FakeSNS:
    def __init__(self):
        self.messages: list[dict] = []

    def publish(self, **kwargs):
        self.messages.append(kwargs)


# --- fixtures -----------------------------------------------------------------


@pytest.fixture(scope="module")
def scorer():
    raw = make_raw(3_000)
    raw.loc[raw["isFraud"] == 1, "TransactionAmt"] *= 8
    split = time_split(raw)
    preprocessor = build_preprocessor(min_category_count=20).fit(split.train)
    model = LogisticRegression(max_iter=1_000).fit(
        preprocessor.transform(split.train), split.train["isFraud"]
    )
    return FraudScorer(preprocessor, model, threshold=0.2, info={"run_id": "test"})


def publish(s3: FakeS3, scorer, version: str):
    buffer = io.BytesIO()
    joblib.dump(scorer, buffer)
    key = f"models/fraud-detector/v{version}/artifacts/scorer.joblib"
    s3.put(key, buffer.getvalue())
    s3.put(POINTER, json.dumps({"version": version, "scorer_key": key}).encode())


@pytest.fixture
def aws(scorer):
    s3 = FakeS3()
    publish(s3, scorer, "1")
    return s3, FakeTable(), FakeSNS()


@pytest.fixture
def config():
    return Config(bucket=BUCKET, pointer_key=POINTER, sns_topic_arn="arn:aws:sns:test")


def kinesis_event(transactions: list[dict]) -> dict:
    return {
        "Records": [
            {
                "kinesis": {
                    "data": base64.b64encode(json.dumps(t).encode()).decode(),
                    "sequenceNumber": str(i),
                    "approximateArrivalTimestamp": 1_700_000_000.0 + i,
                }
            }
            for i, t in enumerate(transactions)
        ]
    }


def as_live_payloads(raw: pd.DataFrame) -> list[dict]:
    """Rows as a client would send them: JSON objects with empty fields left out."""
    payloads = []
    for row in raw.drop(columns=["isFraud"]).to_dict(orient="records"):
        payloads.append(
            {
                k: v
                for k, v in row.items()
                if not (isinstance(v, float) and math.isnan(v)) and v is not None
            }
        )
    return json.loads(json.dumps(payloads, default=float))


# --- tests --------------------------------------------------------------------


def test_scores_store_and_alert(aws, config, scorer):
    s3, table, sns = aws
    raw = make_raw(40, seed=5)
    result = handle(kinesis_event(as_live_payloads(raw)), s3, table, sns, config, ModelCache())

    assert result["processed"] == 40
    assert result["model_version"] == "1"
    assert len(table.items) == 40
    item = table.items[0]
    assert set(item) == {
        "TransactionID",
        "fraud_probability",
        "is_fraud",
        "threshold_used",
        "timestamp",
        "model_version",
    }
    assert float(item["threshold_used"]) == pytest.approx(0.2)
    n_alerts = sum(i["is_fraud"] for i in table.items)
    assert result["alerts"] == n_alerts == len(sns.messages)


def test_online_scores_match_offline_scores(aws, config, scorer):
    """The core promise of this stage: serving computes what training evaluated.

    Offline: score the raw rows as a DataFrame, like the validation run does.
    Online: send the same rows through Kinesis as sparse JSON and the handler.
    """
    s3, table, sns = aws
    raw = make_raw(60, seed=9)
    offline = scorer.score(raw.drop(columns=["isFraud"]))["fraud_probability"].to_numpy()

    handle(kinesis_event(as_live_payloads(raw)), s3, table, sns, config, ModelCache())
    online = [float(i["fraud_probability"]) for i in table.items]
    assert online == pytest.approx(list(offline), abs=1e-6)


def test_labels_in_the_payload_are_ignored(aws, config):
    s3, table, sns = aws
    payloads = as_live_payloads(make_raw(10, seed=2))
    with_label = [p | {"isFraud": 1} for p in payloads]
    handle(kinesis_event(payloads), s3, table, sns, config, ModelCache())
    first = [i["fraud_probability"] for i in table.items]
    table.items.clear()
    handle(kinesis_event(with_label), s3, table, sns, config, ModelCache())
    assert [i["fraud_probability"] for i in table.items] == first


def test_bad_records_are_skipped_not_fatal(aws, config):
    s3, table, sns = aws
    event = kinesis_event(as_live_payloads(make_raw(3, seed=1)))
    event["Records"].append(
        {"kinesis": {"data": base64.b64encode(b"not json").decode(), "sequenceNumber": "bad"}}
    )
    result = handle(event, s3, table, sns, config, ModelCache())
    assert result["processed"] == 3
    assert result["failed"] == ["bad"]


def test_no_alerts_sent_without_a_topic(aws, scorer):
    s3, table, sns = aws
    config = Config(bucket=BUCKET, pointer_key=POINTER, sns_topic_arn="")
    always_alert = FraudScorer(scorer.preprocessor, scorer.model, threshold=0.0)
    publish(s3, always_alert, "2")
    result = handle(
        kinesis_event(as_live_payloads(make_raw(5))), s3, table, sns, config, ModelCache()
    )
    assert result["alerts"] == 5
    assert sns.messages == []


def test_empty_batch(aws, config):
    s3, table, sns = aws
    result = handle({"Records": []}, s3, table, sns, config, ModelCache())
    assert result["processed"] == 0
    assert table.items == []


def test_model_is_cached_and_new_champion_is_picked_up(aws, config, scorer):
    s3, _, _ = aws
    cache = ModelCache()
    config.pointer_ttl_seconds = "300"

    _, v = load_champion(s3, config, cache, now=0)
    assert v == "1"
    reads_after_first_load = len(s3.reads)

    load_champion(s3, config, cache, now=100)  # warm, pointer still fresh: no S3 calls
    assert len(s3.reads) == reads_after_first_load

    publish(s3, scorer, "2")  # someone promotes v2
    _, v = load_champion(s3, config, cache, now=200)
    assert v == "1"  # not noticed yet: the pointer is re-read every 300 s
    _, v = load_champion(s3, config, cache, now=400)
    assert v == "2"  # picked up without a redeploy


def test_unchanged_pointer_does_not_redownload_the_model(aws, config):
    s3, _, _ = aws
    cache = ModelCache()
    load_champion(s3, config, cache, now=0)
    load_champion(s3, config, cache, now=1_000)
    model_downloads = [k for k in s3.reads if k.endswith("scorer.joblib")]
    assert len(model_downloads) == 1


def test_decode_records_keeps_ids_and_arrival_time():
    df, meta, failed = decode_records(
        kinesis_event([{"TransactionID": 7, "TransactionAmt": 1.5}])["Records"]
    )
    assert df.loc[0, "TransactionAmt"] == 1.5
    assert meta == [{"transaction_id": "7", "arrival": "1700000000.0"}]
    assert failed == []


# --- inference log (stage 8) --------------------------------------------------


def read_log(s3: FakeS3, key: str) -> list[dict]:
    return [json.loads(line) for line in gzip.decompress(s3.objects[key]).splitlines()]


def test_every_scored_batch_is_logged_with_inputs(aws, config):
    s3, table, sns = aws
    raw = make_raw(25, seed=7)
    result = handle(kinesis_event(as_live_payloads(raw)), s3, table, sns, config, ModelCache())

    key = result["inference_log"]
    assert key.startswith("monitoring/inference/date=") and key.endswith(".jsonl.gz")
    lines = read_log(s3, key)
    assert len(lines) == 25
    first = lines[0]
    assert first["model_version"] == "1"
    assert first["inputs"]["TransactionAmt"] == pytest.approx(raw["TransactionAmt"].iloc[0])
    assert "isFraud" not in first["inputs"]  # the label never reaches the model or the log
    # The logged scores are the same ones written to DynamoDB.
    assert [line["fraud_probability"] for line in lines] == [
        float(item["fraud_probability"]) for item in table.items
    ]


def test_logging_failure_never_blocks_scoring(aws, config):
    s3, table, sns = aws

    def broken_put(**kwargs):
        raise PermissionError("AccessDenied")

    s3.put_object = broken_put
    result = handle(
        kinesis_event(as_live_payloads(make_raw(10))), s3, table, sns, config, ModelCache()
    )
    assert result["processed"] == 10
    assert result["inference_log"] is None
    assert len(table.items) == 10


def test_inference_log_can_be_switched_off(aws, scorer):
    s3, table, sns = aws
    config = Config(bucket=BUCKET, pointer_key=POINTER, inference_log_prefix="")
    result = handle(
        kinesis_event(as_live_payloads(make_raw(5))), s3, table, sns, config, ModelCache()
    )
    assert result["inference_log"] is None
    assert not any(k.startswith("monitoring/") for k in s3.objects)


def test_version_mismatch_is_logged_but_does_not_block(caplog):
    from types import SimpleNamespace

    from fraud_detection.scorer import library_versions
    from fraud_detection.serving import warn_on_version_mismatch

    same = SimpleNamespace(info={"library_versions": library_versions()})
    assert warn_on_version_mismatch(same, "1") == []

    older = SimpleNamespace(info={"library_versions": {"xgboost": "0.0.1"}})
    with caplog.at_level("WARNING"):
        mismatches = warn_on_version_mismatch(older, "1")
    assert mismatches and mismatches[0].startswith("xgboost 0.0.1 -> ")
    assert "different library versions" in caplog.text

    # Models saved before versions were recorded are not checked.
    assert warn_on_version_mismatch(SimpleNamespace(info={}), "1") == []
