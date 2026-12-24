"""Stage 6: the Lambda handler, rebuilt on the champion scorer.

What changed from src/serving/lambda_function.py (first pass):

- No copied feature code. The handler loads one FraudScorer (stage 5) and calls
  `scorer.score(...)`, the exact same pipeline that produced the offline
  validation scores. Training/serving skew is gone by construction.
- The model version comes from s3://<bucket>/models/fraud-detector/champion.json.
  The handler re-reads that pointer every few minutes, so promoting or rolling
  back a model needs no redeploy: export a different version as champion and
  running Lambdas pick it up.
- The whole Kinesis batch is scored in one call instead of one row at a time.
- Every prediction records the model version that made it, which monitoring
  (stage 8) needs to tell model problems from data problems.
- AWS clients are passed in, so tests can use fakes instead of real AWS.
- Stage 8: every scored batch (inputs and scores) is also saved to S3, so
  monitoring can compare what the model sees live with what it was trained on.

Configuration (Lambda environment variables):

    BUCKET_NAME          default fraud-detection-mlops-rd
    MODEL_POINTER_KEY    default models/fraud-detector/champion.json
    POINTER_TTL_SECONDS  default 300; how often to check for a new champion
    DYNAMODB_TABLE       default fraud-predictions
    SNS_TOPIC_ARN        optional; alerts are skipped when empty
    INFERENCE_LOG_PREFIX default monitoring/inference; empty turns the log off
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal

import joblib
import pandas as pd

from fraud_detection.scorer import library_versions, version_mismatches

logger = logging.getLogger()
logger.setLevel(logging.INFO)

REGION = os.environ.get("AWS_REGION", "us-east-2")


def _env(name: str, default: str):
    # Read when a Config is created, not when the module is imported.
    return field(default_factory=lambda: os.environ.get(name, default))


@dataclass
class Config:
    bucket: str = _env("BUCKET_NAME", "fraud-detection-mlops-rd")
    pointer_key: str = _env("MODEL_POINTER_KEY", "models/fraud-detector/champion.json")
    pointer_ttl_seconds: str = _env("POINTER_TTL_SECONDS", "300")
    table_name: str = _env("DYNAMODB_TABLE", "fraud-predictions")
    sns_topic_arn: str = _env("SNS_TOPIC_ARN", "")
    inference_log_prefix: str = _env("INFERENCE_LOG_PREFIX", "monitoring/inference")


@dataclass
class ModelCache:
    """Keeps the scorer in memory between invocations of a warm Lambda."""

    scorer: object = None
    version: str | None = None
    checked_at: float = field(default=-float("inf"))


_cache = ModelCache()


def load_champion(s3, config: Config, cache: ModelCache = _cache, now: float | None = None):
    """Return (scorer, version), downloading only when the champion version changes."""
    now = time.monotonic() if now is None else now
    if cache.scorer is not None and now - cache.checked_at < float(config.pointer_ttl_seconds):
        return cache.scorer, cache.version

    pointer = json.loads(s3.get_object(Bucket=config.bucket, Key=config.pointer_key)["Body"].read())
    cache.checked_at = now
    if pointer["version"] != cache.version:
        logger.info("Loading fraud-detector v%s from %s", pointer["version"], pointer["scorer_key"])
        body = s3.get_object(Bucket=config.bucket, Key=pointer["scorer_key"])["Body"].read()
        cache.scorer = joblib.load(io.BytesIO(body))
        cache.version = str(pointer["version"])
        warn_on_version_mismatch(cache.scorer, cache.version)
    return cache.scorer, cache.version


def warn_on_version_mismatch(scorer, version: str) -> list[str]:
    """Log a warning if the model was saved with other library versions than these.

    Scoring carries on: a mismatch usually still works, but it is no longer
    the exact model that was tested. The fix is to pin constraints.txt to the
    training versions (or retrain with the pinned ones) and redeploy.
    """
    saved = getattr(scorer, "info", {}).get("library_versions")
    if not saved:
        return []
    mismatches = version_mismatches(saved, library_versions())
    if mismatches:
        logger.warning(
            "fraud-detector v%s was saved with different library versions: %s. "
            "Pin constraints.txt to the training versions and redeploy.",
            version,
            ", ".join(mismatches),
        )
    return mismatches


def decode_records(records: list[dict]) -> tuple[pd.DataFrame, list[dict], list[str]]:
    """Turn Kinesis records into one DataFrame. Bad records are skipped and reported."""
    rows, meta, failed = [], [], []
    for record in records:
        try:
            payload = json.loads(base64.b64decode(record["kinesis"]["data"]).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload is not a JSON object")
            payload.pop("isFraud", None)  # never let a label reach the model
            rows.append(payload)
            meta.append(
                {
                    "transaction_id": str(payload.get("TransactionID", "unknown")),
                    "arrival": str(record["kinesis"].get("approximateArrivalTimestamp", "")),
                }
            )
        except (KeyError, ValueError, TypeError) as error:
            sequence = record.get("kinesis", {}).get("sequenceNumber", "?")
            logger.error("Skipping unreadable record %s: %s", sequence, error)
            failed.append(sequence)
    return pd.DataFrame(rows), meta, failed


def log_inference(
    s3,
    config: Config,
    transactions: pd.DataFrame,
    scores: pd.DataFrame,
    meta: list[dict],
    version: str,
    now: datetime | None = None,
) -> str | None:
    """Save one scored batch (inputs + scores) to S3 as gzipped JSON lines.

    One line per transaction: every input field exactly as the model received
    it, plus the score, the decision and the model version. Drift monitoring
    (stage 8b) compares these inputs with the training data, and performance
    monitoring (8c) joins them with fraud labels that arrive weeks later.

    Files are grouped by day (date=YYYY-MM-DD/) so a job can read just the days
    it needs. Logging must never cost a prediction: any error here is logged
    and scoring carries on.
    """
    if not config.inference_log_prefix:
        return None
    now = now or datetime.now(timezone.utc)
    try:
        inputs = json.loads(transactions.to_json(orient="records"))
        lines = []
        for row, info, (_, score) in zip(inputs, meta, scores.iterrows(), strict=True):
            lines.append(
                json.dumps(
                    {
                        "inputs": row,
                        "fraud_probability": round(float(score["fraud_probability"]), 6),
                        "is_alert": bool(score["is_alert"]),
                        "model_version": version,
                        "arrival": info["arrival"],
                        "scored_at": now.isoformat(),
                    }
                )
            )
        key = (
            f"{config.inference_log_prefix}/date={now:%Y-%m-%d}/"
            f"{now:%H%M%S}-{uuid.uuid4().hex[:8]}.jsonl.gz"
        )
        body = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
        s3.put_object(Bucket=config.bucket, Key=key, Body=body)
        return key
    except Exception:
        logger.exception("Could not write the inference log; predictions are unaffected")
        return None


def handle(event: dict, s3, table, sns, config: Config, cache: ModelCache = _cache) -> dict:
    """Score a Kinesis batch, store every prediction, alert on the risky ones."""
    scorer, version = load_champion(s3, config, cache)
    transactions, meta, failed = decode_records(event.get("Records", []))
    if transactions.empty:
        return {"processed": 0, "alerts": 0, "failed": failed, "model_version": version}

    scores = scorer.score(transactions)
    threshold = Decimal(str(round(scorer.threshold, 6)))
    alerts = 0
    with table.batch_writer(overwrite_by_pkeys=["TransactionID"]) as batch:
        for info, (_, row) in zip(meta, scores.iterrows(), strict=True):
            probability = float(row["fraud_probability"])
            is_alert = bool(row["is_alert"])
            batch.put_item(
                Item={
                    # Same fields the dashboard and drift detector already read...
                    "TransactionID": info["transaction_id"],
                    "fraud_probability": Decimal(str(round(probability, 6))),
                    "is_fraud": is_alert,
                    "threshold_used": threshold,
                    "timestamp": info["arrival"],
                    # ...plus which model made the call.
                    "model_version": version,
                }
            )
            if is_alert:
                alerts += 1
                if config.sns_topic_arn:
                    sns.publish(
                        TopicArn=config.sns_topic_arn,
                        Subject=f"FRAUD ALERT - Transaction {info['transaction_id']}",
                        Message=json.dumps(
                            {
                                "TransactionID": info["transaction_id"],
                                "fraud_probability": round(probability, 4),
                                "threshold": float(threshold),
                                "model_version": version,
                            },
                            indent=2,
                        ),
                    )
    log_key = log_inference(s3, config, transactions, scores, meta, version)
    logger.info("Scored %d transactions with v%s, %d alerts", len(scores), version, alerts)
    return {
        "processed": len(scores),
        "alerts": alerts,
        "failed": failed,
        "model_version": version,
        "inference_log": log_key,
    }


def lambda_handler(event, context):
    """Entry point AWS Lambda calls. Builds real AWS clients and delegates to handle()."""
    import boto3

    config = Config()
    return handle(
        event,
        s3=boto3.client("s3", region_name=REGION),
        table=boto3.resource("dynamodb", region_name=REGION).Table(config.table_name),
        sns=boto3.client("sns", region_name=REGION),
        config=config,
    )
