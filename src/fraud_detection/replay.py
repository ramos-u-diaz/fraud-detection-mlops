"""Stage 8: replay real held-out transactions through the live system.

The first-pass simulator invented random transactions. That proves the plumbing
works, but it is useless for monitoring: random values look nothing like real
traffic, so every feature "drifts" and the model's scores mean nothing.

This command sends real transactions the model has never trained on (the
validation or test period of the IEEE-CIS data) into Kinesis, in time order,
the way a payment system would. Their true labels are *not* sent: they go to
S3 separately, under monitoring/labels/. That mimics real life, where you only
learn a transaction was fraud weeks later, when the cardholder disputes it.

    python -m fraud_detection.replay                    # 500 test-period transactions
    python -m fraud_detection.replay --period validation --n 1000
    python -m fraud_detection.replay --offset 20000     # start further into the period

Replaying the validation period (right after training) and then the test period
(further away in time) is a simple way to see drift appear in stage 8b.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from datetime import datetime, timezone

import pandas as pd

from fraud_detection.config import Settings, get_settings
from fraud_detection.data import load_raw
from fraud_detection.split import time_split

PERIODS = ("validation", "test")


def select_window(raw: pd.DataFrame, period: str, n: int, offset: int = 0) -> pd.DataFrame:
    """n consecutive transactions from one period of the time split, oldest first."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {PERIODS}, got {period!r}")
    part = getattr(time_split(raw), period)
    if offset >= len(part):
        raise ValueError(f"offset {offset} is past the end of the {period} period ({len(part)})")
    return part.iloc[offset : offset + n]


def to_payloads(window: pd.DataFrame, settings: Settings) -> list[dict]:
    """Transactions as JSON objects, the way a client would send them.

    The label is removed and empty fields are left out, which is what a real
    payment message looks like (and keeps each Kinesis record small).
    """
    rows = json.loads(window.drop(columns=[settings.target_column]).to_json(orient="records"))
    return [{k: v for k, v in row.items() if v is not None} for row in rows]


def send(
    kinesis,
    stream_name: str,
    payloads: list[dict],
    id_column: str = "TransactionID",
    batch_size: int = 100,
    pause: float = 1.0,
) -> int:
    """Put the payloads on the stream in batches. Returns how many were sent."""
    sent = 0
    for start in range(0, len(payloads), batch_size):
        batch = payloads[start : start + batch_size]
        records = [
            {"Data": json.dumps(p).encode("utf-8"), "PartitionKey": str(p[id_column])}
            for p in batch
        ]
        response = kinesis.put_records(StreamName=stream_name, Records=records)
        if response.get("FailedRecordCount", 0):
            # Kinesis can reject some records when a shard is busy. Retry those once.
            retry = [
                r
                for r, result in zip(records, response["Records"], strict=True)
                if "ErrorCode" in result
            ]
            time.sleep(1)
            response = kinesis.put_records(StreamName=stream_name, Records=retry)
            if response.get("FailedRecordCount", 0):
                raise RuntimeError(f"{response['FailedRecordCount']} records failed twice")
        sent += len(batch)
        print(f"  sent {sent}/{len(payloads)}")
        if pause and sent < len(payloads):
            time.sleep(pause)
    return sent


def labels_table(window: pd.DataFrame, period: str, settings: Settings) -> pd.DataFrame:
    """The answers the model does not get to see: one row per replayed transaction."""
    labels = window[[settings.id_column, settings.target_column]].copy()
    labels["period"] = period
    labels["replayed_at"] = datetime.now(timezone.utc).isoformat()
    return labels


def save_labels(s3, labels: pd.DataFrame, settings: Settings, now: datetime | None = None) -> str:
    """Write the labels to s3://bucket/monitoring/labels/ and return the key."""
    now = now or datetime.now(timezone.utc)
    key = f"{settings.monitoring_prefix}/labels/replay-{now:%Y%m%dT%H%M%S}.csv"
    buffer = io.StringIO()
    labels.to_csv(buffer, index=False)
    s3.put_object(Bucket=settings.bucket_name, Key=key, Body=buffer.getvalue().encode())
    return key


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--period", choices=PERIODS, default="test")
    parser.add_argument("--n", type=int, default=500, help="how many transactions to send")
    parser.add_argument("--offset", type=int, default=0, help="skip this many from the start")
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--pause", type=float, default=1.0, help="seconds between batches")
    parser.add_argument(
        "--nrows", type=int, default=None, help="read only the first N raw rows (quick tries)"
    )
    parser.add_argument("--no-labels", action="store_true", help="don't upload the labels")
    args = parser.parse_args(argv)

    import boto3

    settings = get_settings()
    print("Loading raw data...")
    raw = load_raw(settings, nrows=args.nrows)
    window = select_window(raw, args.period, args.n, args.offset)
    fraud = int(window[settings.target_column].sum())
    print(
        f"Replaying {len(window)} {args.period} transactions "
        f"({fraud} fraud, {fraud / len(window):.1%}) to {settings.stream_name}"
    )

    kinesis = boto3.client("kinesis", region_name=settings.aws_region)
    send(
        kinesis,
        settings.stream_name,
        to_payloads(window, settings),
        id_column=settings.id_column,
        batch_size=args.batch_size,
        pause=args.pause,
    )

    if not args.no_labels:
        s3 = boto3.client("s3", region_name=settings.aws_region)
        key = save_labels(s3, labels_table(window, args.period, settings), settings)
        print(f"Labels (for stage 8c) saved to s3://{settings.bucket_name}/{key}")
    print("Done. Scores land in DynamoDB; inputs and scores in the inference log.")


if __name__ == "__main__":
    main()
