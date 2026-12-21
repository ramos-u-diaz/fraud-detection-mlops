"""One place for every setting the pipeline needs.

Before this file, the bucket name, AWS region and S3 prefixes were copied into
each script. Changing one meant editing five files and hoping you found them
all. Now every script asks `get_settings()` instead.

Each setting has a sensible default and can be overridden with an environment
variable, which is how the same code runs on your laptop, in CI and in Lambda
without edits. For example:

    FRAUD_DATA_SOURCE=s3 python -m fraud_detection.data
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# The repository root: three levels up from src/fraud_detection/config.py.
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """All pipeline settings. `frozen=True` means nothing can change them by accident."""

    # Where to read raw data from: "local" (data/raw on your machine) or "s3".
    data_source: str = "local"
    local_raw_dir: Path = REPO_ROOT / "data" / "raw"
    local_processed_dir: Path = REPO_ROOT / "data" / "processed"
    local_prepared_dir: Path = REPO_ROOT / "data" / "prepared"

    # AWS
    aws_region: str = "us-east-2"
    bucket_name: str = "fraud-detection-mlops-rd"
    raw_prefix: str = "data/raw"
    processed_prefix: str = "data/processed"
    # Second-pass outputs go to their own prefix, so the first-pass files that
    # the live Lambda still loads from data/processed are never overwritten.
    prepared_prefix: str = "data/prepared"
    # Live system (created by infra/terraform). The Lambda gets the same names
    # through its own environment variables, set by Terraform.
    stream_name: str = "fraud-transactions"
    predictions_table: str = "fraud-predictions"
    # Stage 8: what the live model saw, and the true labels that arrive later.
    monitoring_prefix: str = "monitoring"

    # Dataset
    transaction_file: str = "train_transaction.csv"
    identity_file: str = "train_identity.csv"
    id_column: str = "TransactionID"
    target_column: str = "isFraud"
    time_column: str = "TransactionDT"

    random_seed: int = 42


def get_settings() -> Settings:
    """Build Settings from defaults, overridden by FRAUD_* environment variables."""
    defaults = Settings()
    data_source = os.environ.get("FRAUD_DATA_SOURCE", defaults.data_source).lower()
    if data_source not in {"local", "s3"}:
        raise ValueError(f"FRAUD_DATA_SOURCE must be 'local' or 's3', got {data_source!r}")

    return Settings(
        data_source=data_source,
        local_raw_dir=Path(os.environ.get("FRAUD_LOCAL_RAW_DIR", defaults.local_raw_dir)),
        local_processed_dir=Path(
            os.environ.get("FRAUD_LOCAL_PROCESSED_DIR", defaults.local_processed_dir)
        ),
        local_prepared_dir=Path(
            os.environ.get("FRAUD_LOCAL_PREPARED_DIR", defaults.local_prepared_dir)
        ),
        aws_region=os.environ.get("FRAUD_AWS_REGION", defaults.aws_region),
        bucket_name=os.environ.get("FRAUD_BUCKET_NAME", defaults.bucket_name),
        raw_prefix=os.environ.get("FRAUD_RAW_PREFIX", defaults.raw_prefix),
        processed_prefix=os.environ.get("FRAUD_PROCESSED_PREFIX", defaults.processed_prefix),
        prepared_prefix=os.environ.get("FRAUD_PREPARED_PREFIX", defaults.prepared_prefix),
        stream_name=os.environ.get("FRAUD_STREAM_NAME", defaults.stream_name),
        predictions_table=os.environ.get("FRAUD_PREDICTIONS_TABLE", defaults.predictions_table),
        monitoring_prefix=os.environ.get("FRAUD_MONITORING_PREFIX", defaults.monitoring_prefix),
        random_seed=int(os.environ.get("FRAUD_RANDOM_SEED", defaults.random_seed)),
    )
