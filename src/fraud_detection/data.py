"""Load the raw IEEE-CIS data, from your laptop or from S3.

The old preprocess.py could only read from S3, so every experiment needed AWS
credentials and a ~600 MB download. Here the same function reads either a local
copy (fast, free, works offline) or S3 (what the cloud pipeline uses), chosen by
the FRAUD_DATA_SOURCE setting.

`nrows` lets you work on a small slice while exploring, then drop it for the
full run.

Try it from the repo root:

    python -m fraud_detection.data              # local copy in data/raw/
    FRAUD_DATA_SOURCE=s3 python -m fraud_detection.data
"""

from __future__ import annotations

import io

import pandas as pd

from fraud_detection.config import Settings, get_settings


def _read_csv_local(settings: Settings, filename: str, nrows: int | None) -> pd.DataFrame:
    path = settings.local_raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put the IEEE-CIS CSVs in {settings.local_raw_dir}, "
            "or set FRAUD_DATA_SOURCE=s3 to read them from the bucket."
        )
    return pd.read_csv(path, nrows=nrows)


def _read_csv_s3(settings: Settings, filename: str, nrows: int | None) -> pd.DataFrame:
    import boto3  # imported here so local runs and tests don't need AWS set up

    s3 = boto3.client("s3", region_name=settings.aws_region)
    key = f"{settings.raw_prefix}/{filename}"
    obj = s3.get_object(Bucket=settings.bucket_name, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()), nrows=nrows)


def read_raw_csv(filename: str, settings: Settings, nrows: int | None = None) -> pd.DataFrame:
    """Read one raw CSV from wherever settings.data_source points."""
    if settings.data_source == "s3":
        return _read_csv_s3(settings, filename, nrows)
    return _read_csv_local(settings, filename, nrows)


def merge_transactions_identity(
    transactions: pd.DataFrame, identity: pd.DataFrame, id_column: str = "TransactionID"
) -> pd.DataFrame:
    """Left-join identity onto transactions.

    A left join keeps every transaction, including the ~76% that have no
    identity row. Those rows get NaN in the identity columns, and that
    missingness is itself a signal worth exploring in EDA.
    """
    if identity[id_column].duplicated().any():
        raise ValueError(f"identity has duplicate {id_column} values; the join would add rows")
    merged = transactions.merge(identity, on=id_column, how="left")
    # A left join on a unique key must never change the number of transactions.
    assert len(merged) == len(transactions)
    return merged


def downcast_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Store decimal columns as float32 instead of float64, halving their memory.

    The full merged table is ~430 columns by ~590k rows: about 2 GB as float64,
    1 GB as float32. float32 keeps ~7 significant digits, enough for every
    column here (the largest amount, ~32,000.00, needs 7).
    """
    float_cols = df.select_dtypes(include="float64").columns
    return df.astype(dict.fromkeys(float_cols, "float32"))


def load_raw(
    settings: Settings | None = None, nrows: int | None = None, downcast: bool = True
) -> pd.DataFrame:
    """Load and merge the raw transaction and identity tables.

    nrows limits how many transactions are read. The identity table is read in
    full so that every sampled transaction still finds its identity row.
    downcast stores decimals as float32 to save memory (see downcast_floats).
    """
    settings = settings or get_settings()
    transactions = read_raw_csv(settings.transaction_file, settings, nrows=nrows)
    identity = read_raw_csv(settings.identity_file, settings)
    merged = merge_transactions_identity(transactions, identity, settings.id_column)
    return downcast_floats(merged) if downcast else merged


def summarize(df: pd.DataFrame, settings: Settings | None = None) -> dict:
    """A few headline numbers to sanity-check a load."""
    settings = settings or get_settings()
    target = df[settings.target_column]
    span_seconds = df[settings.time_column].max() - df[settings.time_column].min()
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "fraud_rate": float(target.mean()),
        "fraud_count": int(target.sum()),
        "days_covered": float(span_seconds / 86_400),
        "pct_cells_missing": float(df.isna().mean().mean()),
    }


if __name__ == "__main__":
    s = get_settings()
    print(f"Loading raw data from: {s.data_source}")
    data = load_raw(s, nrows=50_000)
    for name, value in summarize(data, s).items():
        shown = f"{value:,.4f}" if isinstance(value, float) else f"{value:,}"
        print(f"  {name:>18}: {shown}")
