import pandas as pd
import pytest

from fraud_detection.config import Settings
from fraud_detection.data import load_raw, merge_transactions_identity, summarize


def test_left_join_keeps_every_transaction(local_settings):
    df = load_raw(local_settings)
    assert len(df) == 5
    # Transactions without an identity row are kept, with missing identity columns.
    assert df["DeviceType"].isna().sum() == 3
    assert df.loc[df["TransactionID"] == 3, "DeviceType"].item() == "mobile"


def test_nrows_limits_transactions(local_settings):
    assert len(load_raw(local_settings, nrows=2)) == 2


def test_duplicate_identity_rows_are_rejected():
    transactions = pd.DataFrame({"TransactionID": [1, 2]})
    identity = pd.DataFrame({"TransactionID": [1, 1], "DeviceType": ["a", "b"]})
    with pytest.raises(ValueError, match="duplicate"):
        merge_transactions_identity(transactions, identity)


def test_missing_local_file_gives_a_helpful_error(tmp_path):
    settings = Settings(data_source="local", local_raw_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="FRAUD_DATA_SOURCE=s3"):
        load_raw(settings)


def test_summarize(local_settings):
    summary = summarize(load_raw(local_settings), local_settings)
    assert summary["rows"] == 5
    assert summary["fraud_count"] == 2
    assert summary["fraud_rate"] == pytest.approx(0.4)
    assert summary["days_covered"] == pytest.approx(2.0)


def test_floats_are_downcast_to_float32(local_settings):
    df = load_raw(local_settings)
    assert df["TransactionAmt"].dtype == "float32"
    assert df["TransactionDT"].dtype == "int64"  # whole numbers are left alone
    assert load_raw(local_settings, downcast=False)["TransactionAmt"].dtype == "float64"
