"""Shared test fixtures.

A fixture is a helper pytest runs before a test and hands to it by name. Here we
build a tiny fake copy of the IEEE-CIS files, so tests never need the real
600 MB dataset or AWS credentials, and they run in well under a second.
"""

import pandas as pd
import pytest

from fraud_detection.config import Settings


@pytest.fixture
def raw_dir(tmp_path):
    """Write small transaction and identity CSVs into a temporary folder."""
    transactions = pd.DataFrame(
        {
            "TransactionID": [1, 2, 3, 4, 5],
            "isFraud": [0, 0, 1, 0, 1],
            "TransactionDT": [86_400, 90_000, 172_800, 200_000, 259_200],
            "TransactionAmt": [10.0, 25.5, 999.99, 5.0, 120.0],
            "ProductCD": ["W", "W", "C", "H", "C"],
        }
    )
    # Only some transactions have identity rows, like the real data.
    identity = pd.DataFrame({"TransactionID": [3, 5], "DeviceType": ["mobile", "desktop"]})
    transactions.to_csv(tmp_path / "train_transaction.csv", index=False)
    identity.to_csv(tmp_path / "train_identity.csv", index=False)
    return tmp_path


@pytest.fixture
def local_settings(raw_dir):
    """Settings that read from the temporary folder instead of data/raw."""
    return Settings(data_source="local", local_raw_dir=raw_dir)
