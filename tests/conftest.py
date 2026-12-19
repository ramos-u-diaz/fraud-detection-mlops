"""Shared test fixtures.

A fixture is a helper pytest runs before a test and hands to it by name. Here we
build a tiny fake copy of the IEEE-CIS files, so tests never need the real
600 MB dataset or AWS credentials, and they run in well under a second.
"""

import os

import pandas as pd
import pytest

# Keep MLflow from phoning home during tests.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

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


def make_raw(n_rows: int = 2_000, seed: int = 0) -> pd.DataFrame:
    """A larger fake raw table (already merged) with the columns the pipeline uses."""
    import numpy as np

    rng = np.random.default_rng(seed)
    has_identity = rng.random(n_rows) < 0.25
    return pd.DataFrame(
        {
            "TransactionID": np.arange(n_rows),
            "isFraud": (rng.random(n_rows) < 0.05).astype(int),
            "TransactionDT": np.sort(rng.integers(86_400, 86_400 * 180, n_rows)),
            "TransactionAmt": rng.lognormal(4, 1, n_rows).round(2),
            "ProductCD": rng.choice(
                ["W", "C", "H", "R", "S"], n_rows, p=[0.6, 0.15, 0.1, 0.1, 0.05]
            ),
            "card1": rng.integers(1_000, 1_200, n_rows),
            "card4": rng.choice(["visa", "mastercard", None], n_rows, p=[0.6, 0.35, 0.05]),
            "P_emaildomain": rng.choice(
                ["gmail.com", "yahoo.com", "rare.org", None], n_rows, p=[0.6, 0.3, 0.005, 0.095]
            ),
            "C1": rng.integers(0, 10, n_rows).astype(float),
            "D1": np.where(rng.random(n_rows) < 0.5, np.nan, rng.integers(0, 100, n_rows)),
            "M4": rng.choice(["M0", "M1", None], n_rows),
            "V1": np.where(rng.random(n_rows) < 0.4, np.nan, 1.0),
            "id_01": np.where(has_identity, rng.normal(-5, 2, n_rows), np.nan),
            "DeviceType": np.where(has_identity, rng.choice(["mobile", "desktop"], n_rows), None),
        }
    )


@pytest.fixture
def raw_frame():
    return make_raw()
