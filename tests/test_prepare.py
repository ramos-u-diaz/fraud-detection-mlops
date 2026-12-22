import json

import joblib
import pandas as pd

from fraud_detection.config import Settings
from fraud_detection.prepare import prepare


def test_prepare_writes_every_output(raw_frame, tmp_path):
    settings = Settings(local_prepared_dir=tmp_path)
    metadata = prepare(raw_frame, tmp_path, settings, min_category_count=20)

    names = {p.name for p in tmp_path.iterdir()}
    assert names == {
        "train.parquet",
        "validation.parquet",
        "test.parquet",
        "preprocessor.joblib",
        "metadata.json",
    }

    train = pd.read_parquet(tmp_path / "train.parquet")
    test = pd.read_parquet(tmp_path / "test.parquet")
    assert {"isFraud", "TransactionID"} <= set(train.columns)
    assert len(train.columns) == metadata["n_features"] + 2

    # Test rows are the newest transactions.
    raw_by_id = raw_frame.set_index("TransactionID")["TransactionDT"]
    assert raw_by_id[train["TransactionID"]].max() < raw_by_id[test["TransactionID"]].min()

    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["raw_rows"] == len(raw_frame)
    assert [s["set"] for s in saved["split"]] == ["train", "validation", "test"]

    preprocessor = joblib.load(tmp_path / "preprocessor.joblib")
    assert list(preprocessor.get_feature_names_out()) == saved["feature_names"]


def test_retraining_split_moves_more_recent_data_into_train(raw_frame, tmp_path):
    settings = Settings(local_prepared_dir=tmp_path)
    default = prepare(raw_frame, tmp_path / "a", settings, min_category_count=20)
    retrain = prepare(
        raw_frame, tmp_path / "b", settings, min_category_count=20, validation_fraction=0.05
    )
    rows = {m: {s["set"]: s for s in meta["split"]} for m, meta in (("a", default), ("b", retrain))}
    assert retrain["validation_fraction"] == 0.05
    # Same test month, untouched; more (and newer) rows for training.
    assert rows["b"]["test"] == rows["a"]["test"]
    assert rows["b"]["train"]["rows"] > rows["a"]["train"]["rows"]
