import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.preprocessing import CardAmountStats, build_preprocessor
from fraud_detection.split import time_split


@pytest.fixture
def split(raw_frame):
    return time_split(raw_frame)


@pytest.fixture
def fitted(split):
    return build_preprocessor(min_category_count=20).fit(split.train)


# --- CardAmountStats --------------------------------------------------------


def test_card_stats_for_seen_and_unseen_cards():
    train = pd.DataFrame({"card1": [1, 1, 1, 1, 2], "TransactionAmt": [10.0, 10, 10, 10, 1000]})
    stats = CardAmountStats(smoothing=0).fit(train)
    out = stats.transform(pd.DataFrame({"card1": [1, 999], "TransactionAmt": [10.0, 10.0]}))
    assert out["card_txn_count"].tolist() == [4, 0]
    assert out["card_amt_mean"].iloc[0] == pytest.approx(10.0)
    assert out["card_amt_mean"].iloc[1] == pytest.approx(train["TransactionAmt"].mean())


def test_smoothing_pulls_rare_cards_toward_the_overall_mean():
    train = pd.DataFrame({"card1": [1] + [2] * 99, "TransactionAmt": [1000.0] + [10.0] * 99})
    out = CardAmountStats(smoothing=10).fit(train).transform(train.head(1))
    # Card 1 was seen once at $1000; its smoothed mean sits much closer to the overall mean.
    assert train["TransactionAmt"].mean() < out["card_amt_mean"].iloc[0] < 200


def test_card_stats_never_look_at_the_label(split):
    flipped = split.train.assign(isFraud=1 - split.train["isFraud"])
    a = CardAmountStats().fit(split.train).transform(split.validation)
    b = CardAmountStats().fit(flipped).transform(split.validation)
    pd.testing.assert_series_equal(a["card_amt_mean"], b["card_amt_mean"])


# --- leakage ----------------------------------------------------------------


def test_transforming_other_data_does_not_change_what_was_learned(fitted, split):
    card_means_before = fitted.named_steps["card_stats"].card_mean_.copy()
    medians_before = (
        fitted.named_steps["encode"].named_transformers_["numeric"]["impute"].statistics_.copy()
    )
    fitted.transform(split.validation)
    fitted.transform(split.test)
    pd.testing.assert_series_equal(fitted.named_steps["card_stats"].card_mean_, card_means_before)
    np.testing.assert_array_equal(
        fitted.named_steps["encode"].named_transformers_["numeric"]["impute"].statistics_,
        medians_before,
    )


def test_validation_rows_do_not_affect_validation_features(fitted, split):
    """Changing validation amounts must not move any learned card average."""
    doubled = split.validation.assign(TransactionAmt=split.validation["TransactionAmt"] * 100)
    a = fitted.transform(split.validation)["card_amt_mean"]
    b = fitted.transform(doubled)["card_amt_mean"]
    pd.testing.assert_series_equal(a, b)


# --- output shape and types -------------------------------------------------


def test_output_is_all_numeric_and_complete(fitted, split):
    for part in split:
        out = fitted.transform(part)
        assert out.shape[1] == len(fitted.get_feature_names_out())
        assert out.notna().all().all()
        assert all(pd.api.types.is_numeric_dtype(t) for t in out.dtypes)


def test_id_label_and_raw_time_are_not_features(fitted):
    names = set(fitted.get_feature_names_out())
    assert not names & {"TransactionID", "isFraud", "TransactionDT"}
    assert {"amt_log", "hour_sin", "has_identity", "card_amt_mean"} <= names


def test_rare_categories_share_one_code(fitted, split):
    encoder = fitted.named_steps["encode"].named_transformers_["categorical"]
    email_index = list(encoder.feature_names_in_).index("P_emaildomain")
    assert "rare.org" in encoder.infrequent_categories_[email_index]


def test_unseen_category_gets_its_own_code(fitted, split):
    row = split.test.head(1).assign(ProductCD="NEW")
    assert fitted.transform(row)["ProductCD"].item() == -1


# --- serving ----------------------------------------------------------------


def test_a_sparse_live_transaction_still_gets_every_feature(fitted):
    """The Lambda receives only a few fields; the model still needs all of them."""
    live = pd.DataFrame(
        [
            {
                "TransactionID": 1,
                "TransactionDT": 15_000_000,
                "TransactionAmt": 49.99,
                "card1": 1_050,
                "ProductCD": "W",
            }
        ]
    )
    out = fitted.transform(live)
    assert list(out.columns) == list(fitted.get_feature_names_out())
    assert out.notna().all().all()


def test_one_row_at_a_time_matches_the_batch(fitted, split):
    batch = fitted.transform(split.test)
    for i in range(5):
        single = fitted.transform(split.test.iloc[[i]])
        pd.testing.assert_frame_equal(single, batch.iloc[[i]])


def test_saved_pipeline_gives_identical_output(fitted, split, tmp_path):
    path = tmp_path / "preprocessor.joblib"
    joblib.dump(fitted, path)
    reloaded = joblib.load(path)
    pd.testing.assert_frame_equal(reloaded.transform(split.test), fitted.transform(split.test))


def test_none_and_nan_mean_the_same_missing_value(fitted, split):
    rows = split.test.head(20)
    with_none = rows.astype({"card4": object}).assign(card4=None)
    with_nan = rows.assign(card4=np.nan)
    pd.testing.assert_frame_equal(fitted.transform(with_none), fitted.transform(with_nan))
