import numpy as np
import pandas as pd
import pytest

from fraud_detection.features import (
    add_features,
    amount_features,
    identity_features,
    missing_count_features,
    time_features,
)


def test_amount_features():
    df = pd.DataFrame({"TransactionAmt": [10.0, 25.50, 0.99]})
    out = amount_features(df)
    assert out["amt_is_whole_dollars"].tolist() == [1, 0, 0]
    assert out["amt_cents"].tolist() == pytest.approx([0.0, 0.5, 0.99])
    assert out["amt_log"].iloc[0] == pytest.approx(np.log(11))


def test_cents_survive_floating_point_noise():
    # 0.1 + 0.2 is 0.30000000000000004 in floating point; it still has 30 cents.
    out = amount_features(pd.DataFrame({"TransactionAmt": [0.1 + 0.2, 117.0000001]}))
    assert out["amt_cents"].tolist() == pytest.approx([0.30, 0.0])
    assert out["amt_is_whole_dollars"].tolist() == [0, 1]


def test_hour_wraps_every_day():
    seconds = [0, 3_600 * 6, 3_600 * 23, 86_400 + 3_600 * 6]
    out = time_features(pd.DataFrame({"TransactionDT": seconds}))
    assert out["hour"].tolist() == pytest.approx([0, 6, 23, 6])


def test_hour_23_and_0_are_neighbours_on_the_circle():
    out = time_features(pd.DataFrame({"TransactionDT": [0, 3_600 * 23, 3_600 * 12]}))
    point = out[["hour_sin", "hour_cos"]].to_numpy()
    near = np.linalg.norm(point[0] - point[1])  # midnight vs 11pm
    far = np.linalg.norm(point[0] - point[2])  # midnight vs noon
    assert near < far


def test_has_identity_flag():
    df = pd.DataFrame(
        {
            "id_01": [np.nan, -5.0, np.nan],
            "DeviceType": [np.nan, "mobile", "desktop"],
        }
    )
    assert identity_features(df)["has_identity"].tolist() == [0, 1, 1]


def test_has_identity_is_zero_when_no_identity_columns_exist():
    # A scoring request may arrive with no identity fields at all.
    df = pd.DataFrame({"TransactionAmt": [1.0, 2.0]})
    assert identity_features(df)["has_identity"].tolist() == [0, 0]


def test_missing_counts_only_count_their_own_family():
    df = pd.DataFrame(
        {
            "D1": [np.nan, 1.0],
            "D15": [np.nan, np.nan],
            "DeviceType": [np.nan, np.nan],  # starts with D but is not a D column
            "M4": ["M0", np.nan],
        }
    )
    out = missing_count_features(df)
    assert out["n_missing_D"].tolist() == [2, 1]
    assert out["n_missing_M"].tolist() == [0, 1]
    assert out["n_missing_V"].tolist() == [0, 0]


def test_add_features_keeps_rows_and_original_columns(local_settings):
    from fraud_detection.data import load_raw

    raw = load_raw(local_settings)
    out = add_features(raw)
    assert len(out) == len(raw)
    assert list(out.columns[: raw.shape[1]]) == list(raw.columns)
    assert {"amt_log", "hour_sin", "has_identity", "n_missing_id"} <= set(out.columns)
    assert out["has_identity"].tolist() == [0, 0, 1, 0, 1]


def test_add_features_does_not_change_its_input(local_settings):
    from fraud_detection.data import load_raw

    raw = load_raw(local_settings)
    before = raw.copy()
    add_features(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_features_for_one_row_match_features_for_the_batch(local_settings):
    """Stateless features must not depend on which other rows are present.

    This is the property that lets the Lambda, which sees one transaction at a
    time, compute the same values the model saw in training.
    """
    from fraud_detection.data import load_raw

    raw = load_raw(local_settings)
    batch = add_features(raw)
    for i in range(len(raw)):
        single = add_features(raw.iloc[[i]])
        pd.testing.assert_frame_equal(single, batch.iloc[[i]], check_dtype=False)
