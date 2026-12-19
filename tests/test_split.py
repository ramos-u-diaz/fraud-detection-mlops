import pandas as pd
import pytest

from fraud_detection.split import describe_split, time_split


def test_sets_are_in_time_order(raw_frame):
    split = time_split(raw_frame)
    assert split.train["TransactionDT"].max() < split.validation["TransactionDT"].min()
    assert split.validation["TransactionDT"].max() < split.test["TransactionDT"].min()


def test_every_row_lands_in_exactly_one_set(raw_frame):
    split = time_split(raw_frame)
    ids = pd.concat([part["TransactionID"] for part in split])
    assert len(ids) == len(raw_frame)
    assert ids.is_unique


def test_fractions_are_roughly_respected(raw_frame):
    split = time_split(raw_frame, validation_fraction=0.2, test_fraction=0.1)
    n = len(raw_frame)
    assert len(split.validation) / n == pytest.approx(0.2, abs=0.02)
    assert len(split.test) / n == pytest.approx(0.1, abs=0.02)


def test_rows_sharing_a_timestamp_stay_together():
    df = pd.DataFrame({"TransactionDT": [1, 2, 2, 2, 2, 3, 4, 5, 6, 7], "isFraud": 0})
    split = time_split(df, validation_fraction=0.3, test_fraction=0.3)
    sets_with_time_2 = [
        name for name, part in split._asdict().items() if 2 in set(part["TransactionDT"])
    ]
    assert len(sets_with_time_2) == 1


def test_input_order_does_not_matter(raw_frame):
    shuffled = raw_frame.sample(frac=1, random_state=0)
    a, b = time_split(raw_frame), time_split(shuffled)
    for part_a, part_b in zip(a, b, strict=True):
        assert set(part_a["TransactionID"]) == set(part_b["TransactionID"])


@pytest.mark.parametrize("val, test", [(0, 0.2), (0.2, 1.0), (0.6, 0.5)])
def test_bad_fractions_are_rejected(raw_frame, val, test):
    with pytest.raises(ValueError):
        time_split(raw_frame, validation_fraction=val, test_fraction=test)


def test_describe_split(raw_frame):
    summary = describe_split(time_split(raw_frame))
    assert list(summary.index) == ["train", "validation", "test"]
    assert summary["rows"].sum() == len(raw_frame)
