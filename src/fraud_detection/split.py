"""Split the data by time: train on the past, validate and test on the future.

The first pass used a random 80/20 split. In production the model is trained on
transactions that already happened and then scores transactions that haven't
happened yet. A random split mixes the two, so the model gets to "see the
future" during training and the validation score comes out higher than what
production will deliver. Your EDA findings made this point; this module is the
fix.

Three sets instead of two:

- train:      fit the model and every preprocessing step
- validation: compare models, tune settings, pick the alert threshold
- test:       touched once at the very end, to report an honest final score

The test set exists because every choice made by looking at the validation
score slowly fits the model to the validation set too.
"""

from __future__ import annotations

from typing import NamedTuple

import pandas as pd


class TimeSplit(NamedTuple):
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def time_split(
    df: pd.DataFrame,
    time_column: str = "TransactionDT",
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> TimeSplit:
    """Sort by time and cut into train, validation and test, oldest to newest.

    The fractions are shares of rows. Rows with the same timestamp always land
    in the same set, so no set ever contains a moment that also appears in an
    earlier set.
    """
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("fractions must be between 0 and 1")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must leave rows for training")

    times = df[time_column]
    # The timestamps where validation and test start.
    val_start = times.quantile(1 - validation_fraction - test_fraction, interpolation="higher")
    test_start = times.quantile(1 - test_fraction, interpolation="higher")

    def oldest_first(part: pd.DataFrame) -> pd.DataFrame:
        return part.sort_values(time_column, kind="stable")

    train = oldest_first(df[times < val_start])
    validation = oldest_first(df[(times >= val_start) & (times < test_start)])
    test = oldest_first(df[times >= test_start])
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("a split came out empty; use more rows or different fractions")
    return TimeSplit(train, validation, test)


def describe_split(split: TimeSplit, target_column: str = "isFraud") -> pd.DataFrame:
    """Rows, fraud rate and day range of each set, for a quick sanity check."""
    rows = {}
    for name, part in split._asdict().items():
        days = part["TransactionDT"] // 86_400
        rows[name] = {
            "rows": len(part),
            "fraud_rate": part[target_column].mean(),
            "first_day": int(days.min()),
            "last_day": int(days.max()),
        }
    return pd.DataFrame(rows).T.astype(
        {"rows": int, "fraud_rate": float, "first_day": int, "last_day": int}
    )
