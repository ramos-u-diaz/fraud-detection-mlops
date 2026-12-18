"""Feature engineering, stage 2: features that need only the transaction itself.

Every function here is *stateless*: it looks at one transaction's own columns
and nothing else. That matters in production. When the Lambda scores a
transaction, it has that one transaction and no access to the rest of the
dataset, so a stateless feature is computed exactly the same way in training
and in serving.

Features that need other rows, such as "how far is this amount from the card's
average", are *stateful*. They have to be learned from the training data only
(or they leak the future into training, as your EDA findings pointed out), so
they wait for stage 3 and its fitted pipeline.

Each feature traces back to something in notebooks/01_eda.ipynb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3_600
SECONDS_PER_DAY = 86_400

# Column families whose missingness we count. In the EDA, D, M and id columns
# were 65-75% missing on average, and missingness itself looked informative.
MISSING_COUNT_FAMILIES = ("D", "M", "V", "id_")


def amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Amount on a log scale, plus its cents.

    EDA (first 100k rows): amounts are heavily right-skewed, and whole-dollar
    amounts had a different fraud rate (2.2%) than amounts with cents (3.1%).
    """
    amount = df["TransactionAmt"]
    cents = (amount * 100).round().mod(100)
    return pd.DataFrame(
        {
            "amt_log": np.log1p(amount),
            "amt_cents": cents / 100,
            "amt_is_whole_dollars": (cents == 0).astype("int8"),
        },
        index=df.index,
    )


def time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour of day, as both a number and a point on a circle.

    TransactionDT is seconds from an unknown starting point, so "hour" is
    relative, not local clock time. The daily cycle is still real, which is
    what the hour-of-day chart in the EDA showed.

    The sin/cos pair tells a model that hour 23 and hour 0 are neighbours. A
    plain 0-23 number puts them as far apart as possible.

    The first pass also had day_of_week and is_weekend. They are dropped:
    with an unknown starting day, "day 5 and 6 are the weekend" is a guess
    that could be wrong, and a model would learn from the guess.
    """
    hour = (df["TransactionDT"] % SECONDS_PER_DAY) / SECONDS_PER_HOUR
    angle = 2 * np.pi * hour / 24
    return pd.DataFrame(
        {
            "hour": hour,
            "hour_sin": np.sin(angle),
            "hour_cos": np.cos(angle),
        },
        index=df.index,
    )


def identity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Flag whether the transaction has any device/identity information.

    EDA (first 100k rows): transactions with identity rows had a fraud rate
    of 3.5% against 1.9% for those without. Your findings suggested a flag instead of
    dropping or filling those rows.
    """
    identity_cols = [
        c for c in df.columns if c.startswith("id_") or c in ("DeviceType", "DeviceInfo")
    ]
    if not identity_cols:
        has_identity = pd.Series(0, index=df.index)
    else:
        has_identity = df[identity_cols].notna().any(axis=1)
    return pd.DataFrame({"has_identity": has_identity.astype("int8")}, index=df.index)


def _family_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    """Columns like D1..D15 or id_01..id_38: the prefix followed only by digits."""
    return [c for c in df.columns if c.startswith(prefix) and c[len(prefix) :].isdigit()]


def missing_count_features(df: pd.DataFrame) -> pd.DataFrame:
    """How many columns in each family are missing for this transaction.

    Keeps the "missing is informative" signal in a few compact numbers,
    whatever stage 3 later decides to fill the gaps with.
    """
    out = {}
    for prefix in MISSING_COUNT_FAMILIES:
        cols = _family_columns(df, prefix)
        name = f"n_missing_{prefix.rstrip('_')}"
        out[name] = df[cols].isna().sum(axis=1) if cols else 0
    return pd.DataFrame(out, index=df.index).astype("int16")


FEATURE_BUILDERS = (amount_features, time_features, identity_features, missing_count_features)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with every stage 2 feature added as new columns."""
    new = pd.concat([build(df) for build in FEATURE_BUILDERS], axis=1)
    overlap = new.columns.intersection(df.columns)
    if len(overlap):
        raise ValueError(f"feature names clash with existing columns: {list(overlap)}")
    return pd.concat([df, new], axis=1)
