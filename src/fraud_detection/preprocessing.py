"""The fitted preprocessing pipeline: one object for training *and* serving.

In the first pass, preprocessing was spread across preprocess.py (training) and
a hand-copied version inside lambda_function.py (serving), plus separately
pickled scaler and encoders. Any difference between the two copies silently
changes what the model sees in production ("training/serving skew"), and
`amt_diff_from_card_avg` was already being set to 0 at serving time.

Here every step lives in one scikit-learn Pipeline:

    raw transaction(s)
      -> ColumnTyper         fixes the input columns and types, fills absent columns
      -> StatelessFeatures   stage 2 features (amount, hour, identity, missing counts)
      -> CardAmountStats     per-card amount stats, LEARNED from training rows only
      -> DropColumns         removes raw time, which is not a model input
      -> encode              rare categories grouped, categories to numbers,
                             missing numbers filled with the training median, scaled

`fit` is called once, on the training set. `transform` is then applied to
validation, test, and later each live transaction in the Lambda. Because
everything the pipeline learns comes from `fit`, nothing from validation or
test can leak into training. The whole pipeline is saved as one file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from fraud_detection.features import add_features

# Columns that are never model inputs.
ID_COLUMN = "TransactionID"
TARGET_COLUMN = "isFraud"
# Raw TransactionDT only grows over time. A model could learn "late timestamps
# mean less fraud", which tells it nothing about the next transaction. The hour
# features already carry the useful part of time, so it is dropped after them.
TIME_COLUMN = "TransactionDT"


class _DataFrameTransformer(TransformerMixin, BaseEstimator):
    """Base for our own steps: they take and return pandas DataFrames."""

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


class StatelessFeatures(_DataFrameTransformer):
    """Adds the stage 2 features. Learns nothing, so `fit` only records column names."""

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_out_ = list(add_features(X.head(1)).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_features(X)


class CardAmountStats(_DataFrameTransformer):
    """How unusual is this amount for this card? Learned from training rows only.

    For each card seen in training it stores the number of transactions and the
    average amount. The average is shrunk toward the overall average for cards
    with few transactions: a card seen twice says little about its "usual"
    amount, the point your EDA findings made about small groups. `smoothing` is
    how many transactions a card needs before its own average counts as much as
    the overall one.

    Cards never seen in training get a count of 0 and the overall average.

    Note this uses amounts, never the fraud label, so it is not target leakage.
    What made the first-pass version leak was computing it over all rows,
    including the validation rows it was then scored on.
    """

    def __init__(
        self,
        card_column: str = "card1",
        amount_column: str = "TransactionAmt",
        smoothing: float = 10.0,
    ):
        self.card_column = card_column
        self.amount_column = amount_column
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y=None):
        amounts = X[self.amount_column]
        self.global_mean_ = float(amounts.mean())
        stats = amounts.groupby(X[self.card_column]).agg(["count", "mean"])
        weight = stats["count"] / (stats["count"] + self.smoothing)
        self.card_count_ = stats["count"]
        self.card_mean_ = weight * stats["mean"] + (1 - weight) * self.global_mean_
        self.feature_names_out_ = [
            *X.columns,
            "card_txn_count",
            "card_amt_mean",
            "amt_vs_card_mean",
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # A request without a card number is treated like an unseen card.
        cards = X[self.card_column] if self.card_column in X else pd.Series(np.nan, index=X.index)
        count = cards.map(self.card_count_).fillna(0)
        mean = cards.map(self.card_mean_).fillna(self.global_mean_)
        out = X.copy()
        out["card_txn_count"] = count.astype("float32")
        out["card_amt_mean"] = mean.astype("float32")
        out["amt_vs_card_mean"] = np.log1p(X[self.amount_column]) - np.log1p(out["card_amt_mean"])
        return out


class ColumnTyper(_DataFrameTransformer):
    """Fix the raw input columns at fit time and enforce them afterwards.

    - Drops the ID and the label, which are never inputs.
    - Remembers which columns are categorical (text) and which are numeric.
    - On transform, adds any column that is absent as all-missing. A live
      transaction from the Lambda carries only a handful of the ~430 columns,
      and the model must still get the same inputs, in the same order.
    - Treats None and NaN the same way in text columns.
    - Casts types: numbers to float32, and a text column that happens to be empty in one request
      (and so loads as a float) is still treated as text.
    """

    def __init__(self, drop: tuple[str, ...] = (ID_COLUMN, TARGET_COLUMN)):
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        kept = X.drop(columns=[c for c in self.drop if c in X.columns])
        self.categorical_columns_ = [
            c for c in kept.columns if not pd.api.types.is_numeric_dtype(kept[c])
        ]
        self.numeric_columns_ = [c for c in kept.columns if c not in self.categorical_columns_]
        self.feature_names_out_ = self.categorical_columns_ + self.numeric_columns_
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.reindex(columns=self.feature_names_out_)
        categorical = out[self.categorical_columns_].astype(object)
        # One spelling of "missing". Python's None and pandas' NaN both mean
        # "no value", but the encoder treats them as different categories. A
        # CSV gives NaN, a JSON request with a null gives None: without this,
        # the same transaction would score differently online and offline.
        out[self.categorical_columns_] = categorical.where(categorical.notna(), np.nan)
        # float32 halves memory against pandas' default float64. With ~430
        # columns and ~590k rows that is the difference between ~2 GB and ~1 GB
        # per copy, and its 7 significant digits are plenty for these features.
        out[self.numeric_columns_] = out[self.numeric_columns_].astype("float32")
        return out


class DropColumns(_DataFrameTransformer):
    """Remove columns that were needed to build features but are not inputs."""

    def __init__(self, columns: tuple[str, ...] = (TIME_COLUMN,)):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_out_ = [c for c in X.columns if c not in self.columns]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.feature_names_out_]


def build_preprocessor(min_category_count: int = 50, card_smoothing: float = 10.0) -> Pipeline:
    """Create an unfitted preprocessing pipeline.

    min_category_count: categories seen fewer times than this in training are
    grouped into one shared "infrequent" code, instead of each getting a code
    the model cannot learn much about.
    """
    encode = ColumnTransformer(
        [
            (
                "categorical",
                OrdinalEncoder(
                    min_frequency=min_category_count,
                    handle_unknown="use_encoded_value",  # a category never seen in training
                    unknown_value=-1,
                    encoded_missing_value=-2,  # missing is its own code, not a guess
                ),
                make_column_selector(dtype_include=object),
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                make_column_selector(dtype_include=np.number),
            ),
        ],
        verbose_feature_names_out=False,
    )
    pipeline = Pipeline(
        [
            ("inputs", ColumnTyper()),
            ("features", StatelessFeatures()),
            ("card_stats", CardAmountStats(smoothing=card_smoothing)),
            ("drop_time", DropColumns()),
            ("encode", encode),
        ]
    )
    return pipeline.set_output(transform="pandas")
