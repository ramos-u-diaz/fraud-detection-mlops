"""Tests for the champion vs challenger comparison."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_raw
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from fraud_detection.compare import (
    compare_models,
    comparison_window,
    format_comparison,
    paired_bootstrap,
    recommend,
)
from fraud_detection.evaluate import Costs
from fraud_detection.preprocessing import build_preprocessor
from fraud_detection.scorer import FraudScorer
from fraud_detection.split import time_split


@pytest.fixture(scope="module")
def data():
    raw = make_raw(4_000)
    raw.loc[raw["isFraud"] == 1, "TransactionAmt"] *= 8  # give the models a signal
    return time_split(raw)


def fit_scorer(split, model, threshold):
    pre = build_preprocessor(min_category_count=20).fit(split.train)
    model.fit(pre.transform(split.train), split.train["isFraud"])
    return FraudScorer(pre, model, threshold=threshold, info={})


def test_a_model_against_itself_is_no_clear_difference(data):
    scorer = fit_scorer(data, LogisticRegression(max_iter=1_000), threshold=0.1)
    inputs = data.test.drop(columns=["isFraud"])
    report = compare_models(inputs, data.test["isFraud"].to_numpy(), scorer, scorer)
    assert report["champion"] == report["challenger"]
    assert report["bootstrap"]["cost_diff_95"] == [0.0, 0.0]
    assert report["recommendation"] == "keep champion (no clear difference)"
    assert "Recommendation" in format_comparison(report, ("1", "1"))


def test_a_clearly_better_challenger_is_promoted(data):
    useless = fit_scorer(data, DummyClassifier(strategy="prior"), threshold=0.5)
    good = fit_scorer(data, LogisticRegression(max_iter=1_000), threshold=0.1)
    inputs = data.test.drop(columns=["isFraud"])
    report = compare_models(inputs, data.test["isFraud"].to_numpy(), useless, good)
    assert report["challenger"]["pr_auc"] > report["champion"]["pr_auc"]
    assert report["bootstrap"]["cost_diff_95"][1] < 0
    assert report["recommendation"] == "promote"
    # And the other way round, the worse model is never promoted.
    reverse = compare_models(inputs, data.test["isFraud"].to_numpy(), good, useless)
    assert reverse["recommendation"] == "keep champion"


def test_recommendation_rules():
    assert recommend({"cost_diff_95": [-500, -10]}) == "promote"
    assert recommend({"cost_diff_95": [10, 500]}) == "keep champion"
    assert recommend({"cost_diff_95": [-500, 200]}).startswith("keep champion")


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    a = rng.random(500)
    first = paired_bootstrap(y, a, a + 0.01, (0.5, 0.5), Costs(), n=200, seed=3)
    again = paired_bootstrap(y, a, a + 0.01, (0.5, 0.5), Costs(), n=200, seed=3)
    assert first == again
    assert first["pr_auc_diff_95"] == [0.0, 0.0]  # same ranking, same PR-AUC on every resample


def test_rows_the_challenger_trained_on_are_left_out():
    labeled = pd.DataFrame(
        {"TransactionID": [1, 2, 3], "isFraud": [0, 1, 0], "period": ["test", "validation", "test"]}
    )
    kept, dropped = comparison_window(labeled, challenger_trained_on_validation=True)
    assert kept["TransactionID"].tolist() == [1, 3] and dropped == 1
    kept, dropped = comparison_window(labeled, challenger_trained_on_validation=False)
    assert len(kept) == 3 and dropped == 0
