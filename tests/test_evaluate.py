import numpy as np
import pytest

from fraud_detection.evaluate import Costs, best_threshold, decision_metrics, ranking_metrics


def test_perfect_ranking():
    m = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["fraud_rate"] == 0.5


def test_pr_auc_is_harder_to_flatter_than_roc_auc():
    # 1 fraud among 100; the model ranks it above 95 of the 99 legit rows.
    y = np.zeros(100, dtype=int)
    y[0] = 1
    scores = np.linspace(0, 1, 100)
    scores[0] = scores[95]  # ties a high legit score
    m = ranking_metrics(y, scores)
    assert m["roc_auc"] > 0.9
    assert m["pr_auc"] < 0.5


def test_decision_metrics_counts_and_cost():
    m = decision_metrics([1, 1, 0, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.1], 0.5, Costs(100, 5))
    assert (m["true_positives"], m["false_positives"], m["false_negatives"]) == (1, 1, 1)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["cost"] == 105
    assert m["cost_no_model"] == 200


def test_best_threshold_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    scores = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1).round(2)  # rounding creates ties
    costs = Costs(50, 3)

    chosen = best_threshold(y, scores, costs)
    candidates = np.r_[np.unique(scores), 1.01]
    brute = min(decision_metrics(y, scores, t, costs)["cost"] for t in candidates)
    assert decision_metrics(y, scores, chosen, costs)["cost"] == pytest.approx(brute)


def test_expensive_false_alarms_raise_the_threshold():
    rng = np.random.default_rng(1)
    y = (rng.random(1000) < 0.05).astype(int)
    scores = y * 0.4 + rng.random(1000) * 0.6
    low = best_threshold(y, scores, Costs(missed_fraud=100, false_alarm=1))
    high = best_threshold(y, scores, Costs(missed_fraud=100, false_alarm=50))
    assert high > low


def test_alerting_on_nothing_when_alarms_are_too_costly():
    t = best_threshold([0, 1, 0], [0.9, 0.5, 0.1], Costs(missed_fraud=1, false_alarm=1_000))
    assert decision_metrics([0, 1, 0], [0.9, 0.5, 0.1], t)["alert_rate"] == 0
