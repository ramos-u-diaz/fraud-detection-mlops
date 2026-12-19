"""How good is a fraud model? Metrics that stay honest when fraud is rare.

Your EDA findings made the key point: a model that calls everything "legit" is
~97% accurate and useless. This module scores models on what matters.

Ranking metrics (no threshold needed): how well does the model put fraud above
legit transactions?

- ROC-AUC: chance a random fraud scores higher than a random legit transaction.
  0.5 is a coin flip. With 97% legit rows it can look great while the model
  still raises many false alarms per fraud caught.
- PR-AUC (average precision): area under the precision-recall curve. Its
  baseline is the fraud rate (~0.03), not 0.5, so it is much harder to flatter.
  This is the main metric for comparing models from here on.

Decision metrics (need a threshold): once you pick "alert if score >= t",
what happens?

- precision: of the alerts raised, the share that were fraud
- recall:    of the fraud that happened, the share that was caught
- cost:      a missed fraud and a false alarm cost different amounts, so the
             threshold is chosen to make the total cost smallest, instead of
             the default 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class Costs:
    """What each kind of mistake costs, in the same unit (say, dollars).

    The defaults say one missed fraud costs as much as 20 false alarms: a
    chargeback, lost goods and an unhappy customer, against a short review or
    an extra verification step. They are placeholders to argue about, not facts.
    """

    missed_fraud: float = 100.0  # false negative
    false_alarm: float = 5.0  # false positive


def ranking_metrics(y_true, scores) -> dict[str, float]:
    y_true = np.asarray(y_true)
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "fraud_rate": float(y_true.mean()),  # PR-AUC of a random model, for comparison
    }


def decision_metrics(y_true, scores, threshold: float, costs: Costs = Costs()) -> dict[str, float]:
    y_true = np.asarray(y_true)
    alerts = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, alerts, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, alerts, zero_division=0)),
        "recall": float(recall_score(y_true, alerts, zero_division=0)),
        "alert_rate": float(alerts.mean()),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "cost": float(fn * costs.missed_fraud + fp * costs.false_alarm),
        # Cost of never alerting, to show what the model saves.
        "cost_no_model": float(y_true.sum() * costs.missed_fraud),
    }


def best_threshold(y_true, scores, costs: Costs = Costs()) -> float:
    """The alert threshold with the lowest total cost on this data.

    Pick it on the validation set, never on the test set: a threshold tuned on
    test makes the test score optimistic.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")
    sorted_scores, sorted_true = scores[order], y_true[order]

    # Alerting on the top k scores: frauds caught and false alarms raised, for every k.
    caught = np.concatenate([[0], np.cumsum(sorted_true)])
    false_alarms = np.concatenate([[0], np.cumsum(1 - sorted_true)])
    missed = y_true.sum() - caught
    cost = missed * costs.missed_fraud + false_alarms * costs.false_alarm

    # Only cut where the score changes, so tied scores are all in or all out.
    valid = np.concatenate([[True], np.r_[sorted_scores[1:] != sorted_scores[:-1], True]])
    k = int(np.argmin(np.where(valid, cost, np.inf)))
    if k == 0:
        return float(np.nextafter(sorted_scores[0], np.inf))  # alert on nothing
    return float(sorted_scores[k - 1])
