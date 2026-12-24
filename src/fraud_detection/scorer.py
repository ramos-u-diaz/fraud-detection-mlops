"""The deployable unit: preprocessing + model + threshold, as one object.

Until now a "model" was three separate things: preprocessor.joblib from stage 3,
model.joblib from stage 4, and a threshold in threshold.json. Ship one without
the others, or a mismatched set, and production scores are silently wrong.

FraudScorer bundles them, so the only way to score a transaction is the right
way:

    scorer.score(raw_transactions)  ->  fraud_probability, is_alert

It is logged to MLflow as an MLflow *model* (the "pyfunc" format), which is
what the Model Registry versions, and what any MLflow tool can load with
`mlflow.pyfunc.load_model("models:/fraud-detector@champion")`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

try:  # MLflow is only needed to log or load the model through MLflow.
    import mlflow.pyfunc

    _PythonModel = mlflow.pyfunc.PythonModel
except ImportError:  # pragma: no cover
    _PythonModel = object


# The libraries a pickled scorer depends on. A pickle is only guaranteed to
# load and predict the same way with the exact versions it was saved with.
SCORER_LIBRARIES = ("scikit-learn", "xgboost", "numpy", "pandas", "joblib")


def library_versions() -> dict[str, str]:
    """Installed versions of SCORER_LIBRARIES (xgboost-cpu counts as xgboost)."""
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for name in SCORER_LIBRARIES:
        for candidate in (name, f"{name}-cpu"):
            try:
                found[name] = version(candidate)
                break
            except PackageNotFoundError:
                continue
    return found


def version_mismatches(saved: dict[str, str], installed: dict[str, str]) -> list[str]:
    """Human-readable differences, e.g. 'xgboost 3.0.2 -> 3.5.0'."""
    return [
        f"{name} {saved[name]} -> {installed.get(name, 'missing')}"
        for name in sorted(saved)
        if installed.get(name) != saved[name]
    ]


@dataclass
class FraudScorer:
    preprocessor: object  # the fitted stage 3 Pipeline
    model: object  # any fitted classifier with predict_proba
    threshold: float
    info: dict = field(default_factory=dict)  # run id, metrics, data window, ...

    def predict_proba(self, raw: pd.DataFrame) -> pd.Series:
        features = self.preprocessor.transform(raw)
        return pd.Series(self.model.predict_proba(features)[:, 1], index=raw.index)

    def score(self, raw: pd.DataFrame) -> pd.DataFrame:
        probability = self.predict_proba(raw)
        return pd.DataFrame(
            {
                "fraud_probability": probability,
                "is_alert": probability >= self.threshold,
            },
            index=raw.index,
        )


class FraudScorerPyfunc(_PythonModel):
    """Lets MLflow save, version and load a FraudScorer.

    MLflow stores scorer.joblib as an artifact of the model; load_context
    reads it back when the model is loaded.
    """

    def load_context(self, context):
        import joblib

        self.scorer = joblib.load(context.artifacts["scorer"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.scorer.score(model_input)
