"""Stage 4: train baseline models on data/prepared/ and log every run to MLflow.

Run from the repo root, after `python -m fraud_detection.prepare`:

    python -m fraud_detection.training --model logreg
    python -m fraud_detection.training --model xgboost
    python -m fraud_detection.training --model xgboost --imbalance class_weight
    python -m mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare at http://localhost:5000

Two baselines, on purpose:

- logreg:  logistic regression. Simple, fast, and the floor every fancier model
           has to beat. If XGBoost barely beats it, the extra complexity may
           not be worth it.
- xgboost: gradient-boosted trees, usually the strongest choice for tabular data.

Three ways to handle "fraud is rare" (--imbalance), so you can measure which helps:

- none:          train on the data as it is (the default; it won, see the README)
- class_weight:  make each fraud row count more in the loss
- smote:         add synthetic fraud rows to the training set (first-pass approach)

With the alert threshold tuned for cost afterwards, rebalancing mostly shifts
scores up without improving how well fraud is ranked, so it rarely helps.

What makes a run reproducible, and so what gets logged with it:
the code (git commit), the data (the prepared metadata), every setting, and a
fixed random seed. Anyone can rerun the same commit on the same data and get
the same model.

The test set is not touched unless you pass --final, which you should do once,
for the model you have already chosen on validation.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection.config import REPO_ROOT, Settings, get_settings
from fraud_detection.evaluate import Costs, best_threshold, decision_metrics, ranking_metrics
from fraud_detection.prepare import git_commit
from fraud_detection.scorer import FraudScorer, FraudScorerPyfunc

MODELS = ("logreg", "xgboost")
IMBALANCE = ("none", "class_weight", "smote")
EXPERIMENT_NAME = "fraud-detection-v2"
SCORER_ARTIFACT = "fraud_scorer"  # name of the logged MLflow model inside each run
DEFAULT_TRACKING_URI = f"sqlite:///{(REPO_ROOT / 'mlflow.db').as_posix()}"


def load_prepared(prepared_dir: Path, name: str, settings: Settings):
    df = pd.read_parquet(prepared_dir / f"{name}.parquet")
    y = df.pop(settings.target_column).to_numpy()
    df.pop(settings.id_column)
    return df, y


def build_model(model: str, imbalance: str, y_train: np.ndarray, seed: int, n_estimators: int):
    """An unfitted model with its imbalance handling configured."""
    fraud_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # The category codes from stage 3 are not scaled (they range from -2 to
        # the number of categories). Trees don't care, but logistic regression
        # converges slowly on unscaled inputs, so it gets its own scaler.
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced" if imbalance == "class_weight" else None,
                max_iter=2_000,
                random_state=seed,
            ),
        )
    if model == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.5,
            # XGBoost's version of class weights: fraud rows count `ratio` times more.
            scale_pos_weight=fraud_ratio if imbalance == "class_weight" else 1.0,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
        )
    raise ValueError(f"unknown model {model!r}; choose from {MODELS}")


def resample(X: pd.DataFrame, y: np.ndarray, imbalance: str, seed: int):
    """SMOTE on the training set only. Validation and test always stay real."""
    if imbalance != "smote":
        return X, y
    from imblearn.over_sampling import SMOTE

    return SMOTE(sampling_strategy=0.3, random_state=seed).fit_resample(X, y)


def train(
    model_name: str = "xgboost",
    imbalance: str = "none",
    prepared_dir: Path | None = None,
    costs: Costs | None = None,
    n_estimators: int = 1_000,
    final: bool = False,
    tracking_uri: str | None = None,
    settings: Settings | None = None,
) -> dict:
    """Train one model, choose its threshold on validation, log it all to MLflow."""
    import mlflow
    import mlflow.pyfunc

    settings = settings or get_settings()
    costs = costs or Costs()
    prepared_dir = Path(prepared_dir or settings.local_prepared_dir)
    if imbalance not in IMBALANCE:
        raise ValueError(f"unknown imbalance {imbalance!r}; choose from {IMBALANCE}")

    X_train, y_train = load_prepared(prepared_dir, "train", settings)
    X_val, y_val = load_prepared(prepared_dir, "validation", settings)
    X_fit, y_fit = resample(X_train, y_train, imbalance, settings.random_seed)

    model = build_model(model_name, imbalance, y_train, settings.random_seed, n_estimators)
    if model_name == "xgboost":
        # Early stopping watches validation PR-AUC and stops adding trees when
        # it stops improving. That is a use of validation for tuning, which is
        # one more reason the test set exists.
        model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_fit, y_fit)

    val_scores = model.predict_proba(X_val)[:, 1]
    threshold = best_threshold(y_val, val_scores, costs)
    results = {
        "validation": ranking_metrics(y_val, val_scores)
        | decision_metrics(y_val, val_scores, threshold, costs)
    }
    if final:
        X_test, y_test = load_prepared(prepared_dir, "test", settings)
        test_scores = model.predict_proba(X_test)[:, 1]
        results["test"] = ranking_metrics(y_test, test_scores) | decision_metrics(
            y_test, test_scores, threshold, costs
        )

    prepared_meta = json.loads((prepared_dir / "metadata.json").read_text())
    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{model_name}-{imbalance}") as run:
        mlflow.set_tags(
            {
                "git_commit": git_commit() or "unknown",  # the training code
                "data_git_commit": prepared_meta.get("git_commit") or "unknown",  # the prep code
                "data_created_at": prepared_meta["created_at"],
                "final_test_evaluation": str(final),
            }
        )
        mlflow.log_params(
            {
                "model": model_name,
                "imbalance": imbalance,
                "seed": settings.random_seed,
                "cost_missed_fraud": costs.missed_fraud,
                "cost_false_alarm": costs.false_alarm,
                "n_features": X_train.shape[1],
                "train_rows": len(y_train),
                "train_rows_after_resampling": len(y_fit),
                **{f"model__{k}": v for k, v in model.get_params().items() if _loggable(v)},
            }
        )
        if model_name == "xgboost":
            mlflow.log_param("best_iteration", model.best_iteration)
        for split_name, metrics in results.items():
            mlflow.log_metrics({f"{split_name}_{k}": v for k, v in metrics.items()})

        # Stage 5: log preprocessing + model + threshold as one MLflow model,
        # so the Model Registry can version it and serving can load it whole.
        scorer = FraudScorer(
            preprocessor=joblib.load(prepared_dir / "preprocessor.joblib"),
            model=model,
            threshold=threshold,
            info={
                "run_id": run.info.run_id,
                "model": model_name,
                "imbalance": imbalance,
                "costs": vars(costs),
                "validation": results["validation"],
                "data": {k: prepared_meta.get(k) for k in ("created_at", "git_commit", "split")},
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            scorer_path = Path(tmp) / "scorer.joblib"
            joblib.dump(scorer, scorer_path)
            mlflow.pyfunc.log_model(
                name=SCORER_ARTIFACT,
                python_model=FraudScorerPyfunc(),
                artifacts={"scorer": str(scorer_path)},
                pip_requirements=_serving_requirements(),
                # Ship this package's code with the model, so loading it does
                # not depend on the fraud_detection package being installed.
                code_paths=[str(Path(__file__).parent)],
            )
        mlflow.log_dict({"threshold": threshold, "costs": vars(costs)}, "threshold.json")
        mlflow.log_artifact(str(prepared_dir / "metadata.json"), artifact_path="data")

        results["run_id"] = run.info.run_id
    return results


def _serving_requirements() -> list[str]:
    """Libraries (pinned to the versions used now) needed to load the scorer."""
    from importlib.metadata import version

    packages = ["scikit-learn", "pandas", "numpy", "xgboost", "joblib"]
    return [f"{p}=={version(p)}" for p in packages]


def _loggable(value) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def format_results(results: dict) -> str:
    lines = []
    for split_name in ("validation", "test"):
        if split_name not in results:
            continue
        m = results[split_name]
        lines += [
            f"{split_name}:",
            f"  PR-AUC    {m['pr_auc']:.4f}   (random model: {m['fraud_rate']:.4f})",
            f"  ROC-AUC   {m['roc_auc']:.4f}",
            f"  threshold {m['threshold']:.4f}  ->  precision {m['precision']:.3f}, "
            f"recall {m['recall']:.3f}, alerts on {m['alert_rate']:.2%} of transactions",
            f"  cost      {m['cost']:,.0f}  (never alerting: {m['cost_no_model']:,.0f})",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, default="xgboost")
    parser.add_argument("--imbalance", choices=IMBALANCE, default="none")
    parser.add_argument("--cost-missed-fraud", type=float, default=Costs.missed_fraud)
    parser.add_argument("--cost-false-alarm", type=float, default=Costs.false_alarm)
    parser.add_argument("--n-estimators", type=int, default=1_000, help="xgboost max trees")
    parser.add_argument("--final", action="store_true", help="also score the test set (do once)")
    args = parser.parse_args(argv)

    results = train(
        model_name=args.model,
        imbalance=args.imbalance,
        costs=Costs(args.cost_missed_fraud, args.cost_false_alarm),
        n_estimators=args.n_estimators,
        final=args.final,
    )
    print(format_results(results))
    print(f"\nRun ID: {results['run_id']}")
    print("To register this run as a new model version, run:")
    print(f"  python -m fraud_detection.registry register --run-id {results['run_id']}")


if __name__ == "__main__":
    main()
