import pytest
from conftest import make_raw

from fraud_detection.config import Settings
from fraud_detection.prepare import prepare
from fraud_detection.training import train

mlflow = pytest.importorskip("mlflow")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    out = tmp_path_factory.mktemp("prepared")
    settings = Settings(local_prepared_dir=out)
    raw = make_raw(3_000)
    # Give fraud a learnable pattern so the models have something to find.
    raw.loc[raw["isFraud"] == 1, "TransactionAmt"] *= 8
    prepare(raw, out, settings, min_category_count=20)
    return out, settings


@pytest.fixture
def tracking_uri(tmp_path):
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


@pytest.mark.parametrize(
    "model, imbalance",
    [
        ("logreg", "class_weight"),
        ("xgboost", "class_weight"),
        ("xgboost", "smote"),
        ("logreg", "none"),
    ],
)
def test_training_logs_a_complete_run(prepared, tracking_uri, model, imbalance):
    out, settings = prepared
    results = train(
        model, imbalance, out, n_estimators=30, tracking_uri=tracking_uri, settings=settings
    )

    val = results["validation"]
    assert 0 <= val["pr_auc"] <= 1
    assert val["pr_auc"] > val["fraud_rate"]  # better than random on the planted pattern
    assert "test" not in results  # the test set is untouched without --final

    run = mlflow.MlflowClient(tracking_uri).get_run(results["run_id"])
    assert run.data.params["model"] == model
    assert run.data.params["imbalance"] == imbalance
    assert "validation_pr_auc" in run.data.metrics
    assert "git_commit" in run.data.tags
    artifacts = {a.path for a in mlflow.MlflowClient(tracking_uri).list_artifacts(run.info.run_id)}
    assert {"threshold.json", "data"} <= artifacts
    # The model itself is a "logged model" linked to the run.
    assert mlflow.search_logged_models(
        filter_string=f"source_run_id = '{run.info.run_id}'", output_format="list"
    )


def test_smote_only_adds_training_rows(prepared, tracking_uri):
    out, settings = prepared
    results = train("logreg", "smote", out, tracking_uri=tracking_uri, settings=settings)
    params = mlflow.MlflowClient(tracking_uri).get_run(results["run_id"]).data.params
    assert int(params["train_rows_after_resampling"]) > int(params["train_rows"])


def test_final_flag_scores_the_test_set(prepared, tracking_uri):
    out, settings = prepared
    results = train(
        "logreg", "class_weight", out, final=True, tracking_uri=tracking_uri, settings=settings
    )
    assert "test" in results
    # The threshold is chosen on validation and reused, never re-tuned on test.
    assert results["test"]["threshold"] == results["validation"]["threshold"]


def test_same_seed_same_results(prepared, tracking_uri):
    out, settings = prepared
    a = train(
        "xgboost",
        "class_weight",
        out,
        n_estimators=30,
        tracking_uri=tracking_uri,
        settings=settings,
    )
    b = train(
        "xgboost",
        "class_weight",
        out,
        n_estimators=30,
        tracking_uri=tracking_uri,
        settings=settings,
    )
    assert a["validation"]["pr_auc"] == b["validation"]["pr_auc"]


def test_logged_scorer_loads_and_scores_raw_transactions(prepared, tracking_uri):
    """The MLflow model takes raw transactions and applies the whole pipeline."""
    out, settings = prepared
    results = train(
        "xgboost", "none", out, n_estimators=30, tracking_uri=tracking_uri, settings=settings
    )

    mlflow.set_tracking_uri(tracking_uri)
    loaded = mlflow.pyfunc.load_model(f"runs:/{results['run_id']}/fraud_scorer")
    raw = make_raw(20, seed=7)
    scored = loaded.predict(raw)

    assert list(scored.columns) == ["fraud_probability", "is_alert"]
    assert scored["fraud_probability"].between(0, 1).all()
    threshold = results["validation"]["threshold"]
    assert (scored["is_alert"] == (scored["fraud_probability"] >= threshold)).all()
