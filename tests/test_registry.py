import pytest
from conftest import make_raw

from fraud_detection.config import Settings
from fraud_detection.prepare import prepare
from fraud_detection.training import train

mlflow = pytest.importorskip("mlflow")
registry = pytest.importorskip("fraud_detection.registry")


@pytest.fixture(scope="module")
def tracking_uri(tmp_path_factory):
    return f"sqlite:///{(tmp_path_factory.mktemp('mlflow') / 'mlflow.db').as_posix()}"


@pytest.fixture(scope="module")
def two_runs(tmp_path_factory, tracking_uri):
    out = tmp_path_factory.mktemp("prepared")
    settings = Settings(local_prepared_dir=out)
    raw = make_raw(3_000)
    raw.loc[raw["isFraud"] == 1, "TransactionAmt"] *= 8
    prepare(raw, out, settings, min_category_count=20)
    a = train("logreg", "none", out, tracking_uri=tracking_uri, settings=settings)
    b = train(
        "xgboost",
        "none",
        out,
        n_estimators=30,
        final=True,
        tracking_uri=tracking_uri,
        settings=settings,
    )
    return a["run_id"], b["run_id"]


def test_register_promote_and_roll_back(two_runs, tracking_uri):
    run_a, run_b = two_runs
    v1 = registry.register(run_a, tracking_uri)
    v2 = registry.register(run_b, tracking_uri)
    assert (v1, v2) == ("1", "2")

    versions = {v["version"]: v for v in registry.list_versions(tracking_uri)}
    assert versions["2"]["aliases"] == ["challenger"]  # the newest registration
    assert versions["2"]["model"] == "xgboost"
    assert "validation_pr_auc" in versions["2"]

    assert registry.promote("1", tracking_uri) is None  # no champion before
    assert registry.promote("2", tracking_uri) == "1"
    assert registry.promote("1", tracking_uri) == "2"  # roll back: just move the label


def test_export_writes_model_and_card(two_runs, tracking_uri, tmp_path):
    registry.promote("2", tracking_uri)
    out = registry.export(out_root=tmp_path, tracking_uri=tracking_uri)

    assert out == tmp_path / "v2"
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "# Model card: fraud-detector v2" in card
    assert "Test (scored once)" in card  # run b was trained with final=True
    assert "Limitations" in card
    assert list(out.rglob("scorer.joblib")) and list(out.rglob("MLmodel"))

    # The exported copy loads and scores on its own.
    model_dir = next(out.rglob("MLmodel")).parent
    scored = mlflow.pyfunc.load_model(str(model_dir)).predict(make_raw(5, seed=3))
    assert len(scored) == 5


def test_export_without_champion_explains_what_to_do(tmp_path):
    uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    with pytest.raises(SystemExit, match="register"):
        registry.export(out_root=tmp_path, tracking_uri=uri)


def test_champion_pointer():
    pointer = registry.champion_pointer(
        "3", "models/fraud-detector/v3", "fraud_scorer/artifacts/scorer.joblib"
    )
    assert pointer["version"] == "3"
    assert pointer["scorer_key"] == "models/fraud-detector/v3/fraud_scorer/artifacts/scorer.joblib"


def test_register_latest_picks_the_newest_run(two_runs, tracking_uri):
    _, newest = two_runs
    assert registry.latest_run_id(tracking_uri) == newest
    version = registry.register("latest", tracking_uri)
    assert (
        mlflow.MlflowClient(tracking_uri).get_model_version("fraud-detector", version).run_id
        == newest
    )


def test_register_works_from_a_fresh_process(two_runs, tracking_uri):
    """A new terminal has no "active" experiment; register must still find the model."""
    _, run_b = two_runs
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("some-other-experiment")  # like a fresh process: not ours
    version = registry.register(run_b, tracking_uri)
    assert (
        mlflow.MlflowClient(tracking_uri).get_model_version("fraud-detector", version).run_id
        == run_b
    )


def test_load_scorer_by_alias(two_runs, tracking_uri):
    registry.promote("2", tracking_uri)
    scorer, version = registry.load_scorer("champion", tracking_uri)
    assert version == "2"
    assert 0 < scorer.threshold < 1
    with pytest.raises(SystemExit, match="alias 'nobody'"):
        registry.load_scorer("nobody", tracking_uri)
