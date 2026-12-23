"""Stage 5: version trained models, choose which one is live, and ship it with a model card.

The MLflow Model Registry keeps numbered versions of a named model
("fraud-detector" v1, v2, ...). Aliases are movable labels on those versions:

- challenger: the newest candidate, registered but not yet trusted
- champion:   the version production should serve

Moving "champion" to another version is how you deploy, and moving it back is
how you roll back. Nothing is retrained or rebuilt; the label just moves.

Run from the repo root:

    python -m fraud_detection.registry list
    python -m fraud_detection.registry register --run-id latest   # or a specific run ID
    python -m fraud_detection.registry promote --version 2
    python -m fraud_detection.registry export            # champion -> models/fraud-detector/v2/
    python -m fraud_detection.registry export --upload   # ... and to S3

An export writes the MLflow model plus MODEL_CARD.md to
models/fraud-detector/v<N>/ (and s3://<bucket>/models/fraud-detector/v<N>/).
With --upload it also writes models/fraud-detector/champion.json, a small
pointer file naming the live version, which serving will read in stage 6.
Model files live in S3 and the registry by version, never in git.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from fraud_detection.config import REPO_ROOT, Settings, get_settings
from fraud_detection.training import DEFAULT_TRACKING_URI, EXPERIMENT_NAME, SCORER_ARTIFACT

MODEL_NAME = "fraud-detector"
CHAMPION, CHALLENGER = "champion", "challenger"
LOCAL_EXPORT_DIR = REPO_ROOT / "models" / MODEL_NAME
S3_MODEL_PREFIX = f"models/{MODEL_NAME}"


def _client(tracking_uri: str | None = None):
    import mlflow

    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    return mlflow.MlflowClient()


def latest_run_id(tracking_uri: str | None = None) -> str:
    """The most recent training run, so you don't have to copy its ID by hand."""
    import mlflow

    _client(tracking_uri)
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT_NAME], order_by=["start_time DESC"], max_results=1
    )
    if runs.empty:
        raise SystemExit("No training runs yet. Run `python -m fraud_detection.training` first.")
    return str(runs["run_id"].iloc[0])


def register(run_id: str, tracking_uri: str | None = None) -> str:
    """Add a training run's scorer to the registry as a new version, labelled challenger.

    run_id can be "latest" for the most recent training run.
    """
    import mlflow

    client = _client(tracking_uri)
    if run_id == "latest":
        run_id = latest_run_id(tracking_uri)
    run = client.get_run(run_id)
    logged = mlflow.search_logged_models(
        # Search the run's own experiment. Without this, MLflow only searches
        # the "active" experiment, which in a fresh process is the default one.
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}' AND name = '{SCORER_ARTIFACT}'",
        output_format="list",
    )
    if not logged:
        raise SystemExit(f"Run {run_id} has no logged '{SCORER_ARTIFACT}' model to register.")
    version = str(mlflow.register_model(logged[0].model_uri, MODEL_NAME).version)
    for key in ("validation_pr_auc", "validation_roc_auc", "validation_recall"):
        if key in run.data.metrics:
            client.set_model_version_tag(MODEL_NAME, version, key, f"{run.data.metrics[key]:.4f}")
    client.set_model_version_tag(MODEL_NAME, version, "model", run.data.params.get("model", "?"))
    client.set_registered_model_alias(MODEL_NAME, CHALLENGER, version)
    return version


def promote(version: str, tracking_uri: str | None = None) -> str | None:
    """Make a version the champion. Returns the version that was champion before, if any."""
    client = _client(tracking_uri)
    previous = _alias_version(client, CHAMPION)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, str(version))
    return previous


def _alias_version(client, alias: str) -> str | None:
    from mlflow.exceptions import MlflowException

    try:
        return str(client.get_model_version_by_alias(MODEL_NAME, alias).version)
    except MlflowException:
        return None


def load_scorer(alias: str, tracking_uri: str | None = None):
    """Return (scorer, version) for the version behind an alias, straight from the registry."""
    import tempfile

    import joblib
    import mlflow

    client = _client(tracking_uri)
    version = _alias_version(client, alias)
    if version is None:
        raise SystemExit(f"No version has the alias '{alias}'.")
    with tempfile.TemporaryDirectory() as tmp:
        mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{MODEL_NAME}/{version}", dst_path=tmp
        )
        scorer = joblib.load(next(Path(tmp).rglob("scorer.joblib")))
    return scorer, version


def list_versions(tracking_uri: str | None = None) -> list[dict]:
    client = _client(tracking_uri)
    aliases: dict[str, list[str]] = {}
    for alias in (CHAMPION, CHALLENGER):
        v = _alias_version(client, alias)
        if v:
            aliases.setdefault(v, []).append(alias)
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    return [
        {
            "version": str(v.version),
            "aliases": aliases.get(str(v.version), []),
            "run_id": v.run_id,
            **v.tags,
        }
        for v in sorted(versions, key=lambda v: int(v.version))
    ]


def model_card(version: str, scorer_info: dict, run_metrics: dict) -> str:
    """A model card: what the model is, how it was judged, and where it falls short."""
    val = scorer_info.get("validation", {})
    split = {s["set"]: s for s in (scorer_info.get("data") or {}).get("split") or []}

    def window(name: str) -> str:
        s = split.get(name)
        if not s:
            return "unknown"
        days = f"days {s['first_day']}–{s['last_day']}"
        return f"{days}, {s['rows']:,} rows, {s['fraud_rate']:.2%} fraud"

    test_lines = ""
    if "test_pr_auc" in run_metrics:
        test_lines = (
            f"| Test (scored once) | {run_metrics['test_pr_auc']:.3f} | "
            f"{run_metrics['test_roc_auc']:.3f} | {run_metrics['test_precision']:.3f} | "
            f"{run_metrics['test_recall']:.3f} | {run_metrics['test_alert_rate']:.1%} |\n"
        )
    costs = scorer_info.get("costs", {})
    return f"""# Model card: {MODEL_NAME} v{version}

Generated {datetime.now(timezone.utc):%Y-%m-%d} from MLflow run `{scorer_info.get("run_id")}`.

## What it is

A fraud-risk classifier (model type: {scorer_info.get("model")}) for e-commerce payment
transactions, bundled with its preprocessing pipeline and alert threshold. Input: one or
more raw transactions (IEEE-CIS columns; missing columns are allowed). Output:
`fraud_probability` (0–1) and `is_alert` (probability ≥ {val.get("threshold", float("nan")):.4f}).
Class imbalance handling: {scorer_info.get("imbalance")}.

## Intended use

Flag transactions for review or step-up verification. It is a ranking aid for a fraud
team, not an automatic decline: about {val.get("precision", 0):.0%} of alerts were fraud on
validation.

## Data

Trained on the IEEE-CIS fraud dataset (Vesta, ~6 months of e-commerce transactions),
split by time:

- Train: {window("train")}
- Validation: {window("validation")} (model and threshold chosen here)
- Test: {window("test")}

## Performance

Threshold chosen for the lowest cost with a missed fraud = {costs.get("missed_fraud")}
and a false alarm = {costs.get("false_alarm")} (placeholder costs).

| Set | PR-AUC | ROC-AUC | Precision | Recall | Alert rate |
|---|---|---|---|---|---|
| Validation | {val.get("pr_auc", float("nan")):.3f} | {val.get("roc_auc", float("nan")):.3f} | \
{val.get("precision", float("nan")):.3f} | {val.get("recall", float("nan")):.3f} | \
{val.get("alert_rate", float("nan")):.1%} |
{test_lines}
A random model's PR-AUC equals the fraud rate (~0.035).

## Limitations and risks

- **Time drift.** Fraud patterns change. The data covers ~6 months; performance on later
  traffic is unknown until it is monitored (stage 8).
- **Relative time.** `TransactionDT` has an unknown start, so "hour" is not local clock time.
- **Sparse live inputs.** Live transactions may carry far fewer columns than training rows.
  Missing columns are filled the same way as in training, but a model that relied on them
  will be weaker on such traffic. The current simulator sends no identity fields.
- **Placeholder costs.** The threshold reflects assumed costs; real costs from the business
  should replace them, which only needs a new threshold, not retraining.
- **Fairness.** The data has no protected attributes, so no fairness review was possible.
  Email domain, device and address fields can still act as proxies.

## How to load

```python
import mlflow
scorer = mlflow.pyfunc.load_model("models:/{MODEL_NAME}/{version}")
scorer.predict(raw_transactions_dataframe)
```
"""


def champion_pointer(version: str, prefix: str, scorer_relative_path: Path) -> dict:
    return {
        "version": version,
        "s3_prefix": prefix,
        "scorer_key": f"{prefix}/{Path(scorer_relative_path).as_posix()}",
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def export(
    alias: str = CHAMPION,
    upload: bool = False,
    out_root: Path = LOCAL_EXPORT_DIR,
    tracking_uri: str | None = None,
    settings: Settings | None = None,
) -> Path:
    """Copy the version behind an alias to models/fraud-detector/v<N>/, with its model card."""
    import joblib
    import mlflow

    settings = settings or get_settings()
    client = _client(tracking_uri)
    version = _alias_version(client, alias)
    if version is None:
        raise SystemExit(f"No version has the alias '{alias}'. Run `register` or `promote` first.")

    out_dir = Path(out_root) / f"v{version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{MODEL_NAME}/{version}", dst_path=str(out_dir)
    )
    scorer_file = next(out_dir.rglob("scorer.joblib"))
    scorer = joblib.load(scorer_file)
    run_metrics = client.get_run(scorer.info["run_id"]).data.metrics
    (out_dir / "MODEL_CARD.md").write_text(
        model_card(version, scorer.info, run_metrics), encoding="utf-8"
    )

    if upload:
        import boto3

        s3 = boto3.client("s3", region_name=settings.aws_region)
        prefix = f"{S3_MODEL_PREFIX}/v{version}"
        for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
            s3.upload_file(
                str(path), settings.bucket_name, f"{prefix}/{path.relative_to(out_dir).as_posix()}"
            )
        print(f"Uploaded to s3://{settings.bucket_name}/{prefix}/")
        if alias == CHAMPION:
            # Serving reads this pointer to find the live version. Rolling back
            # means exporting an older version as champion, which rewrites it.
            pointer = champion_pointer(version, prefix, scorer_file.relative_to(out_dir))
            s3.put_object(
                Bucket=settings.bucket_name,
                Key=f"{S3_MODEL_PREFIX}/{CHAMPION}.json",
                Body=json.dumps(pointer, indent=2).encode(),
            )
            print(f"Updated s3://{settings.bucket_name}/{S3_MODEL_PREFIX}/{CHAMPION}.json")
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show every version and its aliases")
    p_reg = sub.add_parser("register", help="add a training run as a new version (challenger)")
    p_reg.add_argument("--run-id", required=True, help='a run ID, or "latest"')
    p_pro = sub.add_parser("promote", help="make a version the champion")
    p_pro.add_argument("--version", required=True)
    p_exp = sub.add_parser("export", help="write a version and its model card to models/")
    p_exp.add_argument("--alias", default=CHAMPION, choices=[CHAMPION, CHALLENGER])
    p_exp.add_argument("--upload", action="store_true", help="also copy to S3")
    args = parser.parse_args(argv)

    if args.command == "list":
        for v in list_versions():
            print(json.dumps(v))
    elif args.command == "register":
        version = register(args.run_id)
        print(f"Registered {MODEL_NAME} v{version} as {CHALLENGER}.")
        print("To make it the champion, run:")
        print(f"  python -m fraud_detection.registry promote --version {version}")
    elif args.command == "promote":
        previous = promote(args.version)
        print(f"{MODEL_NAME} v{args.version} is now {CHAMPION} (was: v{previous or '-'}).")
    elif args.command == "export":
        out = export(args.alias, upload=args.upload)
        print(f"Exported to {out}")


if __name__ == "__main__":
    main()
