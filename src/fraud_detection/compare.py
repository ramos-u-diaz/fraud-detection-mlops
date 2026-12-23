"""Stage 8e: should the challenger replace the champion?

Retraining produces a new model (the challenger). Its validation numbers are
not enough to promote it: the champion was validated on a different period, so
the two sets of numbers are not comparable. The fair test is to score the
*same* recent transactions with both models and compare.

    python -m fraud_detection.compare --days 30

Both models rescore the transactions in the inference log that have a fraud
label. Each uses its own threshold, because a threshold belongs to its model.
The command then reports, for each model, PR-AUC, recall, precision and cost,
and for the difference (challenger minus champion) a 95% interval from a paired
bootstrap: resample the same transactions many times and recompute both models
on each resample. If the interval for the cost difference sits entirely below
zero, the challenger is reliably cheaper. If it straddles zero, the data cannot
tell them apart, and the sensible default is to keep the champion: a change
always carries some risk, so it has to earn its place.

Leakage guard: a transaction the challenger trained on would flatter it.
Labels record which period they came from (replay --period), so rows from the
validation period are left out whenever the challenger was trained on it.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection.config import Settings, get_settings
from fraud_detection.evaluate import Costs, decision_metrics, ranking_metrics

N_BOOTSTRAP = 1_000


def evaluate_scores(y: np.ndarray, scores: np.ndarray, threshold: float, costs: Costs) -> dict:
    ranking = ranking_metrics(y, scores)
    decision = decision_metrics(y, scores, threshold, costs)
    return {
        "pr_auc": round(ranking["pr_auc"], 4),
        "roc_auc": round(ranking["roc_auc"], 4),
        "recall": round(decision["recall"], 4),
        "precision": round(decision["precision"], 4),
        "alert_rate": round(decision["alert_rate"], 4),
        "cost": decision["cost"],
        "threshold": round(threshold, 4),
    }


def _cost(y, scores, threshold, costs: Costs) -> float:
    alerts = scores >= threshold
    missed = np.sum((y == 1) & ~alerts)
    false_alarms = np.sum((y == 0) & alerts)
    return float(missed * costs.missed_fraud + false_alarms * costs.false_alarm)


def paired_bootstrap(
    y: np.ndarray,
    champion: np.ndarray,
    challenger: np.ndarray,
    thresholds: tuple[float, float],
    costs: Costs,
    n: int = N_BOOTSTRAP,
    seed: int = 0,
) -> dict:
    """95% intervals for challenger minus champion, on the same resampled rows."""
    rng = np.random.default_rng(seed)
    cost_diff, pr_auc_diff = [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue  # PR-AUC needs both classes in the resample
        cost_diff.append(
            _cost(yb, challenger[idx], thresholds[1], costs)
            - _cost(yb, champion[idx], thresholds[0], costs)
        )
        pr_auc_diff.append(
            average_precision_score(yb, challenger[idx])
            - average_precision_score(yb, champion[idx])
        )

    def interval(values):
        return [
            round(float(np.percentile(values, 2.5)), 4),
            round(float(np.percentile(values, 97.5)), 4),
        ]

    return {"cost_diff_95": interval(cost_diff), "pr_auc_diff_95": interval(pr_auc_diff)}


def recommend(bootstrap: dict) -> str:
    low, high = bootstrap["cost_diff_95"]
    if high < 0:
        return "promote"  # reliably cheaper
    if low > 0:
        return "keep champion"  # reliably more expensive
    return "keep champion (no clear difference)"


def comparison_window(
    labeled: pd.DataFrame, challenger_trained_on_validation: bool
) -> tuple[pd.DataFrame, int]:
    """Drop labeled rows the challenger may have trained on. Returns (rows, dropped)."""
    if not challenger_trained_on_validation or "period" not in labeled.columns:
        return labeled, 0
    keep = labeled["period"] != "validation"
    return labeled[keep], int((~keep).sum())


def compare_models(
    inputs: pd.DataFrame,
    y: np.ndarray,
    champion,
    challenger,
    costs: Costs | None = None,
    seed: int = 0,
) -> dict:
    costs = costs or Costs()
    y = np.asarray(y, dtype=int)
    champion_scores = np.asarray(champion.predict_proba(inputs), dtype=float)
    challenger_scores = np.asarray(challenger.predict_proba(inputs), dtype=float)
    report = {
        "rows": len(y),
        "frauds": int(y.sum()),
        "champion": evaluate_scores(y, champion_scores, champion.threshold, costs),
        "challenger": evaluate_scores(y, challenger_scores, challenger.threshold, costs),
    }
    report["bootstrap"] = paired_bootstrap(
        y,
        champion_scores,
        challenger_scores,
        (champion.threshold, challenger.threshold),
        costs,
        seed=seed,
    )
    report["recommendation"] = recommend(report["bootstrap"])
    return report


def format_comparison(report: dict, versions: tuple[str, str]) -> str:
    champ, chall = report["champion"], report["challenger"]
    lines = [
        f"Champion v{versions[0]} vs challenger v{versions[1]} on {report['rows']} labeled "
        f"live transactions ({report['frauds']} fraud)",
        "",
        f"  {'':<12}{'champion':>10}{'challenger':>12}",
    ]
    for key in ("pr_auc", "roc_auc", "recall", "precision", "alert_rate", "threshold"):
        lines.append(f"  {key:<12}{champ[key]:>10.3f}{chall[key]:>12.3f}")
    lines.append(f"  {'cost':<12}{champ['cost']:>10,.0f}{chall['cost']:>12,.0f}")
    boot = report["bootstrap"]
    lines += [
        "",
        "  Challenger minus champion, 95% intervals (paired bootstrap):",
        f"    cost    {boot['cost_diff_95'][0]:+,.0f} to {boot['cost_diff_95'][1]:+,.0f}",
        f"    PR-AUC  {boot['pr_auc_diff_95'][0]:+.3f} to {boot['pr_auc_diff_95'][1]:+.3f}",
        "",
        f"  Recommendation: {report['recommendation'].upper()}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--days", type=int, default=30, help="how many days of log to read")
    parser.add_argument(
        "--challenger-trained-on-validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="leave out labeled validation-period rows (on by default: retraining uses them)",
    )
    args = parser.parse_args(argv)

    import boto3

    from fraud_detection.monitoring import log_days, read_inference_log
    from fraud_detection.performance import join_labels, read_labels
    from fraud_detection.registry import CHALLENGER, CHAMPION, load_scorer

    settings: Settings = get_settings()
    s3 = boto3.client("s3", region_name=settings.aws_region)
    champion, champion_version = load_scorer(CHAMPION)
    challenger, challenger_version = load_scorer(CHALLENGER)
    if champion_version == challenger_version:
        raise SystemExit(
            f"Champion and challenger are both v{champion_version}. Register a new run."
        )

    today = datetime.now(timezone.utc).date()
    live = read_inference_log(s3, settings, log_days(today, args.days))
    if live.empty:
        raise SystemExit("No inference log rows in that window. Replay some transactions first.")
    labeled = join_labels(live, read_labels(s3, settings), settings)
    labeled, dropped = comparison_window(labeled, args.challenger_trained_on_validation)
    if dropped:
        print(f"Left out {dropped} validation-period rows the challenger may have trained on.")
    if labeled.empty or labeled[settings.target_column].nunique() < 2:
        raise SystemExit("Need labeled rows with both fraud and legit transactions to compare.")

    # The raw inputs exactly as the live model received them, for the labeled rows.
    inputs = live.drop_duplicates(settings.id_column, keep="last").set_index(settings.id_column)
    inputs = inputs.loc[labeled[settings.id_column]].reset_index()
    inputs = inputs.drop(columns=["fraud_probability", "is_alert", "model_version"])
    y = labeled[settings.target_column].astype(int).to_numpy()

    report = compare_models(inputs, y, champion, challenger)
    report["versions"] = {"champion": champion_version, "challenger": challenger_version}
    print(format_comparison(report, (champion_version, challenger_version)))

    now = datetime.now(timezone.utc)
    key = f"{settings.monitoring_prefix}/comparisons/{now:%Y%m%dT%H%M%S}.json"
    s3.put_object(Bucket=settings.bucket_name, Key=key, Body=json.dumps(report).encode())
    print(f"\nSaved s3://{settings.bucket_name}/{key}")
    if report["recommendation"] == "promote":
        print("\nTo make the challenger live:")
        print(f"  python -m fraud_detection.registry promote --version {challenger_version}")
        print("  python -m fraud_detection.registry export --upload")
        print("  python -m fraud_detection.monitoring profile")


if __name__ == "__main__":
    main()
