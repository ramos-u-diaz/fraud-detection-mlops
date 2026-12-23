"""Stage 3 data preparation: raw CSVs -> time split -> fitted pipeline -> saved outputs.

Run from the repo root:

    python -m fraud_detection.prepare --nrows 100000   # quick run on the oldest 100k rows
    python -m fraud_detection.prepare                  # full data
    python -m fraud_detection.prepare --upload         # also copy outputs to S3

Writes to data/prepared/ (and s3://<bucket>/data/prepared/ with --upload):

    train.parquet, validation.parquet, test.parquet   model-ready features + isFraud + TransactionID
    preprocessor.joblib                               the fitted pipeline, for training and serving
    metadata.json                                     what was run, on what, and what came out

Parquet instead of CSV: it keeps column types, is several times smaller and
much faster to read. joblib is scikit-learn's recommended way to save a model.

There is no SMOTE here any more. Whether to oversample, or to use class weights
instead, is a modeling choice and moves to stage 4, where its effect on the
validation score can be measured.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from fraud_detection.config import REPO_ROOT, Settings, get_settings
from fraud_detection.data import load_raw
from fraud_detection.preprocessing import build_preprocessor
from fraud_detection.split import describe_split, time_split


def git_commit() -> str | None:
    """The commit the code was run from, so any output can be traced to its code."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare(
    raw: pd.DataFrame,
    out_dir: Path,
    settings: Settings,
    min_category_count: int = 50,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict:
    """Split, fit the pipeline on train only, transform all three sets, save everything.

    The default 70/15/15 split trained the first champion. Retraining (stage 8e)
    uses a smaller validation share, for example 80/5/15, so the challenger
    learns from more recent months while the test month stays untouched.
    """
    split = time_split(
        raw,
        time_column=settings.time_column,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
    )
    summary = describe_split(split, settings.target_column)
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    preprocessor = build_preprocessor(min_category_count=min_category_count)
    # The single most important line of this stage: fit on train, and only train.
    # (fit_transform fits and transforms train in one pass, saving a second pass.)
    train_features = preprocessor.fit_transform(split.train)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in split._asdict().items():
        features = train_features if name == "train" else preprocessor.transform(part)
        features[settings.id_column] = part[settings.id_column].to_numpy()
        features[settings.target_column] = part[settings.target_column].to_numpy()
        features.to_parquet(out_dir / f"{name}.parquet", index=False)
        print(f"Saved {name}.parquet: {features.shape[0]:,} rows, {features.shape[1] - 2} features")

    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "data_source": settings.data_source,
        "raw_rows": len(raw),
        "min_category_count": min_category_count,
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "n_features": len(preprocessor.get_feature_names_out()),
        "feature_names": list(preprocessor.get_feature_names_out()),
        "split": summary.reset_index(names="set").to_dict(orient="records"),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
    return metadata


def upload_to_s3(out_dir: Path, settings: Settings) -> None:
    import boto3

    s3 = boto3.client("s3", region_name=settings.aws_region)
    for path in sorted(out_dir.iterdir()):
        key = f"{settings.prepared_prefix}/{path.name}"
        s3.upload_file(str(path), settings.bucket_name, key)
        print(f"Uploaded s3://{settings.bucket_name}/{key}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nrows", type=int, default=None, help="read only the oldest N rows")
    parser.add_argument("--min-category-count", type=int, default=50)
    parser.add_argument("--upload", action="store_true", help="copy outputs to S3")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    args = parser.parse_args(argv)

    settings = get_settings()
    print(f"Loading raw data from: {settings.data_source}")
    raw = load_raw(settings, nrows=args.nrows)
    prepare(
        raw,
        settings.local_prepared_dir,
        settings,
        args.min_category_count,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
    )
    if args.upload:
        upload_to_s3(settings.local_prepared_dir, settings)
    print(f"Done. Outputs in {settings.local_prepared_dir}")


if __name__ == "__main__":
    main()
