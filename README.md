# Real-Time Fraud Detection System

An end-to-end MLOps project that trains a fraud detection model on payment transactions and scores new transactions in real time on AWS. Transactions stream through Kinesis, a containerized Lambda scores them with the current champion model, results land in DynamoDB, high-risk transactions trigger an SNS alert, and a Streamlit dashboard shows what the pipeline is doing. Training runs are tracked in MLflow, models are versioned in the MLflow Model Registry and S3, and every change to the serving code on `main` is tested, deployed and smoke-tested by GitHub Actions.

> **How it was built.** A first pass got every piece working end to end. A second pass, now complete, rebuilt each piece in eight stages of small pull requests; [docs/roadmap.md](docs/roadmap.md) describes what each stage set out to do. All pipeline code lives in the tested `fraud_detection` package under `src/fraud_detection/`.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,train,notebook]" -c constraints.txt  # same library versions as the Lambda
python -m pytest                             # run the tests
python -m ruff check .                       # lint: catch bugs and style problems
python -m fraud_detection.data               # load a sample of data/raw/ and print a summary
python -m fraud_detection.prepare --nrows 100000  # time split + fitted pipeline -> data/prepared/
python -m fraud_detection.training --model logreg   # baseline, logged to MLflow
python -m fraud_detection.training --model xgboost
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db  # compare runs at http://localhost:5000
python -m fraud_detection.registry register --run-id latest    # newest run -> new version (challenger)
python -m fraud_detection.registry promote --version 1         # make version 1 the champion
python -m fraud_detection.registry export --upload             # model + MODEL_CARD.md -> S3 by version
python -m jupyter lab notebooks/01_eda.ipynb # exploratory analysis
```

Settings such as the data source and bucket name live in `src/fraud_detection/config.py` and can be overridden with `FRAUD_*` environment variables, for example `FRAUD_DATA_SOURCE=s3`.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline: on your machine"]
        RAW[("data/raw or S3<br/>IEEE-CIS CSVs")] --> PREP["prepare<br/>time split, fitted pipeline"]
        PREP --> PD[("data/prepared<br/>train / validation / test")]
        PD --> TRAIN["training<br/>logreg, XGBoost"]
        TRAIN --> MLF[("MLflow<br/>runs + scorer model")]
        MLF --> REG["registry<br/>versions, champion"]
        REG --> S3M[("S3 models/fraud-detector/vN<br/>+ champion.json")]
    end

    subgraph Online["Online: real-time scoring"]
        SIM["replay<br/>real held-out transactions"] --> KIN["Kinesis<br/>fraud-transactions"]
        KIN --> LAM["Lambda (container)<br/>fraud-scoring"]
        S3M -. "champion re-checked every 5 min" .-> LAM
        LAM --> DDB[("DynamoDB<br/>fraud-predictions")]
        LAM -- "probability ≥ model threshold" --> SNS["SNS<br/>email alert"]
        LAM --> LOG[("S3 monitoring/inference<br/>inputs + scores")]
        SIM -. "true labels, later" .-> LBL[("S3 monitoring/labels")]
    end

    subgraph Monitor["Monitoring"]
        LOG --> DRIFT["daily job: drift + performance<br/>PSI, KS, live recall"]
        LBL --> DRIFT
        DRIFT --> CW["CloudWatch<br/>metrics + alarms"]
        DRIFT --> REP[("S3 monitoring reports")]
        LOG --> DASH["Streamlit dashboard"]
        REP --> DASH
        CW --> DASH
    end

    subgraph CICD["CI/CD"]
        PR["pull request"] --> CI["CI: lint, tests, image build"]
        MAIN["merge to main"] --> CD["Deploy: tests, image tagged by commit,<br/>smoke test, auto-rollback"]
        CD --> LAM
    end
```

## Tech Stack

| Area | Tools |
|---|---|
| Data storage | Amazon S3, Parquet |
| Data processing | pandas, NumPy, scikit-learn Pipelines |
| Models | XGBoost, logistic regression (scikit-learn) |
| Experiment tracking and registry | MLflow (local SQLite backend), Model Registry with aliases |
| Streaming and serving | Amazon Kinesis, AWS Lambda (container image), Amazon ECR, Docker |
| Storage of predictions | Amazon DynamoDB |
| Alerting and monitoring | Amazon SNS, Amazon CloudWatch |
| Dashboard | Streamlit, Plotly |
| Quality and CI/CD | pytest, ruff, GitHub Actions |

All AWS resources live in `us-east-2`.

## Project Structure

```
fraud-detection-mlops/
├── .github/workflows/
│   ├── ci.yml                  # every PR: lint, tests, build the scoring image
│   ├── deploy.yml              # main: test, build, deploy, smoke test, roll back on failure
│   └── drift.yml               # daily: drift and live performance, CloudWatch metrics
├── src/fraud_detection/        # the pipeline, as a tested package
│   ├── config.py               # settings, overridable with FRAUD_* env vars
│   ├── data.py                 # load raw CSVs from data/raw or S3
│   ├── features.py             # stateless features (amount, hour, identity, missing counts)
│   ├── split.py                # time-based train / validation / test split
│   ├── preprocessing.py        # fitted pipeline: card stats, encoding, imputing, scaling
│   ├── prepare.py              # CLI: raw -> data/prepared + preprocessor
│   ├── evaluate.py             # PR-AUC, ROC-AUC, cost, best threshold
│   ├── training.py             # CLI: train one model, log to MLflow
│   ├── scorer.py               # FraudScorer: pipeline + model + threshold
│   ├── registry.py             # CLI: register, promote, export with model card
│   ├── serving.py              # Lambda handler, with inference log
│   ├── replay.py               # CLI: send real held-out transactions to Kinesis
│   ├── monitoring.py           # CLI: reference profile and drift report (PSI, KS)
│   ├── performance.py          # live recall, precision, PR-AUC on delayed labels
│   ├── compare.py              # CLI: champion vs challenger on labeled live traffic
│   └── dashboard_data.py       # what the dashboard reads, testable without a browser
├── dashboard/app.py            # Streamlit model health dashboard (reads S3 + CloudWatch)
├── docker/scoring.Dockerfile   # Lambda image
├── infra/terraform/            # every AWS resource, as code
├── notebooks/01_eda.ipynb      # exploratory analysis
├── docs/roadmap.md             # how the project was built, stage by stage
├── docs/retraining.md          # when and how to retrain, compare and promote
├── pyproject.toml              # package definition and dependencies
└── tests/                      # pytest suite
```

## How It Works

### 1. Data and features (`data.py`, `features.py`, `split.py`, `preprocessing.py`, `prepare.py`)

The raw data is the IEEE-CIS fraud dataset (`train_transaction.csv` and `train_identity.csv`), read from `data/raw/` or `s3://fraud-detection-mlops-rd/data/raw/` and left-joined on `TransactionID`. `python -m fraud_detection.prepare`:

1. Splits by time: the oldest 70% of transactions for training, the next 15% for validation, the newest 15% for a final test.
2. Fits one scikit-learn pipeline **on the training rows only**: stateless features (log amount, cents, hour as sin/cos, has-identity flag, missing-value counts), per-card amount statistics (smoothed for rare cards), rare categories grouped, missing numbers filled with the training median, numbers scaled.
3. Writes `train/validation/test.parquet`, `preprocessor.joblib` and `metadata.json` to `data/prepared/` (and `s3://…/data/prepared/` with `--upload`).

### 2. Training and evaluation (`evaluate.py`, `training.py`)

`python -m fraud_detection.training --model {logreg,xgboost} --imbalance {none,class_weight,smote}` trains one model, scores validation with PR-AUC and ROC-AUC, and picks the alert threshold with the lowest total cost (a missed fraud costs 100, a false alarm 5, as placeholders). `--final` also scores the test set with that threshold. Each run is logged to MLflow with its settings, metrics, git commits and a `fraud_scorer` model that bundles the pipeline, the model and the threshold.

### 3. Model registry (`scorer.py`, `registry.py`)

`register` turns a run into a numbered version of `fraud-detector` (labelled challenger), `promote` moves the champion label, and `export --upload` writes the champion and a generated `MODEL_CARD.md` to `s3://…/models/fraud-detector/vN/` plus a `champion.json` pointer.

### 4. Real-time scoring (`serving.py`, `docker/scoring.Dockerfile`)

The `fraud-scoring` Lambda is triggered by Kinesis. It reads `champion.json`, loads that version's scorer (re-checking the pointer every 5 minutes, so a new champion needs no redeploy), scores each batch with the same pipeline used offline, writes `TransactionID`, `fraud_probability`, `is_fraud`, `threshold_used`, `timestamp` and `model_version` to DynamoDB, and sends an SNS alert for transactions at or above the model's threshold. Each batch's inputs and scores are also saved to `s3://…/monitoring/inference/date=YYYY-MM-DD/` (the inference log), which drift and performance monitoring read. A failure to write the log is logged and never blocks scoring.

Lambda environment variables: `BUCKET_NAME`, `MODEL_POINTER_KEY` (default `models/fraud-detector/champion.json`), `POINTER_TTL_SECONDS` (default 300), `DYNAMODB_TABLE`, `SNS_TOPIC_ARN`, `INFERENCE_LOG_PREFIX` (default `monitoring/inference`; empty turns the log off). Terraform sets them.

`python -m fraud_detection.replay` sends real transactions from the validation or test period (never seen in training) to Kinesis in time order, without their labels. The labels go to `s3://…/monitoring/labels/` instead, standing in for fraud reports that arrive weeks after the transaction.

### 5. CI/CD (`.github/workflows/`)

- **CI** runs on every pull request: ruff, pytest, and a build and smoke test of the scoring image.
- **Deploy** runs when serving code changes on `main`: tests, a check that a champion exists in S3, an image build tagged with the commit SHA, the Lambda update, and a smoke-test invocation. If the smoke test fails, the previous image is put back automatically.
- **Rollback by hand:** Actions → *Deploy scoring Lambda* → *Run workflow*, with an earlier commit SHA as `image_tag`.

**Library versions:** `constraints.txt` pins the exact versions of scikit-learn, XGBoost, NumPy, pandas and joblib. The scoring image, CI and your training environment all install with it, because a pickled model is only guaranteed to behave the same with the versions it was saved with. CI fails if the image drifts from it, and the Lambda logs a warning if a model was saved with other versions.

The workflow logs in to AWS with GitHub OIDC: no AWS keys are stored in GitHub. It assumes the `fraud-github-deploy` role (created by Terraform, see `infra/terraform/github_oidc.tf`), whose ARN is the `AWS_DEPLOY_ROLE_ARN` repository variable. The workflows hard-code no resource names either: region, bucket, ECR repository and Lambda name are repository variables too, and `terraform output github_variables` prints every value to paste.

### 6. Monitoring and dashboard

`python -m fraud_detection.monitoring profile` describes the training data for a short list of features (deciles, category shares, missing shares) and the champion's score distribution on the validation period, and saves it to `s3://…/monitoring/reference/vN/profile.json`. Run it once per champion.

`python -m fraud_detection.monitoring drift --days 1` reads the inference log, compares it with that profile and prints a report: PSI per feature (below 0.1 stable, 0.1–0.25 worth a look, above 0.25 a real shift), the KS statistic for numeric features, the score distribution, and the live vs validation alert rate. The report is saved to `s3://…/monitoring/drift/`.

Every day at 06:30 UTC, `.github/workflows/drift.yml` runs the drift check on the previous UTC day and sends `LiveRows`, `ScorePSI`, `MaxFeaturePSI` and `AlertRate` to CloudWatch (namespace `FraudDetection`). Two alarms watch them: score PSI at or above 0.25, and an alert rate at or above 25%. They notify the `fraud-monitoring-alerts` SNS topic. The alarms watch the model's outputs rather than individual features, because inputs drift all the time without hurting the model; the report explains *why* when an alarm fires.

`python -m fraud_detection.monitoring performance --days 30` joins the fraud labels that have arrived (`monitoring/labels/`) to the logged predictions and reports live recall, precision, PR-AUC and cost next to the champion's validation numbers, with 95% intervals, because live numbers rest on far fewer frauds. The daily job runs it too and publishes `LabeledRows`, plus `LiveRecall`, `LivePrecision` and `LivePRAUC` once at least 30 frauds have labels; an alarm fires if live recall drops below 0.6.

**Retraining** follows [docs/retraining.md](docs/retraining.md): prepare with more recent months in training (`--validation-fraction 0.05`), train and register a challenger, then `python -m fraud_detection.compare` rescores the same labeled live transactions with both models and gives a recommendation backed by a paired bootstrap. A person promotes; `export --upload` switches the Lambda within 5 minutes.

**The dashboard** (`dashboard/app.py`, `python -m pip install -e ".[dashboard]"`, then `python -m streamlit run dashboard/app.py`) puts it all on one page: which model is live, the three alarms, daily traffic and alert rate, the score distribution and latest alerts, score and feature drift, live recall with its interval against validation, and the latest retraining comparison. It only reads what the pipeline already saved (the inference log, the reports in `monitoring/` and `champion.json`) plus the alarm states, so it computes nothing new and cannot disagree with the daily job. The loading code is in `fraud_detection/dashboard_data.py`, tested without a browser.

## Setup

### Prerequisites

- Python 3.10 to 3.12 (the Lambda image uses 3.12)
- An AWS account with the CLI configured (`aws configure`) for `us-east-2`
- The IEEE-CIS fraud dataset CSVs in `data/raw/` (or in S3)

### AWS resources

All AWS resources (S3 bucket, Kinesis stream, DynamoDB table, SNS topic, ECR repository, Lambda function and its role) are defined with Terraform in [`infra/terraform/`](infra/terraform/README.md). With [Terraform](https://developer.hashicorp.com/terraform/install) installed and the AWS CLI configured:

```bash
cd infra/terraform
terraform init
terraform plan    # preview
terraform apply   # create or update
```

The only manual step is subscribing your email address to the SNS alerts topic.

### End to end

```bash
python -m fraud_detection.prepare
python -m fraud_detection.training --model xgboost --final
python -m fraud_detection.registry register --run-id latest
python -m fraud_detection.registry promote --version 1
python -m fraud_detection.registry export --upload
# merge serving changes to main (or run the Deploy workflow), then:
python -m fraud_detection.replay --n 500
python -m pip install -e ".[dashboard]"
python -m streamlit run dashboard/app.py
```

## Results

Validation set (days 120–152, 88,581 transactions, 3.43% fraud), full data, one run each with seed 42. The alert threshold is chosen for the lowest cost at 1 missed fraud = 20 false alarms. The first-pass numbers came from a random split with leakage, so they are not comparable.

| Model | Imbalance handling | PR-AUC | ROC-AUC | Precision | Recall | Alert rate | Cost (never alerting: 304,200) |
|---|---|---|---|---|---|---|---|
| Logistic regression | class weights | 0.405 | 0.849 | 0.169 | 0.663 | 13.4% | 152,055 |
| **XGBoost** | **none** | **0.607** | **0.925** | 0.232 | **0.777** | 11.5% | **107,035** |
| XGBoost | class weights | 0.563 | 0.918 | 0.199 | 0.774 | 13.3% | 116,210 |
| XGBoost | SMOTE | 0.593 | 0.917 | 0.239 | 0.757 | 10.9% | 110,440 |

A model that guesses at random scores a PR-AUC equal to the fraud rate, 0.034.

**Test set (scored once, for the chosen model).** XGBoost with no rebalancing, registered as `fraud-detector` v1, on the newest 15% of transactions (days 152–182): PR-AUC **0.543**, ROC-AUC 0.905, precision 0.206, recall 0.764, cost 118,180 against 308,300 for never alerting. The drop from validation (0.607) is most likely time drift: the test month is furthest from the training period, which is what the daily drift and performance monitoring is for.

**Takeaways.** XGBoost beats the logistic regression floor by a wide margin (+0.20 PR-AUC). Rebalancing did not help: with the threshold tuned for cost afterwards, class weights and SMOTE mainly shift scores upward (thresholds 0.32 and 0.05 vs 0.03) without ranking fraud better. The gaps between the XGBoost variants are small enough that they could be run-to-run noise. The logistic regression row was run before it got its own scaler (it hit its iteration limit), so it may improve slightly on a rerun.

## Known Limitations and Next Steps

- Card statistics are frozen at training time; a feature store with live per-card history would keep them current.
- Labels come from replay, so they arrive instantly; real fraud labels arrive over weeks, and a real system would wait for them to settle before trusting recall.
- Retraining is started by hand from the [runbook](docs/retraining.md), because it needs the raw data and the local MLflow store; a shared MLflow server and a cloud training job would let it run as a pipeline.

## License

See [LICENSE](LICENSE).
