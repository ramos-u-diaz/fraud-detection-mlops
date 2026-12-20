# Real-Time Fraud Detection System

An end-to-end MLOps project that trains fraud detection models on payment transactions and scores new transactions in real time on AWS. Transactions stream through Kinesis, a containerized Lambda scores each one with a TensorFlow model, results land in DynamoDB, high-risk transactions trigger an SNS alert, and a Streamlit dashboard shows what the pipeline is doing. Model experiments are tracked in MLflow, drift is monitored with CloudWatch, and every push to `main` rebuilds and redeploys the Lambda through GitHub Actions.

> **Second pass in progress.** The project is being rebuilt stage by stage, one pull request at a time. See [docs/roadmap.md](docs/roadmap.md) for the plan. New, tested code lives in the `fraud_detection` package under `src/fraud_detection/`.

## Quick start (second pass)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,train,notebook]"  # package, test tools, training libraries, Jupyter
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
    subgraph Offline["Offline: training"]
        RAW[("S3<br/>data/raw")] --> PRE["preprocess.py<br/>clean, encode, features, SMOTE"]
        PRE --> PROC[("S3<br/>data/processed<br/>train/val, scaler, encoders")]
        PROC --> TRAIN["train.py<br/>XGBoost, MLP, TabNet, Autoencoder"]
        TRAIN --> MLF[("MLflow<br/>runs and metrics")]
        MLF --> EXP["export_model.py<br/>best MLP"]
        EXP --> MODEL[("S3<br/>models/")]
    end

    subgraph Online["Online: real-time scoring"]
        SIM["simulate_transactions.py"] --> KIN["Kinesis<br/>fraud-transactions"]
        KIN --> LAM["Lambda (Docker)<br/>fraud-scoring"]
        MODEL -. loaded at cold start .-> LAM
        PROC -. scaler + encoders .-> LAM
        LAM --> DDB[("DynamoDB<br/>fraud-predictions")]
        LAM -- "probability ≥ threshold" --> SNS["SNS<br/>email alert"]
    end

    subgraph Monitor["Monitoring"]
        DDB --> DRIFT["drift_detector.py"]
        PROC --> DRIFT
        DRIFT --> CW["CloudWatch<br/>FraudDetection metrics"]
        DRIFT -- drift alert --> SNS
        DDB --> DASH["Streamlit dashboard"]
        CW --> DASH
    end

    subgraph CICD["CI/CD"]
        GH["push to main"] --> GHA["GitHub Actions"]
        GHA --> ECR["ECR image"]
        ECR --> LAM
    end
```

## Tech Stack

| Area | Tools |
|---|---|
| Data storage | Amazon S3 |
| Data processing | pandas, NumPy, scikit-learn (LabelEncoder, StandardScaler), imbalanced-learn (SMOTE) |
| Models | XGBoost, TensorFlow/Keras (MLP and autoencoder), PyTorch TabNet |
| Experiment tracking | MLflow (local SQLite backend) |
| Streaming and serving | Amazon Kinesis, AWS Lambda (container image), Amazon ECR, Docker |
| Storage of predictions | Amazon DynamoDB |
| Alerting and monitoring | Amazon SNS, Amazon CloudWatch |
| Dashboard | Streamlit, Plotly |
| CI/CD | GitHub Actions |

All AWS resources live in `us-east-2`.

## Project Structure

```
fraud-detection-mlops/
├── .github/workflows/deploy.yml     # CI/CD: build image, push to ECR, update Lambda
├── dashboard/app.py                 # Streamlit monitoring dashboard
├── notebooks/00_pipeline_runner.ipynb  # Runs the pipeline steps end to end
├── src/
│   ├── features/preprocess.py       # Phase 1: S3 data → cleaned, engineered, balanced data
│   ├── training/train.py            # Phase 2: train and compare four models in MLflow
│   ├── serving/
│   │   ├── export_model.py          # Phase 3: push best MLP from MLflow to S3
│   │   ├── lambda_function.py       # Phase 3: Kinesis-triggered scoring function
│   │   └── simulate_transactions.py # Phase 3: send test transactions to Kinesis
│   ├── monitoring/drift_detector.py # Phase 5: drift checks and CloudWatch metrics
│   └── fraud_detection/             # Second pass: the rebuilt, tested package
├── Dockerfile                       # Lambda container image
├── requirements_lambda.txt          # Dependencies baked into the Lambda image
├── docs/roadmap.md                  # Second pass: stage-by-stage plan
├── pyproject.toml                   # Package definition and dependencies
└── tests/                           # Unit tests (pytest)
```

## How It Works

### Phase 1: Data and preprocessing (`src/features/preprocess.py`)

The raw data is the IEEE-CIS fraud dataset (`train_transaction.csv` and `train_identity.csv`), stored in `s3://fraud-detection-mlops-rd/data/raw/`. The script:

1. Loads both files from S3 and left-joins them on `TransactionID`, so transactions without identity data are kept.
2. Fills missing numeric values with the median (robust to the outliers common in fraud data) and missing categoricals with `"Unknown"`.
3. Label-encodes categorical columns.
4. Engineers features: log amount, cents portion of the amount, hour of day and day of week from `TransactionDT`, night and weekend flags, and how far the amount is from that card's average.
5. Scales numeric features and makes a stratified 80/20 train/validation split, so both sets keep the real fraud rate.
6. Applies SMOTE to the training set only (to a 0.3 fraud-to-legit ratio), so the validation set still reflects reality.
7. Saves `train.csv`, `val.csv`, the fitted scaler and the encoders to `s3://.../data/processed/`. The Lambda reuses the same scaler and encoders at inference time.

### Phase 2: Training with MLflow (`src/training/train.py`)

Four models are trained on the processed data, each in its own MLflow run under the `fraud-detection` experiment, with parameters, metrics and the model artifact logged:

- **XGBoost** baseline with `scale_pos_weight` for class imbalance and early stopping.
- **MLP** (Keras): 256 → 128 → 64 dense layers with batch norm and dropout, class weights, early stopping on validation AUC.
- **TabNet** (PyTorch), an attention-based model built for tabular data.
- **Autoencoder** trained only on legitimate transactions; a high reconstruction error (above the 95th percentile) marks a transaction as anomalous.

Each model is scored on AUC-ROC, F1, precision and recall, and the script prints a comparison table and the best model by AUC-ROC. Epoch and tree counts are currently reduced (noted in the code with `# was ...`) to keep runs fast during development.

### Phase 3: Real-time scoring (`src/serving/`)

- `export_model.py` finds the best MLP run in MLflow by AUC-ROC and uploads it to `s3://.../models/`. The MLP was chosen for serving because it is lightweight to load in Lambda.
- `simulate_transactions.py` sends 20 synthetic transactions to the `fraud-transactions` Kinesis stream, about 20% of them built to look suspicious (large amounts, anonymous email domains, early-morning times).
- `lambda_function.py` is triggered by Kinesis. On a cold start it loads the SavedModel, scaler and encoders from S3 and keeps them in memory for later invocations. For each record it applies the same feature engineering as training, encodes and scales, scores the transaction, writes the result to the `fraud-predictions` DynamoDB table, and publishes an SNS alert when the probability is at or above `FRAUD_THRESHOLD` (default 0.5).

The Lambda is configured with environment variables: `BUCKET_NAME`, `MODEL_PREFIX`, `PROCESSED_PREFIX`, `DYNAMODB_TABLE`, `SNS_TOPIC_ARN` and `FRAUD_THRESHOLD`.

### Phase 4: CI/CD with GitHub Actions (`.github/workflows/deploy.yml`)

Every push to `main` that changes the Lambda's code (`src/serving/lambda_function.py`, `Dockerfile` or `requirements_lambda.txt`) builds the Lambda Docker image, pushes it to the `fraud-scoring` ECR repository, and updates the `fraud-scoring` Lambda to the new image. Other changes, such as docs, notebooks, tests and the `fraud_detection` package, do not trigger a deploy. The workflow can also be started by hand from the Actions tab. The workflow needs `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` repository secrets.

### Phase 5: Drift detection and monitoring (`src/monitoring/drift_detector.py`)

The validation set serves as the reference distribution. The script reads recent predictions from DynamoDB and compares the live fraud-flag rate against the reference fraud rate. A difference above 10 percentage points counts as drift and sends an SNS alert. It also publishes custom metrics to the `FraudDetection` CloudWatch namespace: `FraudFlagRate`, `TotalPredictions`, `AvgFraudProbability` and `FraudRateDrift`.

### Phase 6: Streamlit dashboard (`dashboard/app.py`)

A live dashboard that reads predictions from DynamoDB and metrics from CloudWatch (refreshing every 30 seconds). It shows headline metrics, the distribution of fraud probabilities, fraud vs legitimate counts, and a table of recent transactions.

## Setup

### Prerequisites

- Python 3.10 to 3.12 (the Lambda image uses 3.12)
- An AWS account with the CLI configured (`aws configure`) for `us-east-2`
- Docker (only needed to build the Lambda image locally)
- The IEEE-CIS fraud dataset CSVs

### 1. Clone and install

```bash
git clone https://github.com/ramos-u-diaz/fraud-detection-mlops.git
cd fraud-detection-mlops
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn imbalanced-learn boto3 xgboost tensorflow torch pytorch-tabnet mlflow streamlit plotly
```

### 2. Create the AWS resources

| Resource | Name used in code |
|---|---|
| S3 bucket | `fraud-detection-mlops-rd` |
| Kinesis stream | `fraud-transactions` |
| DynamoDB table (partition key `TransactionID`, string) | `fraud-predictions` |
| SNS topic with an email subscription | your choice, set its ARN in the Lambda env and `drift_detector.py` |
| ECR repository | `fraud-scoring` |
| Lambda function (container image, Kinesis trigger) | `fraud-scoring` |

Upload `train_transaction.csv` and `train_identity.csv` to `s3://fraud-detection-mlops-rd/data/raw/`.

### 3. Run the pipeline

```bash
python src/features/preprocess.py      # Phase 1
python src/training/train.py           # Phase 2
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare runs at http://localhost:5000
python src/serving/export_model.py     # Phase 3: export best MLP to S3
```

You can also run these steps from `notebooks/00_pipeline_runner.ipynb`.

### 4. Deploy and test scoring

Push to `main` to let GitHub Actions build and deploy the Lambda (or build and push the Docker image by hand). Then:

```bash
python src/serving/simulate_transactions.py   # send test transactions
python src/monitoring/drift_detector.py       # check drift, publish metrics
streamlit run dashboard/app.py                # open the dashboard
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

**Takeaways.** XGBoost beats the logistic regression floor by a wide margin (+0.20 PR-AUC). Rebalancing did not help: with the threshold tuned for cost afterwards, class weights and SMOTE mainly shift scores upward (thresholds 0.32 and 0.05 vs 0.03) without ranking fraud better. The gaps between the XGBoost variants are small enough that they could be run-to-run noise. The test set has not been scored yet; that happens once, for the chosen model, with `--final`. The logistic regression row was run before it got its own scaler (it hit its iteration limit), so it may improve slightly on a rerun.

## Known Limitations and Next Steps

- `amt_diff_from_card_avg` is set to 0 at inference time; a feature store with per-card history would make it real.
- The first-pass `preprocess.py` fits its scaler and card averages before a random train/validation split, which leaks validation information. The second-pass pipeline (`fraud_detection.prepare`) fixes this with a time-based split and a pipeline fitted on training rows only; `preprocess.py` stays until training moves over in stage 4.
- Drift detection currently checks the fraud-flag rate only; per-feature drift (for example PSI or KS tests) is a natural next step.
- Tests so far cover config and data loading only; feature engineering and the Lambda handler get tests in later stages.

## License

See [LICENSE](LICENSE).
