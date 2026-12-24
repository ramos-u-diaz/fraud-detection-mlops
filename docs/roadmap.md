# Second pass: rebuilding the project step by step

**Status: complete.** All eight stages below are finished and merged.

The first pass got every piece working end to end: preprocessing, four models in
MLflow, a Kinesis → Lambda → DynamoDB scoring pipeline, CI/CD, drift checks and a
dashboard. The second pass went back to the start and rebuilt each piece the
way a production ML team would, in small pull requests, stage by stage.

Each stage had two learning goals: one on the **data science** side (is the model
honest and useful?) and one on the **ML engineering** side (can the system be
trusted, repeated and changed safely?).

The code lives in the `fraud_detection` package under `src/fraud_detection/`.
The original scripts kept working until the stage that replaced them.

| # | Stage | Data science goal | ML engineering goal |
|---|---|---|---|
| 1 | **Foundations and EDA** | Understand the data: class imbalance, missingness, how fraud changes over time, which fields carry signal. | Installable package (`pyproject.toml`), one config module instead of hard-coded names, data loading that works locally or from S3, first unit tests, deploys only when serving code changes. |
| 2 | **Features as tested code** | Turn EDA findings into features (amount, time, missing-value flags) and check each one is computable at scoring time. | Pure feature functions with unit tests; a CI workflow that runs lint and tests on every pull request. |
| 3 | **Honest validation** | Time-based train/validation/test split; fit scalers, encoders and card aggregates on training data only (fixes the leakage noted in the README). | One scikit-learn `Pipeline` saved as a single artifact, so training and serving apply exactly the same transformations. |
| 4 | **Baseline, metrics and thresholds** | Logistic regression and XGBoost baselines; PR-AUC alongside ROC-AUC; choose the alert threshold from the cost of a missed fraud vs a false alarm; class weights vs SMOTE. | Reproducible, config-driven training runs logged to MLflow with seeds, data version and git commit. Fill in the Results table. |
| 5 | **Model packaging and registry** | Model card: what the model is for, how it was evaluated, where it fails. | MLflow Model Registry with versions; model artifacts stored in S3 by version, not committed to git. |
| 6 | **Serving you can test** | Check that scores at serving time match offline scores for the same transactions. | Lambda handler rebuilt on the shared pipeline; handler tests with mocked AWS; images tagged by commit so a bad deploy can be rolled back; deploy only after tests pass. |
| 7 | **Infrastructure as code** | n/a | Define S3, Kinesis, DynamoDB, SNS, ECR and Lambda in code instead of console clicks; GitHub OIDC instead of long-lived AWS keys. |
| 8 | **Monitoring and retraining** | Per-feature drift (PSI, KS), performance once delayed fraud labels arrive, when drift should trigger retraining. | Scheduled drift job, CloudWatch alarms, a retraining workflow; dashboard updated to show model version and drift. |

The larger stages were split into more than one pull request. Stage 6 was split in two: **6a** built and tested the new handler and image without touching production; **6b** switched the deploy workflow to it, once a champion model had been exported to S3. Stage 7 was split the same way: **7a** described the existing resources in Terraform and adopted them without recreating anything; **7b** replaced the stored AWS keys in GitHub with OIDC and narrowed the Lambda's permissions. Stage 8 had six parts: **8a** logged what the live model sees and replayed real held-out transactions (labels arrive separately); **8b** measured drift (PSI, KS) against a reference profile; **8c** ran the checks on a schedule with CloudWatch metrics and an alarm; **8d** tracked performance on delayed labels; **8e** added the [retraining runbook](retraining.md) and a champion vs challenger comparison; **8f** rebuilt the dashboard on the saved monitoring reports.

The first-pass scripts (`preprocess.py`, `train.py`, `export_model.py`, `lambda_function.py` and the TensorFlow `Dockerfile`) were removed in stage 6b, when the Lambda switched to the second-pass pipeline and model.
