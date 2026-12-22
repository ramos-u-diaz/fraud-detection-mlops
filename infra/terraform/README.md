# Infrastructure as code (Terraform)

Every AWS resource the live system uses is described here as code. You change
infrastructure the same way you change Python: edit a file, open a pull
request, merge, then apply.

| File | What it defines |
|---|---|
| `versions.tf` | Terraform and AWS provider versions, where the state is stored, default tags |
| `variables.tf` | Settings you can change, such as `enable_streaming` and Lambda memory |
| `storage.tf` | S3 bucket (data, models, state) and the DynamoDB predictions table |
| `streaming.tf` | Kinesis stream and its connection to the Lambda |
| `serving.tf` | ECR repository, Lambda function, its IAM role and its log group |
| `alerts.tf` | SNS alerts topic |
| `github_oidc.tf` | Lets the deploy workflow log in to AWS without stored keys |
| `monitoring.tf` | The daily drift job's role, CloudWatch alarms, and optional email subscriptions |
| `imports.tf` | Adopts the resources that were first created by hand |
| `outputs.tf` | Names printed after an apply |

## The three commands

```
terraform init      # once per machine: download the AWS plugin, connect to the state in S3
terraform plan      # preview: what would change, without changing anything
terraform apply     # show the same preview again, then make the changes after you type "yes"
```

Read the plan before every apply. It lists each resource with a symbol:
`+` create, `~` change in place, `-` destroy, `-/+` destroy and recreate.
Anything with `-` deserves a second look.

## Who owns what

- **Terraform** owns the resources and their settings (memory, env vars, permissions).
- **The deploy workflow** owns which image the Lambda runs. Terraform ignores the
  image on purpose, so an apply never rolls back deployed code.
- **The model registry** owns which model is champion (`champion.json` in S3).
  Terraform never touches the files inside the bucket.

## Saving money

The Kinesis stream is the only piece that costs money while idle. To remove the
stream and its Lambda trigger, and later bring them back:

```
terraform apply -var enable_streaming=false
terraform apply
```

## Email alerts (optional)

Your email address must not go in this public repo, so it lives in
`infra/terraform/terraform.tfvars`, which git ignores. Create that file with
either or both lines, then `terraform apply`:

```
monitoring_email  = "you@example.com"   # model-health alarms: rare
fraud_alert_email = "you@example.com"   # every fraud alert: can be many a day
```

AWS emails a confirmation link first. Delete a line (or the file) and apply
again to stop the emails.

## Not managed here

- The AWS user you run Terraform with, and its permissions.

## Permissions at a glance

| Identity | Can do |
|---|---|
| Lambda role (`fraud-scoring-lambda-role`) | Read this stream, read models under `models/fraud-detector/`, write to this table, publish to this topic, write its logs |
| GitHub deploy role (`fraud-github-deploy`) | Push to this ECR repo, read `champion.json`, update and invoke this Lambda. Only usable by this repo's workflows on `main` |
| GitHub monitor role (`fraud-github-monitor`) | Read the inference log and reference profiles, write drift reports, send `FraudDetection` metrics. Only usable by this repo's workflows on `main` |
