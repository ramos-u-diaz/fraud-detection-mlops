# Stage 8c: who runs the daily drift check, and who gets told when it matters.

# --- the daily job's identity ---------------------------------------------------

# Same idea as the deploy role: only this repo's workflows on main can use it,
# with short-lived credentials. It can read what monitoring needs, write drift
# reports and send metrics, and nothing else.
resource "aws_iam_role" "github_monitor" {
  name = "${var.project}-github-monitor"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = {
          "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com"
          "token.actions.githubusercontent.com:sub" = "repo:${var.github_repository}:ref:refs/heads/main"
        }
      }
    }]
  })
}

resource "aws_iam_role_policy" "github_monitor" {
  name = "drift-check"
  role = aws_iam_role.github_monitor.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ListInferenceLog"
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.artifacts.arn
        Condition = {
          StringLike = { "s3:prefix" = ["monitoring/inference/*", "monitoring/labels/*"] }
        }
      },
      {
        Sid    = "ReadInferenceLogLabelsAndProfiles"
        Effect = "Allow"
        Action = "s3:GetObject"
        Resource = [
          "${aws_s3_bucket.artifacts.arn}/monitoring/inference/*",
          "${aws_s3_bucket.artifacts.arn}/monitoring/labels/*",
          "${aws_s3_bucket.artifacts.arn}/monitoring/reference/*",
        ]
      },
      {
        Sid    = "WriteReports"
        Effect = "Allow"
        Action = "s3:PutObject"
        Resource = [
          "${aws_s3_bucket.artifacts.arn}/monitoring/drift/*",
          "${aws_s3_bucket.artifacts.arn}/monitoring/performance/*",
        ]
      },
      {
        Sid      = "PublishDriftMetrics"
        Effect   = "Allow"
        Action   = "cloudwatch:PutMetricData"
        Resource = "*"
        Condition = {
          StringEquals = { "cloudwatch:namespace" = "FraudDetection" }
        }
      },
    ]
  })
}

# --- alarms ----------------------------------------------------------------------

# Alarms go to their own topic, separate from the per-transaction fraud alerts:
# a person might want one email a month about the model's health without
# getting one email per suspicious transaction.
resource "aws_sns_topic" "monitoring" {
  name = "${var.project}-monitoring-alerts"
}

locals {
  drift_metric_dimensions = { Model = "fraud-detector" }
}

# Alarm on what someone would act on: the model's scores shifting. Individual
# input features drift all the time without hurting the model (see the 8b
# report); they stay in the drift report as the explanation, not the alarm.
resource "aws_cloudwatch_metric_alarm" "score_drift" {
  alarm_name          = "${var.project}-score-drift"
  alarm_description   = "Live fraud scores no longer look like validation scores (PSI >= 0.25). Read the latest report under s3://${var.bucket_name}/monitoring/drift/."
  namespace           = "FraudDetection"
  metric_name         = "ScorePSI"
  dimensions          = local.drift_metric_dimensions
  statistic           = "Maximum"
  period              = 86400
  evaluation_periods  = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = 0.25
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.monitoring.arn]
  ok_actions          = [aws_sns_topic.monitoring.arn]
}

# The model flags far more transactions than it did on validation (about 11.5%).
# Too many alerts swamp the fraud team even if each one looks reasonable.
resource "aws_cloudwatch_metric_alarm" "alert_rate" {
  alarm_name          = "${var.project}-alert-rate"
  alarm_description   = "More than 25% of live transactions raised a fraud alert in a day (about 11.5% on validation)."
  namespace           = "FraudDetection"
  metric_name         = "AlertRate"
  dimensions          = local.drift_metric_dimensions
  statistic           = "Maximum"
  period              = 86400
  evaluation_periods  = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = 0.25
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.monitoring.arn]
  ok_actions          = [aws_sns_topic.monitoring.arn]
}

# Stage 8d: the check that matters most, once labels exist. Recall was about
# 0.78 on validation and 0.76 on the test month; below 0.6 the model misses
# noticeably more fraud. Only published when at least 30 frauds have labels.
resource "aws_cloudwatch_metric_alarm" "live_recall" {
  alarm_name          = "${var.project}-live-recall"
  alarm_description   = "Live recall on labeled transactions fell below 0.6 (about 0.78 on validation). Read the latest report under s3://${var.bucket_name}/monitoring/performance/."
  namespace           = "FraudDetection"
  metric_name         = "LiveRecall"
  dimensions          = local.drift_metric_dimensions
  statistic           = "Minimum"
  period              = 86400
  evaluation_periods  = 1
  comparison_operator = "LessThanThreshold"
  threshold           = 0.6
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.monitoring.arn]
  ok_actions          = [aws_sns_topic.monitoring.arn]
}

# --- email subscriptions (optional) -----------------------------------------------

# Set these in infra/terraform/terraform.tfvars, a file git ignores, so your
# address never lands in this public repo. Leave one empty to get no email.
# AWS emails a confirmation link the first time; nothing arrives until you click it.

resource "aws_sns_topic_subscription" "monitoring_email" {
  count     = var.monitoring_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.monitoring.arn
  protocol  = "email"
  endpoint  = var.monitoring_email
}

resource "aws_sns_topic_subscription" "fraud_alert_email" {
  count     = var.fraud_alert_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.fraud_alert_email
}
