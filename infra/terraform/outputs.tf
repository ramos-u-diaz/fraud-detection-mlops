output "lambda_function_name" {
  value = aws_lambda_function.scoring.function_name
}

output "ecr_repository_url" {
  value = aws_ecr_repository.scoring.repository_url
}

output "kinesis_stream_name" {
  value = var.enable_streaming ? aws_kinesis_stream.transactions[0].name : "(streaming disabled)"
}

output "dynamodb_table_name" {
  value = aws_dynamodb_table.predictions.name
}

output "sns_topic_arn" {
  value = aws_sns_topic.alerts.arn
}

output "github_deploy_role_arn" {
  description = "Paste into GitHub: Settings > Secrets and variables > Actions > Variables > AWS_DEPLOY_ROLE_ARN"
  value       = aws_iam_role.github_deploy.arn
}

output "github_monitor_role_arn" {
  description = "Paste into GitHub: Settings > Secrets and variables > Actions > Variables > AWS_MONITOR_ROLE_ARN"
  value       = aws_iam_role.github_monitor.arn
}
