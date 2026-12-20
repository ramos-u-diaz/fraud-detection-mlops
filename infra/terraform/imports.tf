# These resources were first created by hand in the AWS console and CLI.
# An import block tells Terraform "this already exists; adopt it instead of
# creating a new one". After the first successful `terraform apply` they are
# no-ops, and they stay here as a record of where each resource came from.
#
# The Kinesis stream and its event source mapping are not imported: the stream
# was deleted to save money, so Terraform creates both fresh.

import {
  to = aws_s3_bucket.artifacts
  id = "fraud-detection-mlops-rd"
}

import {
  to = aws_s3_bucket_public_access_block.artifacts
  id = "fraud-detection-mlops-rd"
}

import {
  to = aws_dynamodb_table.predictions
  id = "fraud-predictions"
}

import {
  to = aws_sns_topic.alerts
  id = "arn:aws:sns:${var.aws_region}:${data.aws_caller_identity.current.account_id}:fraud-alerts"
}

import {
  to = aws_ecr_repository.scoring
  id = "fraud-scoring"
}

import {
  to = aws_iam_role.lambda
  id = "fraud-scoring-lambda-role"
}

import {
  for_each = local.lambda_managed_policies
  to       = aws_iam_role_policy_attachment.lambda[each.value]
  id       = "fraud-scoring-lambda-role/${each.value}"
}

import {
  to = aws_cloudwatch_log_group.lambda
  id = "/aws/lambda/fraud-scoring"
}

import {
  to = aws_lambda_function.scoring
  id = "fraud-scoring"
}
