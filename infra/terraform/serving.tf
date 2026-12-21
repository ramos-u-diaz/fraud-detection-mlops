# The scoring service: the image repository, the Lambda function, its logs and
# the IAM role that says what the Lambda is allowed to touch.

resource "aws_ecr_repository" "scoring" {
  name                 = "${var.project}-scoring"
  image_tag_mutability = "MUTABLE"

  # Free basic scan for known vulnerabilities in each pushed image.
  image_scanning_configuration {
    scan_on_push = true
  }
}

# Every deploy pushes a new ~1.5 GB image tagged with the commit. Keep the last
# 10 (plenty for rollbacks) so storage does not grow forever.
resource "aws_ecr_lifecycle_policy" "scoring" {
  repository = aws_ecr_repository.scoring.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep only the 10 most recent images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

resource "aws_iam_role" "lambda" {
  name = "${var.project}-scoring-lambda-role"

  # "Who may use this role": only the Lambda service.
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

# Least privilege: the Lambda gets exactly what serving.py does, on this
# project's resources only. Before stage 7b it had full DynamoDB and SNS access
# to every table and topic in the account (including other projects').
locals {
  lambda_managed_policies = toset([
    # Write its own logs to CloudWatch.
    "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
  ])

  # Built from the name instead of the resource, so the policy stays valid
  # while enable_streaming is false and the stream does not exist.
  inference_log_prefix = "monitoring/inference"

  kinesis_stream_arn = "arn:aws:kinesis:${var.aws_region}:${data.aws_caller_identity.current.account_id}:stream/${var.project}-transactions"
}

resource "aws_iam_role_policy_attachment" "lambda" {
  for_each = local.lambda_managed_policies

  role       = aws_iam_role.lambda.name
  policy_arn = each.value
}

resource "aws_iam_role_policy" "lambda_scoring" {
  name = "scoring-least-privilege"
  role = aws_iam_role.lambda.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadTransactionsFromKinesis"
        Effect   = "Allow"
        Action   = ["kinesis:GetRecords", "kinesis:GetShardIterator", "kinesis:DescribeStream", "kinesis:DescribeStreamSummary", "kinesis:ListShards"]
        Resource = local.kinesis_stream_arn
      },
      {
        Sid      = "ListKinesisStreams"
        Effect   = "Allow"
        Action   = "kinesis:ListStreams"
        Resource = "*"
      },
      {
        Sid      = "ReadChampionModel"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.artifacts.arn}/models/fraud-detector/*"
      },
      {
        # Stage 8: save each scored batch for monitoring. Write-only, and only
        # under this prefix: the Lambda still cannot change models or data.
        Sid      = "WriteInferenceLog"
        Effect   = "Allow"
        Action   = "s3:PutObject"
        Resource = "${aws_s3_bucket.artifacts.arn}/${local.inference_log_prefix}/*"
      },
      {
        Sid      = "WritePredictions"
        Effect   = "Allow"
        Action   = ["dynamodb:PutItem", "dynamodb:BatchWriteItem"]
        Resource = aws_dynamodb_table.predictions.arn
      },
      {
        Sid      = "SendFraudAlerts"
        Effect   = "Allow"
        Action   = "sns:Publish"
        Resource = aws_sns_topic.alerts.arn
      },
    ]
  })
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.project}-scoring"
  retention_in_days = var.log_retention_days
}

resource "aws_lambda_function" "scoring" {
  function_name = "${var.project}-scoring"
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  architectures = ["x86_64"]
  memory_size   = var.lambda_memory_mb
  timeout       = 300

  ephemeral_storage {
    size = 1024
  }

  # Only the settings serving.py actually reads. The threshold is not here on
  # purpose: it travels inside the model bundle, so it always matches the model.
  environment {
    variables = {
      BUCKET_NAME          = aws_s3_bucket.artifacts.bucket
      MODEL_POINTER_KEY    = "models/fraud-detector/champion.json"
      DYNAMODB_TABLE       = aws_dynamodb_table.predictions.name
      SNS_TOPIC_ARN        = aws_sns_topic.alerts.arn
      INFERENCE_LOG_PREFIX = local.inference_log_prefix
    }
  }

  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.lambda.name
  }

  # Split of responsibilities: Terraform owns the function's settings, the
  # deploy workflow owns which image (code) it runs. Without ignore_changes,
  # every `terraform apply` would roll the code back to whatever image is
  # written here.
  image_uri = "${aws_ecr_repository.scoring.repository_url}:bootstrap"

  lifecycle {
    ignore_changes = [image_uri]
  }

  depends_on = [aws_iam_role_policy_attachment.lambda, aws_iam_role_policy.lambda_scoring]
}
