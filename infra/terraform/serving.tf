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

# These are the same AWS-managed policies the role has today, so this stage
# changes nothing about permissions. Several are far broader than needed
# (for example full DynamoDB and SNS access to every table and topic in the
# account); stage 7b replaces them with a policy scoped to this project only.
locals {
  lambda_managed_policies = toset([
    "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
    "arn:aws:iam::aws:policy/AmazonKinesisReadOnlyAccess",
    "arn:aws:iam::aws:policy/CloudWatchLogsFullAccess",
    "arn:aws:iam::aws:policy/AmazonSNSFullAccess",
    "arn:aws:iam::aws:policy/AmazonS3ReadOnlyAccess",
    "arn:aws:iam::aws:policy/AmazonDynamoDBFullAccess",
  ])
}

resource "aws_iam_role_policy_attachment" "lambda" {
  for_each = local.lambda_managed_policies

  role       = aws_iam_role.lambda.name
  policy_arn = each.value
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
      BUCKET_NAME       = aws_s3_bucket.artifacts.bucket
      MODEL_POINTER_KEY = "models/fraud-detector/champion.json"
      DYNAMODB_TABLE    = aws_dynamodb_table.predictions.name
      SNS_TOPIC_ARN     = aws_sns_topic.alerts.arn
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

  depends_on = [aws_iam_role_policy_attachment.lambda]
}
