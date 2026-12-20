# Where data, models and predictions live. These hold things we cannot get back
# if they are deleted, so they have extra protection against `terraform destroy`.

resource "aws_s3_bucket" "artifacts" {
  bucket = var.bucket_name

  lifecycle {
    prevent_destroy = true
  }
}

resource "aws_s3_bucket_public_access_block" "artifacts" {
  bucket                  = aws_s3_bucket.artifacts.id
  block_public_acls       = true
  ignore_public_acls      = true
  block_public_policy     = true
  restrict_public_buckets = true
}

# Versioning keeps the old copy when a file is overwritten or deleted. That is
# a safety net for champion.json, the models and the Terraform state itself.
resource "aws_s3_bucket_versioning" "artifacts" {
  bucket = aws_s3_bucket.artifacts.id

  versioning_configuration {
    status = "Enabled"
  }
}

# One row per scored transaction, written by the Lambda.
resource "aws_dynamodb_table" "predictions" {
  name         = "${var.project}-predictions"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "TransactionID"

  attribute {
    name = "TransactionID"
    type = "S"
  }

  deletion_protection_enabled = true

  lifecycle {
    prevent_destroy = true
  }
}
