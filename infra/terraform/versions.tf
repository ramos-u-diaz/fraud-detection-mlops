# Which Terraform and which AWS "provider" (the plugin that knows how to talk to
# AWS) this code needs, and where Terraform keeps its memory of what it built.

terraform {
  required_version = ">= 1.10"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  # The "state" file is Terraform's record of which real AWS resource matches
  # each block of code. It lives in S3 (not on your laptop, not in git) so it
  # survives a lost laptop and can later be shared with CI. use_lockfile stops
  # two `terraform apply` runs from editing it at the same time.
  backend "s3" {
    bucket       = "fraud-detection-mlops-rd"
    key          = "terraform/fraud-detection-mlops.tfstate"
    region       = "us-east-2"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.aws_region

  # Every resource this code manages gets these tags. The AWS account also holds
  # other projects (insurance pricing, a RAG pipeline), so the tags make it easy
  # to see in the console what belongs to this project and that Terraform owns it.
  default_tags {
    tags = {
      Project   = "fraud-detection-mlops"
      ManagedBy = "terraform"
    }
  }
}

data "aws_caller_identity" "current" {}
