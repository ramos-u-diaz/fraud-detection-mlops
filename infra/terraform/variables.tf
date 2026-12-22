variable "aws_region" {
  description = "AWS region for every resource."
  type        = string
  default     = "us-east-2"
}

variable "bucket_name" {
  description = "S3 bucket for data, models and the Terraform state."
  type        = string
  default     = "fraud-detection-mlops-rd"
}

variable "project" {
  description = "Short name used in resource names."
  type        = string
  default     = "fraud"
}

variable "enable_streaming" {
  description = <<-EOT
    Create the Kinesis stream and connect it to the Lambda. The stream is the
    only piece that costs money while idle (about $0.015 an hour), so set this
    to false when you are not using it:
      terraform apply -var enable_streaming=false
  EOT
  type        = bool
  default     = true
}

variable "lambda_memory_mb" {
  description = "Lambda memory. More memory also means more CPU, so faster cold starts."
  type        = number
  default     = 1024
}

variable "log_retention_days" {
  description = "How long CloudWatch keeps the Lambda's logs."
  type        = number
  default     = 30
}

variable "github_repository" {
  description = "The GitHub repository (owner/name) whose deploy workflow may use the deploy role."
  type        = string
  default     = "ramos-u-diaz/fraud-detection-mlops"
}

variable "monitoring_email" {
  description = "Email for model-health alarms (drift, alert rate). Empty = no email. Set it in terraform.tfvars."
  type        = string
  default     = ""
  sensitive   = true
}

variable "fraud_alert_email" {
  description = "Email for every individual fraud alert (can be many a day). Empty = no email."
  type        = string
  default     = ""
  sensitive   = true
}
