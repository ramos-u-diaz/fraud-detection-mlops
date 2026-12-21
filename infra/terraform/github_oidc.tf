# Lets GitHub Actions log in to AWS without stored keys.
#
# Before: an AWS access key and secret sat in GitHub secrets. They never expire,
# and anyone who leaks them has those permissions until someone notices.
# After: each workflow run asks GitHub for a signed token that says "I am the
# deploy workflow of this repo, on the main branch". AWS checks the signature
# with GitHub (OIDC = OpenID Connect) and hands back credentials that expire
# after an hour and can only do what the deploy role below allows.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

resource "aws_iam_role" "github_deploy" {
  name = "${var.project}-github-deploy"

  # "Who may use this role": only workflows in this repository running on
  # main. A pull request from a fork, another branch or another repo gets a
  # token with a different "sub" and is refused.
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

# Exactly what .github/workflows/deploy.yml does, and nothing else.
resource "aws_iam_role_policy" "github_deploy" {
  name = "deploy-scoring-lambda"
  role = aws_iam_role.github_deploy.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "LogInToEcr"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
      },
      {
        Sid    = "PushAndPullScoringImages"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
          "ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
        ]
        Resource = aws_ecr_repository.scoring.arn
      },
      {
        Sid      = "CheckChampionExists"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${aws_s3_bucket.artifacts.arn}/models/fraud-detector/champion.json"
      },
      {
        Sid    = "DeployAndSmokeTestLambda"
        Effect = "Allow"
        Action = [
          "lambda:GetFunction", "lambda:GetFunctionConfiguration",
          "lambda:UpdateFunctionCode", "lambda:InvokeFunction",
        ]
        Resource = aws_lambda_function.scoring.arn
      },
    ]
  })
}
