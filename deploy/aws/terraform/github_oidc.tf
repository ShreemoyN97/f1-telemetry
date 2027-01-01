# GitHub Actions signs in to AWS with short-lived OIDC tokens: no access keys anywhere.
# https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-aws

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

data "aws_iam_policy_document" "deploy_trust" {
  statement {
    actions = ["sts:AssumeRoleWithWebIdentity"]
    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }
    # Only this repository's "demo" environment can assume the role.
    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values   = ["repo:${var.github_owner}/${var.github_repo}:environment:demo"]
    }
  }
}

resource "aws_iam_role" "deploy" {
  name                 = "f1-telemetry-github-deploy"
  assume_role_policy   = data.aws_iam_policy_document.deploy_trust.json
  max_session_duration = 3600
}

# Least privilege: the role may only manage this project's own resources and state.
data "aws_iam_policy_document" "deploy" {
  statement {
    sid     = "ProjectBuckets"
    actions = ["s3:*"]
    resources = [
      aws_s3_bucket.raw.arn, "${aws_s3_bucket.raw.arn}/*",
      "arn:aws:s3:::f1-telemetry-tfstate-*", "arn:aws:s3:::f1-telemetry-tfstate-*/*",
    ]
  }
  statement {
    sid       = "SessionCatalog"
    actions   = ["dynamodb:*"]
    resources = [aws_dynamodb_table.sessions.arn]
  }
  statement {
    sid       = "ReadOwnSetup"
    actions   = ["iam:Get*", "iam:List*", "budgets:ViewBudget", "budgets:ListTagsForResource"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "deploy" {
  name   = "f1-telemetry-deploy"
  role   = aws_iam_role.deploy.id
  policy = data.aws_iam_policy_document.deploy.json
}
