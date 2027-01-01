# The chat agent for the hosted dashboard: the same agent as `f1t-chat` (Amazon Ergo on
# Bedrock, the project's models as tools), run by Lambda from a container image, behind an
# HTTP API that only answers people signed in through Cognito.
#
# Sign-in: a Cognito user pool with no self-sign-up. The owner adds each user in the
# console (Cognito > User pools > f1-telemetry-dashboard > Users), so no password or email
# sits in this repo or the Terraform state.
#
# Cost guards: sign-in required, the API throttled to 2 requests a second (bursts of 5), a
# 60 s time limit, and the function may call Ergo and nothing else. (No reserved
# concurrency: this account's Lambda limit of 10 leaves none to reserve.)
#
# Apply in two steps, because Lambda needs the image to exist:
#   1. terraform apply ... -target=aws_ecr_repository.agent      then `make agent-push`
#   2. terraform apply ... -target=<every other resource here> -var agent_image_tag=<tag>

variable "agent_image_tag" {
  description = "Tag of the chat agent image in the f1-telemetry-agent repository."
  type        = string
  default     = ""
}

locals {
  dashboard_url = "https://main.${aws_amplify_app.dashboard.default_domain}"
  ergo_profile  = "us.amazon.ergo-1.0"
}

resource "aws_ecr_repository" "agent" {
  name                 = "f1-telemetry-agent"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "agent" {
  repository = aws_ecr_repository.agent.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the last 5 images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 5
      }
      action = { type = "expire" }
    }]
  })
}

# ---- the function ---------------------------------------------------------------------

data "aws_iam_policy_document" "agent_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "agent" {
  name               = "f1-telemetry-agent"
  assume_role_policy = data.aws_iam_policy_document.agent_assume.json
}

data "aws_iam_policy_document" "agent" {
  statement {
    sid     = "CallErgoOnly"
    actions = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
    resources = [
      "arn:aws:bedrock:${var.region}:${data.aws_caller_identity.current.account_id}:inference-profile/${local.ergo_profile}",
      "arn:aws:bedrock:*::foundation-model/amazon.ergo-1.0",
    ]
  }
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.agent.arn}:*"]
  }
}

resource "aws_iam_role_policy" "agent" {
  name   = "agent"
  role   = aws_iam_role.agent.id
  policy = data.aws_iam_policy_document.agent.json
}

resource "aws_cloudwatch_log_group" "agent" {
  name              = "/aws/lambda/f1-telemetry-agent"
  retention_in_days = 14
}

resource "aws_lambda_function" "agent" {
  function_name = "f1-telemetry-agent"
  role          = aws_iam_role.agent.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.agent.repository_url}:${var.agent_image_tag}"
  architectures = ["arm64"]
  memory_size   = 1024
  timeout       = 60
  environment {
    variables = {
      F1T_CHAT_MODEL = local.ergo_profile
    }
  }
  depends_on = [aws_cloudwatch_log_group.agent, aws_iam_role_policy.agent]
}

# ---- sign-in --------------------------------------------------------------------------

resource "aws_cognito_user_pool" "dashboard" {
  name                     = "f1-telemetry-dashboard"
  deletion_protection      = "ACTIVE"
  auto_verified_attributes = ["email"]
  username_attributes      = ["email"]

  admin_create_user_config {
    allow_admin_create_user_only = true
  }
  password_policy {
    minimum_length    = 12
    require_lowercase = true
    require_uppercase = true
    require_numbers   = true
    require_symbols   = false
  }
  account_recovery_setting {
    recovery_mechanism {
      name     = "verified_email"
      priority = 1
    }
  }
}

resource "aws_cognito_user_pool_domain" "dashboard" {
  domain       = "f1-telemetry-${data.aws_caller_identity.current.account_id}"
  user_pool_id = aws_cognito_user_pool.dashboard.id
}

# Cognito's sign-in page, in the dashboard's colours
resource "aws_cognito_user_pool_ui_customization" "dashboard" {
  user_pool_id = aws_cognito_user_pool_domain.dashboard.user_pool_id
  css          = <<-CSS
    .background-customizable { background-color: #0f1115; }
    .banner-customizable { background-color: #171a21; padding: 18px 0; }
    .label-customizable { color: #e8eaf0; font-weight: 500; }
    .textDescription-customizable { color: #8a92a3; }
    .idpDescription-customizable { color: #8a92a3; }
    .legalText-customizable { color: #8a92a3; }
    .inputField-customizable { background-color: #171a21; color: #e8eaf0; border: 1px solid #272c36; border-radius: 6px; }
    .inputField-customizable:focus { border-color: #e10600; }
    .submitButton-customizable { background-color: #e10600; border-color: #e10600; border-radius: 6px; font-weight: 600; }
    .submitButton-customizable:hover { background-color: #b80500; border-color: #b80500; }
    .redirect-customizable { color: #e8eaf0; }
    .errorMessage-customizable { background-color: #2a1416; border: 1px solid #e10600; color: #e8eaf0; }
    .passwordCheck-valid-customizable { color: #2fbf71; }
    .passwordCheck-notValid-customizable { color: #f0a030; }
  CSS
}

resource "aws_cognito_user_pool_client" "dashboard" {
  name                                 = "dashboard"
  user_pool_id                         = aws_cognito_user_pool.dashboard.id
  generate_secret                      = false # a browser page: code flow with PKCE
  allowed_oauth_flows_user_pool_client = true
  allowed_oauth_flows                  = ["code"]
  allowed_oauth_scopes                 = ["openid", "email"]
  supported_identity_providers         = ["COGNITO"]
  callback_urls                        = ["${local.dashboard_url}/"]
  logout_urls                          = ["${local.dashboard_url}/"]
  explicit_auth_flows                  = ["ALLOW_REFRESH_TOKEN_AUTH"]
  prevent_user_existence_errors        = "ENABLED"
  id_token_validity                    = 1
  access_token_validity                = 1
  refresh_token_validity               = 7
  token_validity_units {
    id_token      = "hours"
    access_token  = "hours"
    refresh_token = "days"
  }
}

# ---- the API --------------------------------------------------------------------------

resource "aws_apigatewayv2_api" "agent" {
  name          = "f1-telemetry-agent"
  protocol_type = "HTTP"
  cors_configuration {
    allow_origins = [local.dashboard_url]
    allow_methods = ["GET", "POST", "OPTIONS"]
    allow_headers = ["authorization", "content-type"]
    max_age       = 3600
  }
}

resource "aws_apigatewayv2_authorizer" "agent" {
  api_id           = aws_apigatewayv2_api.agent.id
  name             = "cognito"
  authorizer_type  = "JWT"
  identity_sources = ["$request.header.Authorization"]
  jwt_configuration {
    audience = [aws_cognito_user_pool_client.dashboard.id]
    issuer   = "https://cognito-idp.${var.region}.amazonaws.com/${aws_cognito_user_pool.dashboard.id}"
  }
}

resource "aws_apigatewayv2_integration" "agent" {
  api_id                 = aws_apigatewayv2_api.agent.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.agent.invoke_arn
  payload_format_version = "2.0"
  timeout_milliseconds   = 30000
}

resource "aws_apigatewayv2_route" "chat" {
  api_id             = aws_apigatewayv2_api.agent.id
  route_key          = "POST /chat"
  target             = "integrations/${aws_apigatewayv2_integration.agent.id}"
  authorization_type = "JWT"
  authorizer_id      = aws_apigatewayv2_authorizer.agent.id
}

# the race data the page plays, from the agent's image: only for signed-in users
resource "aws_apigatewayv2_route" "data" {
  api_id             = aws_apigatewayv2_api.agent.id
  route_key          = "GET /data/{proxy+}"
  target             = "integrations/${aws_apigatewayv2_integration.agent.id}"
  authorization_type = "JWT"
  authorizer_id      = aws_apigatewayv2_authorizer.agent.id
}

resource "aws_apigatewayv2_stage" "agent" {
  api_id      = aws_apigatewayv2_api.agent.id
  name        = "$default"
  auto_deploy = true
  default_route_settings {
    throttling_burst_limit = 5
    throttling_rate_limit  = 2
  }
}

resource "aws_lambda_permission" "agent_api" {
  statement_id  = "api"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.agent.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.agent.execution_arn}/*/*"
}

output "chat_api_url" {
  value = "${aws_apigatewayv2_stage.agent.invoke_url}chat"
}

output "chat_auth_domain" {
  value = "https://${aws_cognito_user_pool_domain.dashboard.domain}.auth.${var.region}.amazoncognito.com"
}

output "chat_client_id" {
  value = aws_cognito_user_pool_client.dashboard.id
}

output "agent_repository_url" {
  value = aws_ecr_repository.agent.repository_url
}
