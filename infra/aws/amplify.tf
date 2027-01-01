# The race dashboard on Amplify Hosting: static files only (the page plays each race from
# its file), deployed from the laptop as a zip (`f1t-dashboard deploy`), with no Git
# connection and no build in the cloud.
#
# Access: the branch is password-protected from Amplify's console (Hosting > Access
# control), set by the owner, never by Terraform, so no password sits in the state or the
# repo. `f1t-dashboard deploy` refuses to upload while the branch is open.

resource "aws_amplify_app" "dashboard" {
  name     = "f1-telemetry-dashboard"
  platform = "WEB"

  custom_rule {
    source = "/<*>"
    status = "404-200"
    target = "/index.html"
  }

  lifecycle {
    ignore_changes = [enable_basic_auth, basic_auth_credentials]
  }
}

resource "aws_amplify_branch" "dashboard_main" {
  app_id      = aws_amplify_app.dashboard.id
  branch_name = "main"
  stage       = "PRODUCTION"

  lifecycle {
    ignore_changes = [enable_basic_auth, basic_auth_credentials]
  }
}

output "dashboard_app_id" {
  value = aws_amplify_app.dashboard.id
}

output "dashboard_url" {
  value = "https://main.${aws_amplify_app.dashboard.default_domain}"
}
