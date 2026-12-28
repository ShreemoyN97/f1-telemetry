# AWS infrastructure

Only the pieces that cost cents live in AWS. Expected cost: under $1 a month.

| File | Creates |
| --- | --- |
| `bootstrap/` | Terraform state bucket (run once) |
| `github_oidc.tf` | GitHub OIDC provider and a deploy role that trusts only this repo's `demo` environment |
| `storage.tf` | Private S3 bucket for cached sessions, DynamoDB session catalog |
| `budget.tf` | $5 monthly budget with email alerts |

Nothing here has been applied yet.

## First-time setup (no access keys)

1. Open **AWS CloudShell** from the console while signed in as your admin user.
2. Clone this repo there, then create the state bucket:
   ```bash
   cd infra/aws/bootstrap && terraform init && terraform apply
   ```
3. Apply the main stack once from CloudShell, so the OIDC role exists:
   ```bash
   cd .. && terraform init -backend-config="bucket=<state_bucket output>"
   terraform apply -var github_owner=<your GitHub user> -var budget_email=<your email>
   ```
4. In GitHub, create the `demo` environment and add the variables `AWS_DEPLOY_ROLE_ARN`
   (from the `deploy_role_arn` output), `TF_STATE_BUCKET`, and the secret `BUDGET_EMAIL`.
   From then on the `deploy` workflow runs Terraform through OIDC.

The deploy role can change the bucket and the session table, but only read IAM and the
budget. Changes to the role or the budget are applied by you from CloudShell, so the
pipeline can never widen its own access.
