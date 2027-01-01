# AWS infrastructure

Only the pieces that cost cents live in AWS. Expected cost: under $1 a month.

| File | Creates |
| --- | --- |
| `bootstrap/` | Terraform state bucket (run once) |
| `github_oidc.tf` | GitHub OIDC provider and a deploy role that trusts only this repo's `demo` environment |
| `storage.tf` | Private S3 bucket for cached sessions, DynamoDB session catalog |
| `budget.tf` | $5 monthly budget with email alerts |
| `ml.tf` | Training bucket, training image repository, SageMaker training role, laptop policy |
| `fargate.tf` | ECS cluster and roles to run the training image on Fargate (CPU), laptop policy |
| `amplify.tf` | Amplify Hosting app for the race dashboard (static files, password set in the console) |

Applied so far: `ml.tf`, `fargate.tf` and `amplify.tf` only, from the laptop with `-target`, so the
budget's email variable is never needed for them:

```bash
terraform apply -var github_owner=unused -var budget_email=unused@example.invalid \
  -target=aws_ecs_cluster.train ...   # each resource of the file
```

## Training in the cloud

Training tables are built on the laptop, uploaded under their content hash, and each run
leaves its model and scores in `s3://f1-telemetry-ml-<account>/jobs/<name>/output/`.

- **Fargate (default).** The model trains on CPU, and SageMaker's CPU training quota on
  this account is zero (increases were refused). Fargate allows 30 vCPU: 7 tasks of 4
  vCPU at once, on spot (about $0.07 an hour each), starting within a minute or so.
  `LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/decision_ladder.py`
- **SageMaker.** Only GPU types have quota here (one instance each, four in all), and
  they often wait for capacity. `LADDER_BACKEND=sagemaker`; `LADDER_ON_DEMAND=1` for
  on-demand instead of spot.

`make train-push` builds and pushes the image both use; logs go to
`/ecs/f1-telemetry-train` and `/aws/sagemaker/TrainingJobs`.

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

## The race dashboard

`amplify.tf` creates the Amplify app with no Git connection. The owner turns on a password
in Amplify's console (Hosting > Access control, branch `main`); Terraform ignores that
setting, so no password is kept in the state. Then, from the repository root:

```bash
f1t-dashboard prepare 2025-24 2026-03                  # races to include
f1t-dashboard deploy --app-id $(terraform -chdir=infra/aws output -raw dashboard_app_id)
```

`deploy` builds the static site and uploads it as a zip, and refuses while the branch has
no password.
