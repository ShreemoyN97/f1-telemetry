# AWS infrastructure

Step-by-step deployment is in [docs/deploy-aws.md](../../../docs/deploy-aws.md); this page
lists what each file creates and the details behind it.

Only the pieces that cost cents live in AWS. Expected cost: under $1 a month.

| File | Creates |
| --- | --- |
| `bootstrap/` | Terraform state bucket (run once) |
| `github_oidc.tf` | GitHub OIDC provider and a deploy role that trusts only this repo's `demo` environment |
| `storage.tf` | Private S3 bucket for cached sessions, DynamoDB session catalog |
| `budget.tf` | $5 monthly budget with email alerts |
| `ml.tf` | Training bucket, training image repository, SageMaker training role, laptop policy |
| `fargate.tf` | ECS cluster and roles to run the training image on Fargate (CPU), laptop policy |
| `amplify.tf` | Amplify Hosting app for the race dashboard (the page's code only) |
| `agent.tf` | The dashboard's back end: Lambda image serving the race data and the chat agent (Amazon Ergo on Bedrock), HTTP API behind Cognito sign-in |

Applied so far: `ml.tf`, `fargate.tf`, `amplify.tf` and `agent.tf` only, from the laptop with `-target`, so the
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
   cd deploy/aws/terraform/bootstrap && terraform init && terraform apply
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

`amplify.tf` creates the Amplify app with no Git connection. The site holds only the
page's code: it opens on a sign-in screen, signs in through Cognito (the user pool in
`agent.tf`, styled in the dashboard's colours), and then fetches each race's replay and
weekend outputs from the API, which serves them from the agent's image to signed-in users
only. From the repository root:

```bash
f1t-dashboard prepare 2025-24 2026-03                  # races to include
make agent-push                                        # puts those races in the image
tf() { terraform -chdir=deploy/aws/terraform output -raw "$1"; }
f1t-dashboard deploy --app-id $(tf dashboard_app_id) \
  --chat-api $(tf chat_api_url) --auth-domain $(tf chat_auth_domain) --client-id $(tf chat_client_id)
```

Without the three sign-in flags the race files go in the site itself, and `deploy`
refuses unless a password is on in Amplify's console (Hosting > Access control, branch
`main`; Terraform ignores that setting, so no password is kept in the state).

## The chat agent

`agent.tf` runs the same agent as `f1t-chat` in Lambda, from the `f1-telemetry-agent`
image (`make agent-push` bundles the model outputs it reads, about 4 MB, and prints the
tag). The API answers only requests signed in through the Cognito user pool
`f1-telemetry-dashboard`, which has no self-sign-up: add each user in the console (Cognito
> User pools > f1-telemetry-dashboard > Users > Create user). It is throttled to 2
requests a second, and the function may call Ergo and nothing else.

After new model results: `make agent-push`, then apply `aws_lambda_function.agent` with
`-var agent_image_tag=<tag>`.

`deploy` builds the static site and uploads it as a zip.
