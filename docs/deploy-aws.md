# Deploy on AWS

What runs on AWS today: model training and scoring on ECS Fargate, and the hosted race
dashboard (Amplify, Lambda, API Gateway, Cognito) with the chat agent on Amazon Bedrock.
All of it is pay-per-use, costing cents a month plus under a cent a chat question. The
Terraform is in `deploy/aws/terraform/` and the images in `deploy/aws/docker/`; the
[Terraform README](../deploy/aws/terraform/README.md) lists what each file creates.

The design for following a session live (Kafka on MSK, DynamoDB, a WebSocket push) is in
[architecture.md](architecture.md#on-aws-with-a-real-live-stream); it is not built yet.

## What you need

- An AWS account you can sign in to as an administrator
- Terraform 1.x, the AWS CLI, Docker with `buildx`
- Python 3.11 or newer, with `make dev` run
- Short-lived AWS credentials on your machine, for example `aws sso login` and
  `AWS_PROFILE`; the project uses no access keys
- For the chat agent: access to Amazon Ergo in Bedrock, in the stack's region

## 1. Create the Terraform state bucket (once)

From **AWS CloudShell**, signed in as your admin user, with this repo cloned:

```bash
cd deploy/aws/terraform/bootstrap && terraform init && terraform apply
```

## 2. Apply the main stack

Still in CloudShell, so the GitHub deploy role exists before anything uses it:

```bash
cd .. && terraform init -backend-config="bucket=<state_bucket output>"
terraform apply -var github_owner=<your GitHub user> -var budget_email=<an address for budget alerts>
```

This creates private S3 buckets, the budget alert, the GitHub OIDC provider and deploy
role, the training bucket and image repository, the ECS cluster, the Amplify app, the
Lambda function, the HTTP API and the Cognito user pool. You can also apply one file at a
time with `-target`.

## 3. Let GitHub Actions deploy (optional)

In the GitHub repository, create an environment named `demo` and add:

| Kind | Name | Value |
| --- | --- | --- |
| Variable | `AWS_DEPLOY_ROLE_ARN` | the `deploy_role_arn` output |
| Variable | `TF_STATE_BUCKET` | the state bucket |
| Secret | `BUDGET_EMAIL` | the budget alert address |

The `deploy` workflow then runs Terraform through OIDC when you start it. The deploy role
can change the buckets and the session table but only read IAM and the budget, so the
pipeline can never widen its own access; changes to the role or budget are applied by
you from CloudShell.

## 4. Train and score on Fargate

Build the training table locally, push the training image, then run jobs on Fargate spot:

```bash
make pace-data                      # data/features/pace_laps.parquet from data/curated
make train-push                     # builds deploy/aws/docker/Dockerfile.train, prints the tag
LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/decision_ladder.py
```

- Training tables are uploaded under their content hash; each run's model and scores land
  in `s3://f1-telemetry-ml-<account>/jobs/<name>/output/` and are copied to `output/`.
- Several 4-vCPU tasks run at once, on spot, for under a cent a run. Logs go to
  `/ecs/f1-telemetry-train`.
- SageMaker is kept for GPU work: `LADDER_BACKEND=sagemaker` (`LADDER_ON_DEMAND=1` for
  on-demand instead of spot), logs in `/aws/sagemaker/TrainingJobs`.
- Push a fresh image whenever the code a run uses changes, and pass its tag.

How runs are scored and when a change is adopted: [models/evaluation.md](models/evaluation.md).

## 5. Host the dashboard and chat agent

The Amplify site holds only the page's code. It opens on a sign-in screen (Cognito), then
fetches each race from the API, which serves the race files and answers the chat from the
agent's Lambda image, to signed-in users only.

```bash
f1t-dashboard prepare 2025-24 2026-03     # the races to include
make agent-push                           # bundles them and the model outputs into the agent image; prints the tag
terraform -chdir=deploy/aws/terraform apply -target=aws_lambda_function.agent -var agent_image_tag=<tag>

tf() { terraform -chdir=deploy/aws/terraform output -raw "$1"; }
f1t-dashboard deploy --app-id $(tf dashboard_app_id) \
  --chat-api $(tf chat_api_url) --auth-domain $(tf chat_auth_domain) --client-id $(tf chat_client_id)
```

Then add users: the pool has no self-sign-up, so create each one in the console
(Cognito > User pools > f1-telemetry-dashboard > Users > Create user). The sign-in page
is styled in the dashboard's colours; the page uses the code flow with PKCE and holds no
secret.

- The API throttles requests, and the Lambda function may call Ergo and nothing else.
- After new model results, repeat `make agent-push` and the Lambda apply.
- Without the three sign-in flags, `deploy` puts the race files in the site itself and
  refuses unless a password is set on the branch in Amplify's console.

## Cost

| Part | Cost |
| --- | --- |
| S3, the budget, OIDC, Cognito, API Gateway, Lambda | free tier or cents a month at this use |
| Amplify Hosting | cents a month |
| Fargate spot training | under a cent a run |
| Chat agent (Ergo) | under a cent a question |

A budget alert (`budget.tf`, $5 a month by default) emails you before anything grows.

## Tear down

```bash
terraform -chdir=deploy/aws/terraform destroy
```

Empty the S3 buckets first if Terraform refuses; delete the state bucket last, from
`bootstrap/`.
