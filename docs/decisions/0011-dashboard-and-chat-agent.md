# 0011. The race dashboard and the chat agent: Amplify, Amazon Ergo, one Cognito sign-in

**Status:** accepted, January 2027; the team roles are in 0012

## Context
With the race weekend models built (0009, 0010), the owner wanted an application: a
dashboard that replays a past race as if it were live, with each model's output beside
it, and a chat bot that knows which model answers what. It is for personal use and for
showing to friends, who see derived analysis and never the raw data (0003).

## The dashboard
`dashboard.py` turns a race into a replay file: each car's position twice a second, each
lap as it ends with the lap model's prediction, and race control's flags (about 2.5 MB).
The page (`dashboard_static/`) plays it with the running order, the lap model's miss
against repeating the last lap, and a second view with the weekend's models (M1, M3, M6,
M7, M9).

- **Local:** `f1t-dashboard serve` streams a race from the laptop as Server-Sent Events.
- **Hosted:** Amplify Hosting, chosen over Amazon Quick because the page is ours to
  design and Amplify costs cents. The site is deployed as a zip (`f1t-dashboard
  deploy`) and holds only the page's code.
- **Races:** every race from 2020 to 2026 (154), grouped by season. A streaming test
  through Kafka on AWS stays on the roadmap for mid-2027; replaying files needs no
  servers.

## The chat agent
`agent.py` answers questions with ten tools, one per model's saved outputs (race
overview, weekend pace, qualifying, tyres, strategy, upgrades, the lap model, the
debrief, model accuracy, the race list). The system prompt carries the catalogue: each
model, the point of the weekend it serves, what it gives and how far to trust it.

- **Model: Amazon Ergo on Bedrock** (`us.amazon.ergo-1.0`), through Bedrock's Converse
  interface. Claude on Bedrock needed a use-case form and then refused every 5.x model
  on this account; the owner chose not to integrate Claude for now. On twelve test
  questions (`scripts/chat_compare.py`) Ergo used the right model 9 of 9 times, found
  16 of 16 required figures and declined 3 of 3 questions the models cannot answer,
  at about 6 s and under a cent a question ($1 / $3 per million tokens in / out).
  The Claude path stays in the code, unused unless `F1T_CHAT_MODEL` names a Claude
  model.
- **Answers read as conversation:** the direct answer first, races by name, models by
  what they do, no labels or bold.
- **A pop-up over the replay**, not a separate tab. Each question carries the replay
  lap; the lap model's tool can count only laps so far, so "how is it doing now" is
  answered without giving away the rest of the race.

## Hosting and sign-in
`deploy/aws/terraform/agent.tf`:

- A Lambda function from the `f1-telemetry-agent` image (`deploy/aws/docker/Dockerfile.agent`, `make
  agent-push`) runs the agent and serves the race files. It may call Ergo and nothing
  else.
- An HTTP API in front, with a Cognito JWT authorizer on both routes (`POST /chat`,
  `GET /data/...`), throttled to 2 requests a second.
- A Cognito user pool with no self-sign-up: the owner adds each user. Its sign-in page
  is styled in the dashboard's colours; the page uses the code flow with PKCE, so no
  secret is in the page.

The first version kept the race files on the site behind Amplify's password box and
signed in to Cognito only for the chat. The owner found two logins, one a bare browser
box, clumsy. Now there is one sign-in: the site opens on a sign-in screen, and every
figure, replay and answer comes from the API for signed-in users only. Amplify's
password box is off; `deploy` still refuses to put race files on a site with no
password.

## Consequences
- Each friend gets their own user, which can be disabled alone.
- Cost: Lambda, API Gateway and Cognito stay within free tiers at this use; Ergo costs
  under a cent a question; the image (about 0.5 GB compressed, with every replay) costs a few cents
  a month in ECR.
- After new races or model results: `f1t-dashboard prepare`, `make agent-push`, apply
  the Lambda with the new tag, then `f1t-dashboard deploy` (`deploy/aws/terraform/README.md`).
