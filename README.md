# f1-telemetry

**Replay any Formula 1 race from 2020 to 2026 as if it were live, with lap-time and race
weekend models predicting beside it, seen from one team's pit wall, and a chat agent that
answers from the models.**

![The race dashboard at the 2026 Qatar Grand Prix, as McLaren's race engineer: every car on the track map, both McLaren cars' gaps, tyres and laps against the lap model's targets, and the running order](docs/images/dashboard-race-engineer.jpg)

## What it does

- **A race dashboard** that replays a race twice a second: the track map, the running
  order from public timing, tyres, stops and gaps.
- **Nine models for a race weekend**, from what usually happens at a circuit before any
  running, through practice, qualifying and strategy, to predicting every lap during the
  race and a debrief after it. The in-race lap model misses by about 0.43 s a lap on
  races it never saw, against 0.54 s for repeating the driver's last lap.
- **One team's view.** Pick a team and a role (race engineer, driver, strategy,
  performance or team principal): our cars in depth, rivals only as public timing shows
  them.
- **A chat agent** on Amazon Ergo (Bedrock) that speaks for the team, with each model as a
  tool, and knows only the laps run so far.
- **A streaming stack** that plays a race through Kafka into TimescaleDB and Grafana, on a
  local Kubernetes cluster.
- **Cloud training** on ECS Fargate spot, under a cent a run, and hosting on Amplify
  behind a Cognito sign-in, for cents a month.

<table>
  <tr>
    <td width="50%"><img src="docs/images/dashboard-strategy.jpg" alt="The strategy engineer view: the strategy model's one-stop plan, the pit window counting down, an undercut warning, the latest stops and tyre wear"></td>
    <td width="50%"><img src="docs/images/dashboard-weekend-models.jpg" alt="The weekend models view: team pace before any running, tyre wear and pit loss, the best plans, the practice plan, qualifying and strategy predictions"></td>
  </tr>
  <tr>
    <td align="center">Strategy engineer: the plan, the pit window, undercut warnings</td>
    <td align="center">Weekend models: what was predicted before the race</td>
  </tr>
</table>

## Get started

| | Guide |
| --- | --- |
| **Run it locally** with Docker and Kubernetes: the streaming stack, the dashboard and the chat, at no cost | [docs/deploy-local.md](docs/deploy-local.md) |
| **Deploy on AWS**: training on Fargate, and the hosted dashboard with sign-in and the chat agent | [docs/deploy-aws.md](docs/deploy-aws.md) |

The quickest look, once `make dev` has run and a race is prepared:

```bash
f1t-dashboard serve --port 8050    # http://localhost:8050
```

## How it is built

The code is laid out by architecture layer ([architecture](docs/architecture.md)), and
the two ways to run it live apart:
`deploy/local/` (Docker images on a kind cluster, deployed by Helm) and `deploy/aws/`
(Terraform and the AWS images). Both run the same `src/f1telemetry` package.

| Folder | What it holds |
| --- | --- |
| `src/f1telemetry/ingestion/` | Fetch into the raw zone: `source` (FastF1), `openf1`, `ergast` (Jolpica), `backfill`, `weather` (Open-Meteo), `upgrades`, `specs` and `puparts` (FIA documents) |
| `src/f1telemetry/streaming/` | The live path: `replay` and `kafka_io` (into Kafka), `aggregate` (time windows), `storage` (TimescaleDB) |
| `src/f1telemetry/processing/` | Build the curated zone: `curate`, `checks`, `layouts`, `trackgeo`, `tags` (what happened on each lap), `cars`, `energy`, `energymap` |
| `src/f1telemetry/models/` | The lap model `pace` and `sectors` (M8), `teams`, the race weekend models M1-M7 and M9 (`prior`, `upgradecheck`, `planner`, `weekend`, `tyres`, `qualifying`, `strategy`, `debrief`), and experiments (`synthetic`, `foundation`) |
| `src/f1telemetry/app/` | `dashboard` (race replays), `dashboard_static/` (the page), `agent` (the chat agent and its tools), `lambda_chat` (the hosted back end) |
| `src/f1telemetry/cli/` | The `f1t-*` commands, and the Fargate and SageMaker job launchers |
| `src/f1telemetry/schema.py` | Plain data types shared by every layer, no dependencies |
| `deploy/local/` | `Dockerfile` (the app image), `helm/f1-telemetry/` (Kafka, TimescaleDB, Grafana, replayer and consumer), `kind-config.yaml` |
| `deploy/aws/` | `terraform/` (S3, GitHub OIDC role, budget, Fargate training, the Amplify site, the dashboard's Lambda, API and Cognito sign-in) and `docker/` (the training, AutoML, synthetic-data and Lambda images) |
| `scripts/` | `decision_ladder.py` scores each model change; `seed_check.py` and `experiments.py` measure noise and tune; all run in the cloud |
| `.github/workflows/` | `ci` (lint, tests, scans), `release` (versioned image), `deploy` (Terraform via OIDC) |
| `docs/` | Architecture, data, each model and the dashboard: start at [docs/README.md](docs/README.md) |
| `AGENTS.md` | How a coding agent, or a person, should work in this repo |

## Cost

Day-to-day running is free: Kubernetes is local, images live in GitHub's container
registry, and CI runs in GitHub Actions. AWS holds private S3 buckets, an IAM role for
GitHub OIDC (no stored keys) and a $5 budget alert, plus pay-per-use pieces: training
runs on Fargate spot, and the hosted dashboard (Amplify, Lambda, API Gateway, Cognito),
which costs cents a month, with the chat agent under a cent a question.

## Data and trademarks

This is an unofficial, non-commercial project. It is not associated with Formula 1, the
FIA or any team. F1, FORMULA 1 and related marks are trademarks of Formula One Licensing
B.V. Telemetry comes from the free [OpenF1](https://openf1.org) API by default, or from
[FastF1](https://github.com/theOehrly/Fast-F1). Car upgrades come from the FIA's
published documents, and car design facts from [F1DB](https://github.com/f1db/f1db)
(CC BY 4.0) and Wikipedia (CC BY-SA 4.0). Raw data is cached locally or in a private bucket and is never committed to this repository.

## License

MIT, see [LICENSE](LICENSE). This covers the code only, not any F1 data.
