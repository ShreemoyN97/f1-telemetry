# f1-telemetry

Replays historical Formula 1 car telemetry as a live stream: a replayer pushes each
driver's samples into Kafka at race speed, a consumer writes them to TimescaleDB, and
Grafana shows the race as it happens. Everything runs on a local Kubernetes cluster
(kind), so the platform costs nothing to run day to day.

```
OpenF1 / FastF1 ──► Parquet cache (local or private S3)
                │
            replayer ──► Kafka (Strimzi) ──► consumer ──► TimescaleDB ──► Grafana
```

The code is split so it can grow into a reusable package later:

| Part | What it is |
| --- | --- |
| `src/f1telemetry/` core | `models`, `replay`, `aggregate`: plain Python, no dependencies |
| `src/f1telemetry/` adapters | `openf1` (default, standard library only), `source` (FastF1, Parquet), `kafka_io`, `storage` (TimescaleDB) |
| `src/f1telemetry/apps/` | `f1t-fetch`, `f1t-replayer`, `f1t-consumer` command-line services |
| `src/f1telemetry/` data and models | `backfill`, `curate`, `layouts`, `tags` (what happened on each lap), `cars` (each car's speed and shape), `upgrades` (the parts each team brings to each race), `specs` (how each car is built), `pace` (the lap-time models) |
| `helm/f1-telemetry/` | Kafka, TimescaleDB, Grafana, replayer and consumer on Kubernetes |
| `infra/aws/` | Terraform for the few AWS pieces: private S3 buckets, GitHub OIDC role, budget alert, and model training on ECS Fargate (SageMaker for GPU work) |
| `scripts/` | `decision_ladder.py` scores each model change; `seed_check.py` and `experiments.py` measure noise and tune; all run in the cloud |
| `.github/workflows/` | `ci` (lint, tests, scans), `release` (versioned image), `deploy` (Terraform via OIDC) |
| `docs/decisions/` | Why each choice was made, with the public docs behind it |

## Quick start

Needs Docker, kind, kubectl, Helm and Python 3.11+.

```bash
make dev                           # virtualenv with the library and dev tools
make test                          # unit tests
make fetch SESSION=2024:Monza:R    # pull one race from OpenF1 into data/
make up                            # kind cluster + Strimzi + the Helm chart
make replay                        # load the race into the cluster and start the replay
make grafana                       # open Grafana on http://localhost:3000
make down                          # delete the cluster
```

## Cost

Day-to-day running is free: Kubernetes is local, images live in GitHub's container
registry, and CI runs in GitHub Actions. AWS holds only a private S3 bucket, an IAM role
for GitHub OIDC (no stored keys) and a $5 budget alert. See
[docs/decisions/0002-local-kubernetes-first.md](docs/decisions/0002-local-kubernetes-first.md).

## Data and trademarks

This is an unofficial, non-commercial project. It is not associated with Formula 1, the
FIA or any team. F1, FORMULA 1 and related marks are trademarks of Formula One Licensing
B.V. Telemetry comes from the free [OpenF1](https://openf1.org) API by default, or from
[FastF1](https://github.com/theOehrly/Fast-F1). Car upgrades come from the FIA's
published documents, and car design facts from [F1DB](https://github.com/f1db/f1db)
(CC BY 4.0) and Wikipedia (CC BY-SA 4.0); see decision 0004. Raw data is cached locally or in a private bucket and is never committed to this repository.

## License

MIT, see [LICENSE](LICENSE). This covers the code only, not any F1 data.
