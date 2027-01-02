# Run it locally (Docker and Kubernetes)

Everything in this guide runs on one machine and costs nothing: a kind cluster in Docker,
deployed by Helm, with Kafka, TimescaleDB, Grafana and the app's own services. The files
are in `deploy/local/`.

## What you need

- Docker, [kind](https://kind.sigs.k8s.io), kubectl and Helm
- Python 3.11 or newer
- About 5 GB of memory given to Docker (the chart is sized for an 8 GB machine)

## 1. Set up and test

```bash
make dev      # .venv with the package and every extra
make test     # unit tests; no network or data needed
make lint     # ruff and helm lint
```

## 2. Fetch a race

```bash
make fetch SESSION=2024:Monza:R      # from OpenF1, no sign-in: data/2024-Monza-R.parquet
```

`SESSION` is `season:event:session` (`R` race, `Q` qualifying, `FP1`–`FP3`). For whole
seasons and the curated tables the models need, see [data.md](data.md): `f1t-backfill`
uses FastF1 and needs an F1 TV sign-in, then `f1t-curate` builds `data/curated/`.

## 3. Start the cluster

```bash
make up
```

This builds the app image (`deploy/local/Dockerfile`), creates a kind cluster with the
repo's `data/` folder mounted read-only at `/data` (`deploy/local/kind-config.yaml`),
installs the Strimzi Kafka operator, then installs the chart
(`deploy/local/helm/f1-telemetry`) into the `telemetry` namespace:

| Object | What it runs |
| --- | --- |
| Kafka (Strimzi) | The event stream: one broker, six partitions, 24 hours of retention |
| TimescaleDB StatefulSet | Time series of the stream, on its own volume |
| Consumer Deployment | `f1t-consumer`: Kafka to TimescaleDB, in time windows |
| Grafana Deployment | Live charts, on http://localhost:3000 |
| Replayer Job | `f1t-replayer`: plays a cached race into Kafka at race speed (off until `make replay`) |

Settings such as the replay speed, the consumer's window and the resource limits are in
the chart's `values.yaml`. Its database and Grafana passwords are placeholders for the
local cluster only: change them there, and use a secret store anywhere else.

## 4. Replay a race

```bash
make replay                          # plays data/2024-Monza-R.parquet
make replay SESSION=2023:Spa:R       # another cached race
make grafana                         # prints the address and where the password is
```

`make replay` restarts the replayer Job with the chosen file, so you can run it again at
any time.

## 5. The race dashboard

The dashboard and the chat agent run as commands, outside the cluster for now:

```bash
f1t-dashboard prepare 2025-24        # build a race's replay file (needs data/curated and model outputs)
f1t-dashboard serve --port 8050      # http://localhost:8050, streams the race as Server-Sent Events
f1t-chat "Was one stop right at the 2026 Qatar Grand Prix?"
```

Races are named `<season>-<round>`. The chat calls Amazon Ergo on Bedrock, so it needs
AWS credentials with Bedrock access (`AWS_PROFILE`); the rest works offline. Adding the
dashboard, the agent and training to the chart as Deployments and Jobs is sketched in
[architecture.md](architecture.md#on-one-machine-as-pods).

## 6. Clean up

```bash
make down      # deletes the kind cluster; data/ is untouched
```

## Make targets

| Target | Does |
| --- | --- |
| `dev`, `test`, `lint` | Set up, test and lint |
| `fetch` | Fetch `SESSION` from OpenF1 into `data/` |
| `image` | Build the app image |
| `up`, `down` | Create or delete the cluster with everything in it |
| `replay` | Replay `SESSION` into Kafka |
| `grafana` | Where Grafana is |
| `pace-data` | Build the lap model's training table |
| `train-image`, `train-docker` | Build the training image and train in Docker locally |

Training and scoring in the cloud, and hosting the dashboard, are in
[deploy-aws.md](deploy-aws.md).
