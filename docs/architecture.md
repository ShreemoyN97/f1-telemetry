# Architecture

The system has five layers, from the sources at the bottom to the application on top:
ingestion, processing, storage, models, and serving with the application. This page
shows how it runs today, the AWS design for a real live stream, and the same layers
as pods on one machine.

## How it runs today

Data is fetched after each session, curated into Parquet, and used to train and score
the models in the cloud. The dashboard replays finished races; nothing is live yet.

```mermaid
flowchart TB
  subgraph App["Application"]
    dash["Race dashboard<br/>(Amplify)"]
    chat["Chat agent<br/>(Lambda + Bedrock, Amazon Ergo)"]
    auth["Sign-in<br/>(Cognito)"]
  end
  subgraph Serve["Serving"]
    api["Race data API<br/>(API Gateway + Lambda)"]
  end
  subgraph Models["Models"]
    train["Training and scoring<br/>(ECS Fargate spot)"]
  end
  subgraph Store["Storage"]
    s3["S3: training tables, model outputs"]
    local["Local Parquet zones: raw, curated, features"]
  end
  subgraph Ingest["Ingestion and processing (on the developer's machine)"]
    fetch["f1t-fetch / f1t-backfill / f1t-weather / f1t-upgrades / f1t-specs"]
    curate["f1t-curate, f1t-tags, f1t-layouts, f1t-trackgeo"]
  end
  src["Sources: F1 timing (FastF1), OpenF1, Jolpica, FIA documents, Open-Meteo, F1DB, Wikipedia"]

  src --> fetch --> local
  local --> curate --> local
  local -->|f1t-pace build| s3 --> train --> s3
  s3 -->|f1t-dashboard prepare| api
  dash --> auth
  dash --> api
  dash --> chat
  chat --> api
```

Beside it, a local streaming stack runs on a kind cluster: a replayer plays a past race
into Kafka, a consumer writes it to TimescaleDB, and Grafana charts it
(`deploy/local/helm/f1-telemetry`).

- **The lap model is not scoring live.** Its predictions are worked out walk-forward on
  Fargate and stored in each replay file, so the replay shows what the model would have
  said at each lap.
- **The hosted site holds only the page's code.** Race files come through the signed-in
  API; locally, `f1t-dashboard serve` streams a race as Server-Sent Events.

## On AWS, with a real live stream

What today's system becomes to follow a session live. Parts marked *new* do not exist
yet; *moved* parts are today's jobs run on AWS instead of the developer's machine.

```mermaid
flowchart TB
  subgraph App["Application"]
    dash["Race dashboard (Amplify)"]
    chat["Chat agent (Lambda + Bedrock)"]
    auth["Sign-in (Cognito)"]
  end
  subgraph Serve["Serving"]
    push["Live push (API Gateway WebSocket) — new"]
    api["Race data API (API Gateway + Lambda)"]
  end
  subgraph Models["Models"]
    m8["Live lap model M8 (Fargate)"]
    wk["Weekend models M1–M7, M9 (Fargate spot)"]
  end
  subgraph Store["Storage"]
    ddb["Live state (DynamoDB, TTL) — new"]
    s3["S3: raw, archive, curated, features, outputs"]
  end
  subgraph Proc["Processing"]
    sp["Stream processor (Fargate) — new"]
    fh["Archive (Data Firehose) — new"]
    glue["Curate (Glue Spark) — moved"]
  end
  subgraph Ingest["Ingestion"]
    li["Live ingestor (Fargate) — new"]
    msk["Event stream (MSK Serverless) — new"]
    sched["Scheduled pulls (EventBridge Scheduler) — moved"]
  end
  live["F1 live timing"]
  batch["Results, documents, weather"]

  live --> li --> msk
  msk --> sp --> ddb
  msk --> fh --> s3
  msk --> m8 --> ddb
  batch --> sched --> s3
  s3 --> glue --> s3
  s3 --> wk --> s3
  ddb --> push --> dash
  s3 --> api --> dash
  dash --> auth
  dash --> chat --> api
```

| Layer | Part | AWS service | What it does | Status |
| --- | --- | --- | --- | --- |
| Application | Race dashboard | Amplify | The page: map, gaps and tyres for the chosen team and role | Today |
| Application | Chat agent | Lambda + Bedrock (Amazon Ergo) | Answers as the chosen team and role, from the models' outputs | Today |
| Application | Sign-in | Cognito | Only users an admin creates; guards the API and the live push | Today |
| Serving | Live push | API Gateway WebSocket | Pushes positions, gaps and predictions twice a second | New |
| Serving | Race data API | API Gateway HTTP API + Lambda | Past races and model outputs | Today |
| Models | Live lap model (M8) | Fargate | Next-lap prediction; today worked out ahead and stored in each replay | Today, not live |
| Models | Weekend models | Fargate spot | M1–M7 and M9, trained and scored after each session | Today |
| Storage | Live state | DynamoDB | Order, gaps and tyres during a session; kept a few days | New |
| Storage | S3 buckets | S3 | Raw sessions, the stream archive, curated and training tables, outputs | Today |
| Processing | Stream processor | Fargate | Reads Kafka; gaps, stints and tyre age each lap | New |
| Processing | Archive the stream | Data Firehose | Writes every Kafka message to S3 as it arrives | New |
| Processing | Curate | Glue (Spark) | Today's curate steps after each session: raw to curated | Moved |
| Ingestion | Live ingestor | Fargate | During a session: reads live timing, or replays a past race | New |
| Ingestion | Event stream | MSK Serverless | One Kafka topic per feed; runs on race weekends only | New |
| Ingestion | Scheduled pulls | EventBridge Scheduler | Runs today's fetch jobs after each session | Moved |
| Sources | F1 live timing | outside AWS | Positions, car data, timing, race control | Outside |
| Sources | Results, documents, weather | outside AWS | OpenF1, Jolpica, FIA, Open-Meteo; F1 timing after the session | Outside |

Design choices:

- **DynamoDB holds only the live state**, expiring after a few days. The long-term copy
  is the Kafka archive in S3, written by Firehose, which the curate job reads like any
  other raw data.
- **MSK Serverless runs on race weekends only**, so the stream costs nothing between
  events.
- **Moving the fetch jobs to AWS** would put the F1 TV sign-in in Secrets Manager. Until
  then those jobs run on the developer's machine, where the sign-in lives.

## On one machine, as pods

The same layers on a kind cluster. Every part is a Docker image run by Kubernetes;
the app's own parts share one image (`deploy/local/Dockerfile`).

| Layer | Part | Kubernetes object | Image | What it does | Status |
| --- | --- | --- | --- | --- | --- |
| Application | Race dashboard | Deployment | f1telemetry | Serves the page through a NodePort | To add |
| Application | Chat agent | Deployment | f1telemetry | Serves the agent over HTTP; calls Ergo on Bedrock | To add |
| Application | Grafana | Deployment | grafana/grafana | Live charts of the stream | In the chart |
| Serving | Live push | Deployment | f1telemetry | Streams the race to the page as Server-Sent Events | To add |
| Serving | Race data API | Deployment | f1telemetry | Race files and model outputs | To add |
| Serving | Replayer | Job | f1telemetry | Plays a past race into Kafka | In the chart |
| Models | Training | Job | training image | One job per model run, the same image as on Fargate | To add |
| Models | Live scoring | Deployment | f1telemetry | Reads laps from Kafka and runs the lap model | To add |
| Models | Batch scoring | Job | f1telemetry | Writes the models' outputs after each session | To add |
| Storage | Raw (bronze) | mount | none | `data/raw`, mounted at `/data` | In the kind config |
| Storage | Curated (silver) | mount | none | `data/curated`, mounted at `/data` | In the kind config |
| Storage | Features and outputs (gold) | mount | none | `data/features` and `output/`, mounted at `/data` | In the kind config |
| Storage | TimescaleDB | StatefulSet | timescale/timescaledb | Time series of the stream, on its own volume | In the chart |
| Processing | Curate | Job | f1telemetry | Raw to curated after each session; needs `/data` writable | To add |
| Processing | Stream consumer | Deployment | f1telemetry | Kafka to TimescaleDB | In the chart |
| Ingestion | Fetch and backfill | CronJob | f1telemetry | 500 requests an hour; the F1 TV sign-in in a Secret | To add |
| Ingestion | Kafka | Kafka (Strimzi) | Strimzi Kafka | Topics for the stream | In the chart |

*In the chart* parts run today with `make up` and `make replay`. *To add* parts exist
as commands (`f1t-dashboard serve`, `f1t-chat`, `f1t-curate`, `f1t-pace`) but not yet
as objects in the chart.

## Where the code lives

| Layer | Package |
| --- | --- |
| Ingestion | `src/f1telemetry/ingestion/` |
| Live stream | `src/f1telemetry/streaming/` |
| Processing | `src/f1telemetry/processing/` |
| Models | `src/f1telemetry/models/` |
| Serving and application | `src/f1telemetry/app/` |
| Commands | `src/f1telemetry/cli/` |
| AWS | `deploy/aws/terraform/`, `deploy/aws/docker/` |
| Local cluster | `deploy/local/` |
