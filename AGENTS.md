# Working in this repository

A guide for coding agents (and people) about to change this repo. The README covers what
the project is; this file covers how to work on it without breaking anything.

## Setup and checks

```bash
make dev     # .venv with the package and every extra: dev, source, stream, model, aws
make test    # pytest; no network, no AWS, no data folder needed
make lint    # ruff check, ruff format --check, helm lint
```

Running the whole system is in two guides: [docs/deploy-local.md](docs/deploy-local.md)
(Docker, kind and Helm) and [docs/deploy-aws.md](docs/deploy-aws.md) (Terraform, Fargate,
the hosted dashboard). Read the one for the side you are changing.

Run `make lint` and `make test` before every commit; CI runs the same checks, plus
Terraform (`terraform fmt -check`, `validate`) and Trivy. Ruff uses a 100-character
line and Python 3.11 syntax. Tests use small inline frames or fixtures: keep new tests
that way, never reading `data/` or calling a live API.

## Layout

The package follows the architecture's layers. Put new code in the layer it belongs to,
and import downward: app may use models, models may use processing. The one exception
today is `processing/tags.py` and `processing/cars.py` borrowing lap rules from
`models/pace.py` inside a function; don't add more.

| Path | Layer |
| --- | --- |
| `src/f1telemetry/ingestion/` | Fetch into the raw zone (FastF1, OpenF1, Jolpica, Open-Meteo, FIA documents) |
| `src/f1telemetry/streaming/` | Replay into Kafka, time windows, TimescaleDB |
| `src/f1telemetry/processing/` | Raw zone to curated Parquet, and derived tables |
| `src/f1telemetry/models/` | The lap model (`pace`, M8) and the race weekend models M1-M7, M9 |
| `src/f1telemetry/app/` | Dashboard, its static page, the chat agent and its Lambda handler |
| `src/f1telemetry/cli/` | Thin `f1t-*` entry points; logic lives in the layers above |
| `src/f1telemetry/schema.py` | Plain data types shared by every layer, no dependencies |
| `deploy/local/` | App `Dockerfile`, Helm chart, kind config: the laptop stack |
| `deploy/aws/` | `terraform/` and `docker/` (training, AutoML, synthetic, Lambda images) |
| `scripts/` | Experiments and scoring runs; not part of the package |
| `docs/` | Public docs: the two deploy guides, architecture, data, the models, the dashboard; screenshots in `docs/images/` |
| `local/` | Ignored: notes, plans and decision records that stay on this machine |

A new command goes in `cli/` and in `[project.scripts]` in `pyproject.toml`. A moved or
renamed module must be updated everywhere it is named: imports, `mock.patch` strings,
Dockerfile `CMD`s, the Makefile, workflows and docs (`git grep` the old path).

## Data flow

```
ingestion ─► data/raw/ ─► processing (f1t-curate) ─► data/curated/<table>/season=YYYY/
           ─► f1t-pace build ─► data/features/ ─► training (Fargate) ─► output/, models/
           ─► f1t-dashboard prepare ─► replay files ─► dashboard and chat agent
```

`data/`, `output/`, `models/` and `build/` are git-ignored and stay that way.

Anything else that should stay on the developer's machine (notes, plans, decision
records, scratch files) goes in `local/`, which is ignored as a whole. Put such files
there rather than adding one-off entries to `.gitignore`. Docs meant for readers of the
repo go in `docs/`; when a change alters what a page there says (a model's default, a
score, the architecture, a make target, a Terraform output or a deploy step), update the
page in the same pull request. If the dashboard's look changes noticeably, retake the
screenshots in `docs/images/` from `f1t-dashboard serve` at 1440x900.

## Rules

- **Never commit or publish data.** No raw sessions, curated tables, replay files or
  model outputs go in git, a release or an image pushed anywhere public. The repo ships
  code only; the dashboard shows derived analysis.
- **No secrets anywhere in the repo.** AWS access is GitHub OIDC or the developer's own
  short-lived sign-in; no keys, tokens, account numbers, resource IDs or site URLs in
  code, docs or Terraform (use variables and outputs).
- **The F1 TV sign-in stays on the developer's machine.** FastF1 backfills that need it
  run locally; never move that token into CI, an image or AWS.
- **Be polite to data sources.** FastF1 allows about 500 requests an hour; keep FIA
  document fetches about 3 seconds apart; send the existing User-Agent strings.
- **Train in the cloud.** Full training and scoring runs go to Fargate
  (`cli/fargate.py`, `scripts/decision_ladder.py`); only small fits run locally.
  After changing code a cloud run uses, push a fresh image (`make train-push`,
  `make agent-push`) and pass its tag.
- **Adopt a model change only if it scores better in every period**, by more than the
  seed-to-seed noise (`scripts/seed_check.py`). Otherwise keep the current default.
- **The chat agent runs on Amazon Ergo through Bedrock.** Keep its
  tools reading model outputs, not raw data.

## Git

`main` is protected: every change goes through a pull request with CI passing, and
force pushes are blocked. Branch from an up-to-date `main`, keep each pull request to
one change, and say in its description what was checked and what was not.
