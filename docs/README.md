# Documentation

| Page | What it covers |
| --- | --- |
| [Architecture](architecture.md) | The layers, how the system runs today, the AWS design for a live stream, and the same layers as pods on one machine |
| [Data](data.md) | Sources, the raw, curated and feature zones, the curated tables, and the rules for the data |
| [The lap model (M8)](models/lap-model.md) | Pre-race, in-race and wet lap predictions: features, training and scores |
| [The race weekend models (M1–M9)](models/weekend-models.md) | One model per question a team asks through the weekend, each against a simple rule |
| [How the models are scored](models/evaluation.md) | Walk-forward scoring, the rule for adopting a change, cloud runs, the 2026 season, what was tried |
| [Dashboard and chat agent](dashboard.md) | Replay files, team roles, the chat agent and how it is hosted |

Also: hosting on AWS in [deploy/aws/terraform/README.md](../deploy/aws/terraform/README.md),
and how to work in the repo in [AGENTS.md](../AGENTS.md).
