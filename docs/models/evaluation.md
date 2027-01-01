# How the models are scored

## Walk-forward

Every score is **walk-forward**: each race is predicted by a model trained only on
races before it, the way it would be used during a season (`pace.walk_forward`). Nothing
from a race, or any later race, leaks into its prediction.

Scores are reported in four periods: **2020–21**, **2022–23**, **2024–25** and **2026**.
2022–23 was used to tune settings, so its scores flatter the models a little. 2026, with
new cars and rules, was held back and scored once as the honest test.

## Adopting a change

A model change is adopted only if it is **better in every period**, by more than the
seed-to-seed noise. Three seeds of the in-race model span about 0.001 s a lap
(`scripts/seed_check.py`), so a change has to beat that everywhere, not on average.
Otherwise the current default stays.

`scripts/decision_ladder.py` reruns every version the lap model went through, on
today's code and data, so each step's gain can be checked again. `scripts/experiments.py`
tunes settings and runs the 2026 holdout.

## Where runs happen

Full training and scoring run on **ECS Fargate spot**, several tasks at once, under a cent
a run (`src/f1telemetry/cli/fargate.py`, `deploy/aws/terraform/fargate.tf`). The training
image is `deploy/aws/docker/Dockerfile.train`; push it with `make train-push` and pass its
tag:

```bash
LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/decision_ladder.py
```

SageMaker (`cli/sagemaker.py`) is kept for GPU work. Each run's settings, model and
scores land in S3 and are copied to `output/`.

## The 2026 season

The first six rounds were a **feedback loop**: each weekend predicted with only earlier
data, then diagnosed (`scripts/feedback_loop.py`), with fixes made between weekends.
Rounds 7–23 were then scored once (`scripts/holdout_2026.py`):

| Model | Laps | Average miss | Repeating the last lap |
| --- | --- | --- | --- |
| In-race lap model | 15,003 | 0.432 s | 0.535 s |
| In-race + live correction | 15,003 | 0.431 s | 0.535 s |
| Pre-race lap model | 15,003 | 0.983 s | |
| Wet model (3 wet races) | 633 | 1.342 s | 4.616 s |

The live correction (moving each driver's next prediction by half the model's mean miss
on their last five clean laps, `scripts/live_correction.py`) was worse in 9 of 17 races, so it stays an option, not the default.

## Tried and not adopted

- **Synthetic laps** (`models/synthetic.py`, `scripts/synth_loop.py`): test-style runs
  generated from each round's real laps, conditioned on team, engine and pace. At full
  weight they hurt the in-race model; weighted to count as much as the real laps they
  were level with it. They are treated as simulation data for testing, kept labelled
  and apart, and never used in the defaults.
- **Pretrained and AutoML models** (`models/foundation.py`, `scripts/aws_models.py`), on
  2026 rounds 1–3:

  | Model | Average miss |
  | --- | --- |
  | In-race lap model | 0.416 s |
  | Chronos-2 on lap times | 0.456 s |
  | Chronos-Bolt | 0.459 s |
  | Chronos-2 with the lap model's features | 0.465 s |
  | Repeating the last lap | 0.471 s |
  | AutoGluon (LightGBM, CatBoost, XGBoost, neural net) | 0.472 s |
  | Mitra | 0.608 s |

  On 2020–25 the lap model's features add 0.04–0.08 s a lap over the best pretrained
  forecaster in every season.
