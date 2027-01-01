# 0005. Tuned pace models, no practice stand-in, training on Fargate

**Status:** accepted, December 2026

## Context
The decisions ladder (`scripts/decision_ladder.py`) adds one change at a time to the pace
models and scores each with a walk-forward: every race in a test period is predicted by
a model trained only on earlier races, and scored as mean absolute error in seconds per
lap on clean laps. The periods are 2020-21, 2022-23 and 2024-25, one per rules era.

Steps 5 to 9 (relative qualifying gaps, car shape, street circuits, car upgrades, car
design) gave almost nothing, and the pre-race model got worse with each. Three checks
followed, run as cloud training jobs:

- **Noise.** The leading steps again with two more seeds: a gap under about 0.005 s a
  lap in-race, or 0.02 s pre-race, is noise. Steps 4 to 9 in-race are all within it.
- **Over-fitting.** 24 model settings on each of three steps, chosen on 2022-23 only,
  then the best confirmed on all three periods with three seeds. Simpler trees won in
  every case: in-race 0.462 to 0.453 s on 2022-23 and 0.458 to 0.455 on 2020-21, never
  chosen on; pre-race step 9 0.885 to 0.860 on 2020-21. With them, the upgrade and design
  columns stop hurting the pre-race model.
- **Wet qualifying.** Dry practice stood in for the car profile on the 16 weekends whose
  qualifying was wet. Without it, 10 of 12 runs scored better, most of all pre-race
  2024-25 (0.871 to 0.848).

Together (45 runs, three seeds), against the ladder's first versions on 2024-25:
pre-race 0.969 to 0.867 s a lap, in-race 0.417 to 0.411, and 0.348 to 0.329 on clean
racing laps.

Training also moved off the laptop, which overheated. SageMaker's CPU training quota on
this account is zero and an increase was refused; its GPU types (one instance each, four
in all) waited from minutes to two hours for capacity, even on demand. ECS Fargate
already allows 30 vCPU.

## Decision
- **Pre-race default:** `pre_race_anchored_cars`, trained on clean racing laps, with at
  least 1,000 laps a leaf, L2 penalty 10 and half the columns a split.
- **In-race default:** `in_race_context_shape_rel_street_upg`, trained on clean racing
  laps, with 15 leaves of at least 200 laps. Car design ties it (step 9) and is left out:
  its columns barely change in a season and are kept for the chat bot.
- **No practice stand-in:** a weekend with wet qualifying keeps only the season-average
  car profile.
- The ladder's steps 1 to 9 keep the settings they ran with (`FIRST_SETTINGS`), so they
  can be rerun; step 10 is the defaults.
- **Training runs on ECS Fargate spot** (`LADDER_BACKEND=fargate`, `deploy/aws/terraform/fargate.tf`),
  7 tasks of 4 vCPU at once, under a cent a run. SageMaker stays for GPU work if any is
  needed, and as the place for a model registry and endpoints later.

## Consequences
- 2022-23 chose the settings, and many versions were compared on the same three periods,
  so these scores flatter the models a little. 2026, new rules and untouched, is the
  honest test, scored once.
- The in-race model's remaining error is mostly on laps that are not clean racing:
  restarts, traffic, pit laps. Car features cannot fix that.
- The team-level model (a team's pace against the field each race, from its car,
  upgrades and design) is the next way to use the car data.
- Fargate keeps no job history of its own: each run's settings, model and scores are in
  `s3://f1-telemetry-ml-<account>/jobs/<name>/output/` and `output/decisions/`.

## References
- [scikit-learn: HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
- [Amazon ECS: Fargate capacity providers](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-capacity-providers.html)
- [SageMaker: managed spot training](https://docs.aws.amazon.com/sagemaker/latest/dg/model-managed-spot-training.html)
