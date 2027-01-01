# 0006. Team model, and the teammate's laps in the in-race model

**Status:** accepted, December 2026

## Context
Decision 0005 left the car data unused by the lap models and named a team-level model as
the next way to use it. Three things were tried, each scored with the ladder's
walk-forward (`scripts/decision_ladder.py`) on 2020-21, 2022-23 and 2024-25.

- **A team-level model** (`src/f1telemetry/models/teams.py`, `scripts/team_model.py`): one row
  per team and race, the team's median clean racing lap against the median team, in
  percent. Ridge and boosted trees on the weekend's gaps, the team's form at earlier
  races, the car profile, upgrades and design. The team's average gap so far this season
  is a hard baseline: the models beat it clearly only in 2024-25 (0.430 to 0.390 %, a
  bootstrap over races keeps the gain above zero); elsewhere within noise. Upgrade
  counts add nothing measurable. One car per team means car and team cannot be told
  apart; a prediction splits into form, weekend, car and upgrade parts instead.
- **Team form in the lap models** (ladder step 11, the `_team` layer): the team's race
  gap so far and the team model's prediction. Within noise for both models: qualifying
  and long runs already tell the lap models each team's pace.
- **The teammate** (ladder step 12, the `_mate` layer): the driver's race gap to the
  teammate at earlier races, and, in-race only, the teammate's clean laps finished
  before this lap starts (last lap, median of the last five, tyre age and compound
  differences). Pre-race: within noise. In-race: better in every period, with three
  seeds each, step 12's worst seed better than step 10's best.

| In-race, s a lap | 2020-21 | 2022-23 | 2024-25 |
|---|---|---|---|
| Step 10 (0005), three seeds | 0.454-0.457 | 0.453-0.454 | 0.410-0.412 |
| Step 12, three seeds | 0.449-0.450 | 0.443-0.445 | 0.402-0.404 |

## Decision
- **In-race default:** `in_race_context_shape_rel_street_upg_mate`, step 12, with 0005's
  settings.
- **Pre-race default** stays `pre_race_anchored_cars` (step 10).
- The `_team` and `_mate` layers stay available to every feature set; the team model
  stays as an analysis tool (comparing teams, and for the chat bot), not a lap-model input.

## Consequences
- An in-race prediction now needs the teammate's laps of the race so far; a team with
  one car in the race gets none, and the model treats them as missing.
- The gain is on the same laps as before: the remaining error is still mostly within a
  driver's race (tyres, traffic, restarts), about 65 % of lap-time variation.
- Many versions have now been compared on the same three periods: 2026 remains the
  honest test, scored once.
