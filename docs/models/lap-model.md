# The lap model (M8)

Predicts each green-flag race lap's time. Module: `src/f1telemetry/models/pace.py`, with
`sectors.py` (predicting by sector) and `teams.py` (team and teammate features).
Command: `f1t-pace`.

## What it predicts

A lap time as a **ratio to the weekend's reference lap** (pole, or the best dry practice
lap when qualifying was wet), so one model covers every circuit. It comes in two forms:

| Form | Known when | Default feature set |
| --- | --- | --- |
| **Pre-race** | Before the start: tyres, fuel, weather, layout, qualifying, practice long runs | `pre_race_anchored_cars` |
| **In-race** | During the race: all of the above plus the driver's own laps so far, the gaps on track and what the whole field is doing right now | `in_race_context_shape_rel_street_upg_mate_field`, predicted sector by sector and added up |
| **Wet** | In-race, on intermediates or full wets, or in rain | the in-race set plus `_wet`, trained on wet laps only, as a change from the driver's last lap |

`pace.wet_lap` picks the wet model lap by lap and car by car, from each car's tyres and
the trackside rain gauge, so a mixed race switches as each car changes tyres.

## Features

The base sets (`PRE_RACE`, `IN_RACE` in `pace.py`) describe:

- **Tyre:** compound ranked within the weekend (hardest 0, softest 2), age, fresh or used.
- **Fuel:** how far into the race, laps remaining.
- **Weather:** track and air temperature, humidity.
- **Layout:** length, share at full throttle, braking zones, average speed; the rules era
  (2018–21, 2022–25, 2026 on).
- **Qualifying and practice:** the team's and driver's gap to pole, grid position, the
  field's and the team's long-run and sprint pace and wear.
- **In-race only:** position, the last clean lap, the stint's median, laps since the
  last clean lap, gaps ahead and behind, traffic, restarts, blue flags.

Optional **layers** are added to any set by suffix. Each was scored before it was kept:

| Layer | Adds | In the default |
| --- | --- | --- |
| `_cars` / `_shape` | Each team's straight-line and corner speed against the field; the track's corner mix | pre-race `_cars`, in-race `_shape` |
| `_rel` | Qualifying gaps in units of the weekend's spread | in-race |
| `_street` | Permanent, semi-street or street circuit | in-race |
| `_upg` | Parts declared new at this race and this season (2024 on) | in-race |
| `_specs` | Engine maker, works engine, suspension, gearbox | no |
| `_team` | The team's race form and the team model's prediction | no |
| `_mate` | The driver against the teammate; in-race, the teammate's laps so far | in-race |
| `_energy`, `_ers` | Battery use: clipping, lift and coast, deployment, power-unit age and energy rules (2026) | no |
| `_wx` | Detailed weather: rain, cloud, sun, wind along the lap | no |
| `_field` | How the whole field's laps and sectors are drifting over the last five minutes | in-race |
| `_wet` | Tyre type, rain, the driver's last lap dry or wet | wet model |
| `_m4` | The weekend pace model's estimate after the last session | no |

## Training

Gradient-boosted trees (scikit-learn `HistGradientBoostingRegressor`, absolute-error
loss), trained on clean racing laps. Settings were tuned on 2022–23 against
over-fitting (`pace.TUNED`): the pre-race model needs large leaves (at least 1,000
laps) and a strong penalty, because it has few distinct rows a weekend.

```bash
f1t-pace build --curated data/curated --out data/features/pace_laps.parquet
f1t-pace train --data data/features --model-dir models/pace --test-seasons 2021
```

Full runs go to ECS Fargate through `scripts/decision_ladder.py` or `cli/fargate.py`;
see [evaluation](evaluation.md).

## How well it does

Average miss per lap, scored walk-forward (each race predicted from earlier races only):

| | 2020–21 | 2022–23 | 2024–25 | 2026 |
| --- | --- | --- | --- | --- |
| In-race | 0.439 s | 0.420 s | 0.384 s | 0.432 s (rounds 7–23) |
| Repeating the driver's last lap | | | 0.460 s | 0.535 s |
| Pre-race | 0.856 s | 1.050 s | 0.849 s | 0.983 s |

- In 2026 the in-race model beat repeating the last lap in all 17 races it had not
  seen, by about 0.10 s a lap (19 %).
- On wet laps (2020–25) the wet model misses by 1.66 s, against 8.7 s for the dry model
  and about 1.4 s for repeating the last lap.
- Most of the in-race error is on laps that are not clean racing: restarts, traffic,
  pit laps. Sudden rain is the worst case for every method.
