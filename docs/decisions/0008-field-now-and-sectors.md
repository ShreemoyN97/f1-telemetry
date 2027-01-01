# 0008. The field right now, and predicting each sector

**Status:** accepted, December 2026 (chosen overnight under the owner's standing
instruction to pick the better option on the evidence; to be reviewed)

## Context
After 0007 the detailed weather report (`src/f1telemetry/processing/trackgeo.py`,
`src/f1telemetry/ingestion/weather.py`) placed every layout on OpenStreetMap (39 layouts, within
0.6-3.2 m) and fetched 15-minute model weather at each sector's midpoint. As lap
features (the `_wx` layer) it added nothing: wet laps are already left out, wind against
the car mostly cancels over a lap, and the in-race model already sees recent laps. The
per-sector wind belongs to sector times, so sectors were tried next
(`src/f1telemetry/models/sectors.py`), on 2020-21, 2022-23 and 2024-25 only (2026 is spent).

- **The field right now** (the `_field` layer): from the field's laps finished in the
  five minutes before a lap starts, the median change of the lap and of each sector
  against that car's stint so far: the track evolving, wind turning, a line drying.
- **By sector** (`--target sectors`): each sector's time against the weekend's own
  sector split (from practice and qualifying push laps), predicted with the lap's
  features plus that sector's headwind, crosswind and field drift, then added up.

| In-race, s a lap, identical laps | 2020-21 | 2022-23 | 2024-25 |
|---|---|---|---|
| Step 12 (0006), three seeds | 0.450-0.451 | 0.444-0.446 | 0.403-0.405 |
| + field now (one seed) | 0.437 | 0.428 | 0.391 |
| By sector (one seed) | 0.444 | 0.428 | 0.389 |
| Field now, by sector, three seeds | 0.439 | 0.420 | 0.383-0.384 |

The worst of step 13's seeds beats the best of step 12's in every period, by 0.011 to
0.024 s a lap, the largest gain since the car layer. On 2020-21 the field alone, by lap,
is 0.0014 s better than by sector, within noise.

## Decision
- **In-race default:** `in_race_context_shape_rel_street_upg_mate_field`, predicted by
  sector (`pace.DEFAULT_TARGET`), with 0005's tuned settings: ladder step 13.
- **Pre-race default** stays step 10 (the field right now does not exist before the race).
- Wet laps stay out of the default; see below.

## Wet laps: a model of their own, chosen lap by lap
Wet laps (`wet_clean`: green, on intermediates or wets or in rain, within 150% of pole;
10,251 laps, 4,133 in the test races) are scored on their own; the dry headline stays on
clean dry laps. The step 13 model misses them by 8.7 s a lap: it never learns wet pace.
Mixed races are the hard case (a drying track, intermediates against slicks, a shower in
one part), so the wet laps were tried several ways, each scored on dry-race laps,
crossover laps (slicks in a race that had wet running) and wet laps
(`scripts/chooser.py`):

- a track-wetness level, as a degree, not a switch: the field's share of laps on
  intermediates and on full wets in the last five minutes, rain in the last 30 and 60
  minutes, and the field's laps against each car's lap before (drying or wetter);
- one model of every lap with the wetness level, against pole and against the driver's
  last lap;
- a wet model of wet laps only, against the driver's last lap (`--target vs_last_lap`,
  `pace.LastLapAnchored`): what is left to learn in the wet is the change from one lap
  to the next;
- a chooser blending the dry and wet models by the wetness level, fitted on earlier
  races only; and a rule choosing one model lap by lap from the car's tyres and rain.

| s a lap, 2020-25 | Dry races (99.7k) | Crossover (10.4k) | Wet (4.1k) |
|---|---|---|---|
| Step 13 alone | 0.390 | 0.618 | 8.66 |
| One model, against pole | 0.400 | 0.652 | 2.30 |
| One model, against the last lap | 0.394 | 0.620 | 1.69 |
| Chooser (blend by wetness) | 0.391 | 0.622 | 2.45 |
| **Rule: wet model on wet tyres or in rain, else step 13** | **0.390** | **0.618** | **1.66** |

On the 3,953 wet laps with an earlier lap to go on, the wet model misses by 1.28 s
against 1.38 s for repeating the driver's last lap (better in every season but 2020,
which had the fewest wet races to learn from). The largest misses are sudden rain, as at
Monaco 2023, laps 56-57 (about 22 s for every method).

**Decided:** wet laps use `pace.WET_MODEL` (the in-race features with `_field` and
`_wet`, trained on wet laps only, against the last lap, tuned settings), chosen lap by
lap by `pace.wet_lap`: each car's own tyre choice is the best live sign of how wet its
line is, and the wet model reads the degree of wetness from the rest. One model against
the last lap is the runner-up, within 0.03 s everywhere, if one model is ever wanted.

## Also tried, not adopted
Each on 2020-25; step 13's three seeds span about 0.001 s a lap, so a change has to beat
that in every period.

| s a lap | 2020-21 | 2022-23 | 2024-25 | Why not |
|---|---|---|---|---|
| Step 13 (three seeds) | 0.4385-0.4388 | 0.4197-0.4204 | 0.3832-0.3844 | |
| Smaller leaves, 100 laps (three seeds) | 0.4382-0.4386 | 0.4152-0.4189 | 0.3833-0.3845 | better in 2022-23 only |
| Field window 2 minutes | 0.4364 | 0.4177 | 0.3836 | level in 2024-25 |
| Field window 10 minutes | 0.4398 | 0.4201 | 0.3853 | worse |
| Two-minute drift beside five (`_field2`) | 0.4370 | 0.4184 | 0.3835 | level in 2024-25 |
| Pre-race step 10 by sector | 0.8606 | 1.0655 | 0.8458 | against 0.856, 1.050, 0.849: mixed |

## Consequences
- An in-race prediction needs the field's laps of the last five minutes and every
  sector time; the lap table carries `share_s{k}`, `s{k}_ratio` and the field columns.
- Training a sector model takes three rows a lap, about twice as long on Fargate.
- 2026 has not been scored with step 13 and will not be: 0007's 2026 figures stand for
  step 12.
