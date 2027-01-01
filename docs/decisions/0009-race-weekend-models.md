# 0009. The race weekend models, the 2026 feedback loop and what was tried beside them

**Status:** accepted, December 2026 (each model scored walk-forward: fitted on earlier
seasons only; 2026 scored on rounds 1-3 only, rounds 4-23 untouched until the loop ends;
the loop's end and rounds 4-23 are in 0010)

## Context
After 0008 the lap models (in-race step 13, pre-race step 10) were the only pieces of
the race weekend board built. This record covers the rest of the board, the first three
weekends of the 2026 feedback loop, synthetic laps and the pretrained models tried
against step 13. Periods are 2020-21, 2022-23, 2024-25 and 2026 rounds 1-3.

## The models

| Model | Module | What it gives | Against the simple rule |
|---|---|---|---|
| M1 Track prior | `prior.py`, `scripts/track_prior.py` | Before any running: team pace (M4 before), qualifying form, wear, pit loss, safety-car rate, best plans | Track suitability (team's gap to form last time here) fits near zero every season: left out |
| M2 Upgrade check | `upgradecheck.py`, `scripts/upgrade_check.py` | Per team and weekend with declared performance parts: the change in race and qualifying pace against its noise; worked / slower / unclear | 3+ parts: 0.15 % quicker in the race (90 % range 0.02-0.30), 0.11 % in qualifying (0.00-0.22), against weekends without parts |
| M3 Run planner | `planner.py`, `scripts/run_planner.py` | The practice programme: qualifying simulations, then long runs on the compounds whose wear could change the race plan | Built on the measured value of practice (below) |
| M4 Weekend pace | `weekend.py`, `scripts/weekend_pace.py` | Each team's race pace after each session, and the field's | Team miss after qualifying 0.41 / 0.35 / 0.45 / 0.47 s against 0.46 / 0.38 / 0.50 / 0.76 from history alone |
| M5 Tyre wear | `tyres.py`, `scripts/tyre_wear.py` | Fuel gain, and per compound wear and offset at a race | 29.0 / 31.3 / 26.9 / 18.4 ms a lap of tyre age against 30.6 / 39.2 / 28.9 / 25.1 for the compound's usual figure |
| M6 Qualifying | `qualifying.py`, `scripts/qualifying_sim.py` | Each team's gap to pole and the order | 0.46 / 0.52 / 0.40 % against 0.57 / 0.60 / 0.42 for form; pole team right 69 / 65 / 56 % against 54 / 42 / 52 for practice |
| M7 Strategy | `strategy.py`, `scripts/strategy_sim.py` | Every one- and two-stop plan timed; the best, and its stop window | Stop count right 41 / 47 / 50 / 67 % against 38 / 40 / 49 / 67 for "as last time here" |
| M8 In-race laps | `pace.py` (0008) | Next lap, by sector | Step 13 |
| M9 Debrief | `debrief.py`, `scripts/debrief.py` | After a race: where the lap model missed most, and the worst laps with their likeliest cause | Written for 2026 rounds 1-3 |

Notes on each:

- **M4** weights history against the weekend's running per session, fitted on earlier
  seasons: history carries about 67 % after FP1, 50 % after FP2 and 40 % after FP3 and
  qualifying, as the owner expected (70:30 at FP1). One-lap running carries 0.3-0.5,
  long runs about 0.1. The field's race pace adds the last race on the layout, track
  temperature against practice, lap length and speed: 0.85 / 0.81 / 0.73 / 0.62 s
  against 0.80 / 0.95 / 0.94 / 0.69 for practice long runs as they are; worse in
  2020-21, with only two earlier seasons to learn from. Adopted for M4.
- **M4 in the pre-race model** (the `_m4` layer, or M4 as the anchor): best in 2026
  (0.953 to 0.861 s a lap, the whole-race lean from +0.61 to +0.47 s) but level or
  worse in 2020-25, and no help in 2022, the last new era's first season. Not adopted;
  the layer stays for the loop to watch. Pre-race stays step 10.
- **M5** fits, per race, lap time = driver + fuel x lap + offset + wear x tyre age over
  clean racing laps; pit stops tell fuel (median 0.058 s a lap quicker) from wear
  (0.04-0.05 s a lap). Where a race cannot tell them apart (10 of 188) the typical fuel
  figure is used. Per-team wear, from practice or earlier races, changes nothing (within
  0.5 ms in every period): teams differ in wear less than a race can measure.
- **M6** blends the last practice's and the weekend's one-lap gaps, sprint
  qualifying and form. In 2026 rounds 1-3 practice alone is slightly better (0.36 %
  against 0.39 %) on three races.
- **M7** lays the race out lap by lap from M5, pit loss at the layout (in-lap plus
  out-lap against two green laps, green stops only) and the longest stints run there.
  It picks one stop more often than the front of the field (87 of 115 races against
  53): safety cars, tyre cliffs and track position are not simulated. A tyre cliff
  (wear growing with age) and a safety-car discount on pit loss were tried and helped
  one period while hurting another: left at zero. Its one-stop lap is within 5-8 laps
  of the front runners' median.
- **M3**, measured by taking practice out of the models: qualifying simulations cut
  M6's miss from 0.60 to 0.52 % (2022-23), 0.43 to 0.40 % (2024-25) and 0.79 to 0.44 %
  in 2026's new cars; long runs cut M5's wear miss on the medium (31.4 to 27.9 ms) and
  soft (43.2 to 39.3) but not the hard (17.9 to 19.7).

## The 2026 feedback loop, rounds 1-3
Each weekend is predicted with only earlier data, then diagnosed (`scripts/feedback_loop.py`,
`output/feedback/2026-rNN/`); the owner approves fixes between weekends.

| s a lap | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| In-race step 13 | 0.450 | 0.432 | 0.375 |
| + battery layer (`_ers`) | 0.456 | **0.423** | 0.372 |
| + synthetic laps, share 1 | | 0.431 | **0.370** |
| + live correction | **0.444** | 0.438 | 0.380 |
| Pre-race step 10 | 0.870 | 1.017 | **0.970** |
| + synthetic laps, full weight | | **0.989** | 0.980 |

No version has won every round. Pre-race predicts the whole race too slow by 0.8-0.9 s
from round 2 on; neither M4 nor synthetic laps removed that. Rounds 4-6 carry the same
versions; the decision is made on all six.

## Synthetic laps (MOSTLY AI, local mode, in our own Fargate task)
Test-style runs (many runs per driver, every compound, fuel load and tyre age) generated
from each round's real laps, about 46,000 laps a round, conditioned on team, engine and
their measured pace, with wear per team and compound held from the real laps. Kept
labelled (`synthetic`, drivers `SYN-...`) and apart (`data/features/synthetic/`), never
scored. Given full weight they count one race sixty times over and hurt the in-race
model; weighted so all of them count as much as the real 2026 laps (share 1) they are
level with it. Not adopted yet; in the loop.

## Pretrained and AutoML models against step 13
On 2026 rounds 1-3 (2,403 laps): step 13 0.416 s; Chronos-2 on lap times 0.456;
Chronos-Bolt 0.459; Chronos-2 with all 74 step 13 features as covariates 0.465;
AutoGluon (LightGBM, CatBoost, XGBoost, neural net, 2 minutes a race) 0.472; repeating
the last lap 0.471; Mitra (4,000 example laps, CPU) 0.608. On 2020-25 Chronos-Bolt
misses by 0.517 / 0.471 / 0.452 against step 13 by lap 0.437 / 0.427 / 0.391: our
features add 0.04-0.08 s a lap over the best pretrained forecaster in every season.
Fine-tuning Chronos-2 waits for a GPU. Step 13 stays the default.

## Cost
AWS usage in 2026 to 31 December: $18.61, all covered by credits. This project is about
$14 of it (SageMaker $11.83 from the earlier tuning, Fargate about $1.30 for the 290
tasks of the last two days); the $5.72 of Secrets Manager belongs to another project.

## Next
Rounds 4-6 of the loop, then rounds 7-23 scored once; then the LLM layer (each model as
a tool tagged by weekend phase, engineer role and question) and the app.
