# The race weekend models (M1–M9)

Each model answers one question a team asks at a point in the race weekend. They are
numbered in the order the weekend uses them. M8 is the lap model, described in
[lap-model.md](lap-model.md).

| Model | When | Question | Module | Run by |
| --- | --- | --- | --- | --- |
| M1 Track prior | Before any running | What usually happens here? | `models/prior.py` | `scripts/track_prior.py` |
| M2 Upgrade check | After the weekend | Did the new parts make the car faster? | `models/upgradecheck.py` | `scripts/upgrade_check.py` |
| M3 Run planner | Before practice | What should practice be spent on? | `models/planner.py` | `scripts/run_planner.py` |
| M4 Weekend pace | After each session | How fast is each team in the race? | `models/weekend.py` | `scripts/weekend_pace.py`, `scripts/m4_prerace.py` |
| M5 Tyre wear | From practice | How much does each compound lose per lap? | `models/tyres.py` | `scripts/tyre_wear.py` |
| M6 Qualifying | Before qualifying | Who is on pole, and by how much? | `models/qualifying.py` | `scripts/qualifying_sim.py` |
| M7 Strategy | Before the race | One stop or two, and when? | `models/strategy.py` | `scripts/strategy_sim.py` |
| M8 Lap model | During the race | What will the next lap be? | `models/pace.py` | `f1t-pace` |
| M9 Debrief | After the race | Where did the lap model miss, and why? | `models/debrief.py` | `scripts/debrief.py` |

Each is scored walk-forward against a simple rule a team could use without it. The
figures below are for 2020–21 / 2022–23 / 2024–25 / 2026, model first, rule second.

## M1 Track prior

Before any running: team pace, qualifying form, tyre wear, pit loss, safety-car rate and
the best plans at this circuit, from earlier visits. A "track suitability" term (a team's
gap to its form the last time here) fitted near zero in every season and is left out.

## M2 Upgrade check

For each team and weekend with declared performance parts: the change in race and
qualifying pace against its noise, labelled *worked*, *slower* or *unclear*. Three or
more parts made a car about 0.15 % quicker in the race (90 % range 0.02–0.30 %) and
0.11 % in qualifying, against weekends without parts. Declarations exist from 2024.

## M3 Run planner

The practice programme: qualifying simulations first, then long runs on the compounds
whose wear could change the race plan. Built on the measured value of practice, found
by taking it out of the other models:

- qualifying simulations cut M6's miss from 0.60 to 0.52 % (2022–23), 0.43 to 0.40 %
  (2024–25), and 0.79 to 0.44 % with 2026's new cars;
- long runs cut M5's wear miss on the medium and soft, but not on the hard.

## M4 Weekend pace

Each team's race pace after each session, and the field's. It weights history against
the weekend's running, fitted on earlier seasons: history carries about 67 % after FP1,
50 % after FP2 and 40 % after FP3 and qualifying. One-lap running counts for more than
long runs.

- Team miss after qualifying: 0.41 / 0.35 / 0.45 / 0.47 s a lap, against 0.46 / 0.38 /
  0.50 / 0.76 from history alone. Whole 2026 season: 0.50 s before running, 0.38 s after
  qualifying.
- The field's race pace also uses the last race on the layout, track temperature against
  practice, lap length and speed: 0.85 / 0.81 / 0.73 / 0.62 s, against 0.80 / 0.95 / 0.94
  / 0.69 for practice long runs as they are.
- Used as an input to the pre-race lap model (`_m4`) it helped in 2026 but not in
  2020–25, so it is not in the default.

## M5 Tyre wear

Fits, per race, lap time = driver + fuel × lap + compound offset + wear × tyre age over
clean racing laps. Pit stops separate fuel (about 0.058 s a lap quicker) from wear
(0.04–0.05 s a lap); where a race cannot tell them apart, the typical fuel figure is used.

- Miss: 29.0 / 31.3 / 26.9 / 18.4 ms a lap of tyre age, against 30.6 / 39.2 / 28.9 / 25.1
  for the compound's usual figure. Whole 2026 season: 30.8 against 36.1.
- Per-team wear changed nothing: teams differ in wear less than a race can measure.

## M6 Qualifying

Each team's gap to pole and the order, blending the last practice's and the weekend's
one-lap gaps, sprint qualifying and form.

- Gap to pole missed by 0.46 / 0.52 / 0.40 %, against 0.57 / 0.60 / 0.42 for form alone.
- Pole team right in 69 / 65 / 56 % of races, against 54 / 42 / 52 for the fastest in
  practice. Whole 2026 season: 0.36 %, pole team right in 52 %.

## M7 Strategy

Times every one- and two-stop plan lap by lap, from M5's wear, the pit loss at the
layout (in-lap plus out-lap against two green laps) and the longest stints run there;
gives the best plan and its stop window.

- Stop count right in 41 / 47 / 50 / 67 % of races, against 38 / 40 / 49 / 67 % for
  "as last time here". Whole 2026 season: 65 % of 20 dry races.
- It picks one stop more often than the front of the field does (87 of 115 races
  against 53): safety cars, tyre cliffs and track position are not simulated. Both a
  tyre cliff and a safety-car discount on pit loss were tried; each helped one period
  and hurt another.

## M9 Debrief

After a race: where the lap model missed, in plain words. It splits the misses by team,
compound, tyre age, part of the race, traffic and battery use, reports a group as a
finding when it misses by at least 0.05 s a lap more than the race (or leans one way by
0.10 s) over 40 laps or more, and labels the worst single laps with their likeliest cause.
