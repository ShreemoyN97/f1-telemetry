# 0010. The end of the 2026 feedback loop, and rounds 7-23 scored once

**Status:** accepted, December 2026 (rounds 4-6 predicted one weekend at a time, as in
0009; rounds 7-23 then scored once, with real laps only)

## Context
0009 left the feedback loop after round 3, with rounds 4-23 untouched. This record
covers rounds 4-6, the choice of defaults for the rest of the season, the one-time score
on rounds 7-23, and the weekend models run on the whole season afterwards.

## Rounds 4-6
Mean miss a clean lap, in seconds (`output/feedback/summary.md`):

| Run | R4 | R5 | R6 | R2-6, by laps |
|---|---|---|---|---|
| In-race step 13 | 0.414 | 0.602 | 0.628 | 0.502 |
| + synthetic laps, share 1 | 0.409 | 0.595 | 0.617 | 0.495 |
| + synthetic laps and live correction | 0.403 | 0.600 | **0.594** | **0.491** |
| Pre-race step 10 | 0.729 | 1.149 | 1.048 | 0.992 |
| + synthetic laps, full weight | **0.635** | **1.072** | 1.056 | **0.959** |
| Repeating the last lap | 0.487 | 0.736 | 0.647 | |

- Synthetic laps helped in-race in every round, by up to 0.011 s, and pre-race by
  0.033 s over rounds 2-6, worse only within noise in rounds 3 and 6.
- The live correction and the battery layer were better on average but not in every
  round: they stay options.
- From round 4 every version predicts too quick, more each race, as the cars'
  batteries age.

## Decision: no synthetic laps in the defaults
The owner ruled synthetic laps a training exercise, like simulation data for testing, and
not part of predicting real races. From round 7 the defaults use real laps only: in-race
step 13, pre-race step 10, and the wet model. `synthetic.py` and its runs stay, labelled,
for later experiments.

## Rounds 7-23, scored once
`scripts/holdout_2026.py` on Fargate, each race predicted from every race before it
(`output/holdout_2026/`):

| Model | Laps | Miss | Bias | Repeating the last lap |
|---|---|---|---|---|
| In-race step 13 | 15,003 | **0.432** | -0.114 | 0.535 |
| Step 13 + live correction | 15,003 | 0.431 | -0.090 | 0.535 |
| Pre-race step 10 | 15,003 | 0.983 | -0.089 | 0.534 |
| Wet model (rounds 12, 16, 20) | 633 | 1.342 | -0.708 | 4.616 |

- Step 13 beats repeating the last lap in all 17 races, by 0.10 s a lap (19 %), the same
  margin as in rounds 1-6: it holds up on races it never saw.
- The live correction is worse in 9 of 17 races: it stays an option.
- Pre-race holds at 0.98 s a lap and no longer predicts too slow.

## The weekend models on the whole season
With the test done, M1-M7 were run on every 2026 round (the scripts' `LAST_2026_ROUND`
is now 23):

| Model | 2026, whole season |
|---|---|
| M4 Weekend pace | Team miss 0.50 s a lap before running, 0.38 s after qualifying |
| M5 Tyre wear | 30.8 ms a lap of tyre age, against 36.1 for the compound's usual figure |
| M6 Qualifying | Gap to pole missed by 0.36 %; pole team right in 52 % of races |
| M7 Strategy | Stop count right in 65 % of 20 dry races |

Earlier seasons' results are unchanged, as they should be: each race only learns from
races before it. M2 pools every season, so its summary moved slightly.

## Consequences
- The dashboard and the chat agent (0011) show every 2026 round: the lap predictions
  come from the feedback loop for rounds 1-6 and from the holdout run for rounds 7-23.
- Five wet or rain-hit races (Turkey 2020, Belgium and Russia 2021, Japan 2022, Brazil
  2024) have no in-race predictions: step 13 covers dry running.
