"""M3, the practice run planner: which running this weekend would teach the most.

Measured on 2020-26 (walk-forward, by removing practice from the models):

- qualifying simulations in practice cut M6's qualifying-gap miss from 0.60 to 0.52 %
  (2022-23), 0.43 to 0.40 % (2024-25) and 0.79 to 0.44 % in 2026's new cars;
- long runs cut M5's wear miss on the medium (31.4 to 27.9 ms a lap of tyre age) and
  the soft (43.2 to 39.3), but not on the hard (17.9 to 19.7): hard wear is steady
  enough that its usual figure and the last race here already hold it;
- in M4, one-lap running carries about 0.3-0.5 of a team's pace estimate after each
  session, long runs about 0.1.

The plan: qualifying simulations first, then long runs on the compounds whose wear
matters most to this race's strategy. A compound matters when being wrong about its
wear by its usual miss would change the best plan: the race time lost by racing the
plan chosen now if the wear turns out that far off (regret), times how much long runs
improve that compound's wear estimate.
"""

from __future__ import annotations

from f1telemetry.models import strategy

WEAR_MISS = {"HARD": 0.018, "MEDIUM": 0.031, "SOFT": 0.043}  # s, M5 without practice
PRACTICE_GAIN = {"HARD": 0.0, "MEDIUM": 0.11, "SOFT": 0.09}  # share of that miss removed
QUALI_SIM_NEW_ERA_GAIN = 0.44  # share of M6's miss removed in 2026
QUALI_SIM_GAIN = 0.08  # in settled rules, 2022-25 average


def regret(p: dict, laps: int, tyre: str) -> float:
    """Race time (s) lost, on average over wear too low or too high by its usual miss,
    by racing today's best plan instead of the one that wear would have chosen."""
    chosen = strategy.best_plans(laps, p).iloc[0]
    plan = tuple(chosen["plan"].split("-"))
    lost = []
    for sign in (-1, 1):
        q = {**p, "wear": {**p["wear"], tyre: max(0.0, p["wear"][tyre] + sign * WEAR_MISS[tyre])}}
        best = strategy.best_plans(laps, q).iloc[0]["time_s"]
        mine = strategy.race_time(plan, tuple(chosen["stop_laps"]), laps, q)
        lost.append(mine - best)
    return float(sum(lost) / 2)


def plan(p: dict, laps: int, new_era: bool = False) -> dict:
    """The run programme for a weekend, from the strategy inputs (strategy.inputs)."""
    compounds = []
    for tyre in strategy.TYRES:
        r = regret(p, laps, tyre)
        compounds.append(
            {"tyre": tyre, "regret_s": round(r, 2),
             "value_s": round(r * PRACTICE_GAIN[tyre], 2)}
        )  # fmt: skip
    compounds.sort(key=lambda c: -c["value_s"])
    quali_gain = QUALI_SIM_NEW_ERA_GAIN if new_era else QUALI_SIM_GAIN
    steps = [
        "Qualifying simulations on the soft: the biggest single gain in what the "
        f"models know (about {round(100 * quali_gain)} % of the qualifying miss)."
    ]
    for c in compounds:
        if c["value_s"] >= 0.1:
            steps.append(
                f"Long run on the {c['tyre'].lower()}: its wear could move the race plan by "
                f"{c['regret_s']:.1f} s; a long run is worth about {c['value_s']:.1f} s of that."
            )
        else:
            steps.append(
                f"The {c['tyre'].lower()} needs no long run for strategy here "
                f"(at most {c['regret_s']:.1f} s at stake)."
            )
    return {"compounds": compounds, "quali_sim_gain": quali_gain, "programme": steps}
