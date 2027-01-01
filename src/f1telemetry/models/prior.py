"""M1, the track prior: what to expect at a race before any car has run there.

It gathers, for one event and from earlier races only, what the other models say with
no running yet:

- team pace in the race against the field (M4's "before" snapshot: form);
- each team's qualifying form (M6's form);
- each compound's wear (M5 without practice: the compound's usual wear moved by the last
  race on this layout);
- pit loss, longest stints and the safety-car rate here, and the plan M7 picks from them.

Tested and left out: the team's gap to its form the last time at this layout (track
suitability). Its weight fits near zero in every season, 2020-26: how a car suited a
track last year says little once the cars have changed.
"""

from __future__ import annotations

import pandas as pd

from f1telemetry.models import strategy, tyres


def card(
    event: str,
    events: pd.DataFrame,
    m4_before: pd.DataFrame,
    quali_form: pd.DataFrame,
    wear_ev: pd.DataFrame,
    pits: pd.DataFrame,
    stints: pd.DataFrame,
    safety: pd.DataFrame,
    laps: int,
) -> dict:
    """The prior for one event. events: event, season, round, layout_id in race order;
    m4_before: M4 rows for after == "before"; quali_form: event, team, form (M6);
    wear_ev: tyres.evidence rows; pits, stints, safety: strategy's tables."""
    events = events.sort_values(["season", "round"]).reset_index(drop=True)
    i = int(events.index[events["event"] == event][0])
    me = events.iloc[i]
    before = events.iloc[:i]
    teams = m4_before[m4_before["event"] == event][["team", "predicted"]]
    teams = teams.rename(columns={"predicted": "race_delta"})
    q = quali_form[quali_form["event"] == event][["team", "form"]]
    teams = teams.merge(q.rename(columns={"form": "quali_gap"}), on="team", how="outer")
    known = wear_ev[wear_ev["event"].isin(set(before["event"])) | (wear_ev["event"] == event)]
    known = known.assign(practice=known["practice"].where(known["event"] != event))
    known = known.assign(wear=known["wear"].where(known["event"] != event))
    wp = tyres.walk_forward(known, [me["season"]], min_seasons=1)
    wear = wp[wp["event"] == event].set_index("tyre")["predicted"].to_dict()
    history = strategy.prior_tables(before, wear_ev, pits, stints)
    past = before[["event", "layout_id"]].merge(safety, on="event")
    here = past[past["layout_id"] == me["layout_id"]]["safety_car"]
    rate = float(here.mean()) if len(here) else float(past["safety_car"].mean())
    p = strategy.inputs(event, me["layout_id"], wear, history, rate)
    plans = strategy.best_plans(laps, p).groupby("stops").head(1)  # best one- and two-stop
    return {
        "event": event,
        "layout": me["layout_id"],
        "laps": int(laps),
        "inputs": {k: v for k, v in p.items()},
        "teams": teams.sort_values("race_delta").round(5).to_dict(orient="records"),
        "wear_s_per_lap": {k: round(v, 4) for k, v in p["wear"].items()},
        "pit_loss_s": round(p["pit_loss"], 2),
        "safety_car_rate": round(rate, 2),
        "plans": [
            {
                "plan": r["plan"],
                "stops": int(r["stops"]),
                "stop_laps": list(r["stop_laps"]),
                "window": [list(w) for w in r["window"]],
                "gap_s": round(float(r["gap_s"]), 1),
            }
            for _, r in plans.iterrows()
        ],  # fmt: skip
    }
