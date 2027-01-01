"""M7, the race strategy simulator, tested on past dry races: does its fastest plan
match what the front of the field did, and does its stop window hold their stops?

    python scripts/strategy_sim.py

For each dry race of 2020-26, only earlier races feed it: M5's
predicted wear (fitted on earlier seasons), compound offsets, pit loss and stint lengths
from earlier races. Against it: the top ten finishers' most common number of stops and
their first-stop laps. Results in output/strategy/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace, strategy, tyres

OUT = Path("output/strategy")
CURATED = Path("data/curated")
LAST_2026_ROUND = 23  # the whole season, now that the 2026 test is done


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet("data/features/pace_laps.parquet")
    ev = pd.read_parquet("output/tyres/race_wear.parquet")  # scripts/tyre_wear.py
    ev = ev[ev["wear"].between(*tyres.PLAUSIBLE)]
    scored = ev[~((ev["season"] == 2026) & (ev["round"] > LAST_2026_ROUND))]
    predicted = tyres.walk_forward(scored, range(2020, 2027))
    pits = strategy.pit_loss(CURATED)
    st = strategy.stints(CURATED, table)
    sc = strategy.safety_car_rate(CURATED)
    events = ev.drop_duplicates("event")[["event", "season", "round", "layout_id"]]
    events = events.sort_values(["season", "round"]).reset_index(drop=True)
    results = pace._read(CURATED, "drivers", session_type="race")
    results["event"] = results["session_id"].str.rsplit("-", n=1).str[0]
    top10 = results[pd.to_numeric(results["position"], errors="coerce") <= 10]
    wet = table[table["compound"].isin(["INTERMEDIATE", "WET"])]["event"].unique()
    race_laps = table.groupby("event")["lap_number"].max()

    rows = []
    for i, e in events.iterrows():
        if e["season"] < 2020 or e["event"] in wet or e["event"] not in race_laps:
            continue
        if e["season"] == 2026 and e["round"] > LAST_2026_ROUND:
            continue
        mine = predicted[predicted["event"] == e["event"]]
        if mine.empty:
            continue
        history = strategy.prior_tables(events.iloc[:i], ev, pits, st)
        wear = mine.set_index("tyre")["predicted"].to_dict()
        past = events.iloc[:i][["event", "layout_id"]].merge(sc, on="event")
        rate = past[past["layout_id"] == e["layout_id"]]["safety_car"].mean()
        rate = float(rate) if pd.notna(rate) else float(past["safety_car"].mean())
        p = strategy.inputs(e["event"], e["layout_id"], wear, history, rate)
        laps = int(race_laps[e["event"]])
        plans = strategy.best_plans(laps, p)
        best = plans.iloc[0]
        front = st[st["event"] == e["event"]].merge(
            top10[["event", "driver"]], on=["event", "driver"]
        )
        if front.empty:
            continue
        stops = front.drop_duplicates("driver")["stops"]
        first = front[(front["stint"] == 2)]["first_lap"] - 1
        one_stop = plans[plans["stops"] == 1].iloc[0] if (plans["stops"] == 1).any() else None
        lo, hi = one_stop["window"][0] if one_stop is not None else (np.nan, np.nan)
        ones = front[(front["stops"] == 1) & (front["stint"] == 2)]["first_lap"] - 1
        rows.append(
            {
                "event": e["event"],
                "season": e["season"],
                "laps": laps,
                "best_plan": best["plan"],
                "best_stops": int(best["stops"]),
                "two_stop_gap_s": float(
                    plans[plans["stops"] == 2]["gap_s"].min()
                    - plans[plans["stops"] == 1]["gap_s"].min()
                ),
                "front_stops": int(stops.mode().iloc[0]),
                "front_stops_share": float((stops == stops.mode().iloc[0]).mean()),
                "one_stop_lap": one_stop["stop_laps"][0] if one_stop is not None else np.nan,
                "window_lo": lo,
                "window_hi": hi,
                "front_one_stop_median": float(ones.median()) if len(ones) else np.nan,
                "front_one_stop_in_window": float(ones.between(lo - 2, hi + 2).mean())
                if len(ones)
                else np.nan,
                "front_first_stop_median": float(first.median()) if len(first) else np.nan,
                "pit_loss_s": p["pit_loss"],
                "safety_car_rate": rate,
            }
        )
    r = pd.DataFrame(rows)
    r["period"] = np.select(
        [r["season"] <= 2021, r["season"] <= 2023, r["season"] <= 2025],
        ["2020-21", "2022-23", "2024-25"],
        f"2026 r1-{LAST_2026_ROUND}",
    )
    r["stops_right"] = r["best_stops"] == r["front_stops"]
    r["one_stop_lap_miss"] = (r["one_stop_lap"] - r["front_one_stop_median"]).abs()
    # a simple rule to beat: the same number of stops as last time at this layout
    r = r.merge(events[["event", "layout_id"]], on="event")
    r = r.sort_values(["season", "event"])
    r["last_time_stops"] = r.groupby("layout_id")["front_stops"].shift()
    r["last_time_right"] = (r["last_time_stops"] == r["front_stops"]).where(
        r["last_time_stops"].notna()
    )
    r.to_parquet(OUT / "backtest.parquet", index=False)
    summary = (
        r.groupby("period")
        .agg(
            races=("event", "size"),
            stops_right=("stops_right", "mean"),
            last_time_right=("last_time_right", "mean"),
            one_stop_lap_miss=("one_stop_lap_miss", "median"),
            in_window=("front_one_stop_in_window", "mean"),
        )
        .round(2)
    )
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string())
    print(r["best_stops"].value_counts().to_dict(), r["front_stops"].value_counts().to_dict())
    (OUT / "summary.json").write_text(json.dumps(summary.to_dict(orient="index"), indent=2))


if __name__ == "__main__":
    main()
