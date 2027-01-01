"""M1, the track prior: the "before any running" card for a race, from earlier races
only. Writes output/prior/<event>.json.

    python scripts/track_prior.py 2026-04      # one event
    python scripts/track_prior.py              # 2026 rounds 1-4

Needs scripts/weekend_pace.py, scripts/tyre_wear.py and scripts/qualifying_sim.py run
first (their outputs are read here).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from f1telemetry.models import prior, qualifying, strategy, weekend

OUT = Path("output/prior")
CURATED = Path("data/curated")


def main(events_wanted: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet("data/features/pace_laps.parquet")
    lay = pd.read_parquet(CURATED / "event_layouts")[
        ["season", "round", "layout_id"]
    ].drop_duplicates()
    lay["event"] = lay["season"].astype(str) + "-" + lay["round"].astype(int).map("{:02d}".format)
    m4 = pd.read_parquet("output/weekend/predictions.parquet")
    m4 = m4[m4["after"] == "before"][["event", "team", "predicted"]]
    # races M4 has not scored yet (2026 round 4 on): its "before" input, form, as it is
    form = weekend.form(weekend.race_pace(table))[["event", "team", "form"]].dropna()
    form = form[
        ~form.set_index(["event", "team"]).index.isin(m4.set_index(["event", "team"]).index)
    ]
    m4 = pd.concat([m4, form.rename(columns={"form": "predicted"})], ignore_index=True)
    ev = weekend.evidence(CURATED)
    qt = qualifying.table(ev, lay[["event", "season", "round"]])
    wear_ev = pd.read_parquet("output/tyres/race_wear.parquet")
    pits, st = strategy.pit_loss(CURATED), strategy.stints(CURATED, table)
    sc = strategy.safety_car_rate(CURATED)
    # race length: the scheduled laps, from the last time here if this race has not run
    laps = table.groupby("event")["lap_number"].max()
    for event in events_wanted:
        me = lay[lay["event"] == event].iloc[0]
        same = lay[(lay["layout_id"] == me["layout_id"]) & (lay["event"] < event)]
        n = int(laps.get(event, laps.reindex(same["event"]).dropna().iloc[-1] if len(same) else 57))
        c = prior.card(event, lay, m4, qt, wear_ev, pits, st, sc, n)
        (OUT / f"{event}.json").write_text(json.dumps(c, indent=2, default=float))
        best = c["plans"][0]
        print(
            event,
            c["layout"],
            "best:",
            best["plan"],
            best["stop_laps"],
            "wear",
            c["wear_s_per_lap"],
        )


if __name__ == "__main__":
    main(sys.argv[1:] or [f"2026-{r:02d}" for r in range(1, 5)])
