"""M5, tyre wear: measure each race's wear per compound, predict it from what was known
before the race, and score that season by season. Results in output/tyres/.

    python scripts/tyre_wear.py

2026 is scored on every round (4-23 were held back until the 2026 test ended). Small
fits, so this runs on the laptop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import tyres

OUT = Path("output/tyres")
LAST_2026_ROUND = 23  # the whole season, now that the 2026 test is done


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet("data/features/pace_laps.parquet")
    wear, races = tyres.race_wear(table)
    ev = tyres.evidence("data/curated", table, wear)
    ev.to_parquet(OUT / "race_wear.parquet", index=False)
    races.to_parquet(OUT / "race_fuel.parquet", index=False)
    scored = ev[~((ev["season"] == 2026) & (ev["round"] > LAST_2026_ROUND))]
    p = tyres.walk_forward(scored, range(2020, 2027))
    p["period"] = np.select(
        [p["season"] <= 2021, p["season"] <= 2023, p["season"] <= 2025],
        ["2020-21", "2022-23", "2024-25"],
        f"2026 r1-{LAST_2026_ROUND}",
    )
    p.to_parquet(OUT / "predictions.parquet", index=False)
    miss = p[["predicted", "base_mean"]].sub(p["wear"], axis=0).abs() * 1000
    scores = miss.groupby(p["period"]).mean().round(1)
    scores.to_csv(OUT / "scores.csv")
    summary = {
        "miss_ms_per_lap": scores.to_dict(orient="index"),
        "wear_s_per_lap_median": ev.groupby("tyre")["wear"].median().round(3).to_dict(),
        "fuel_s_per_lap_median": round(float(races["fuel"].median()), 3),
        "races": len(races),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(scores.to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
