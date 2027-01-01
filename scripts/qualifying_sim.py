"""M6, the qualifying predictor, scored season by season: each team's gap to pole from
practice, sprint qualifying and form. Results in output/qualifying/.

    python scripts/qualifying_sim.py

2026 is scored on every round. Small fits: runs on the laptop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import qualifying, weekend

OUT = Path("output/qualifying")
LAST_2026_ROUND = 23  # the whole season, now that the 2026 test is done


def _period(season: pd.Series) -> np.ndarray:
    return np.select(
        [season <= 2021, season <= 2023, season <= 2025],
        ["2020-21", "2022-23", "2024-25"],
        f"2026 r1-{LAST_2026_ROUND}",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = weekend.evidence("data/curated")
    events = pd.read_parquet("data/curated/event_layouts")[["season", "round"]].drop_duplicates()
    events["event"] = (
        events["season"].astype(str) + "-" + events["round"].astype(int).map("{:02d}".format)
    )
    t = qualifying.table(ev, events)
    t = t[~((t["season"] == 2026) & (t["round"] > LAST_2026_ROUND))]
    p = qualifying.walk_forward(t, range(2020, 2027))
    p["period"] = _period(p["season"])
    p.to_parquet(OUT / "predictions.parquet", index=False)
    miss = p[["predicted", "base_practice", "base_form"]].sub(p["gap"], axis=0).abs() * 100
    gaps = miss.groupby(p["period"]).mean().round(3)
    o = qualifying.order_scores(p)
    o["period"] = _period(o["season"])
    order = o.groupby("period").mean(numeric_only=True).drop(columns="season").round(2)
    gaps.to_csv(OUT / "gap_miss_pct.csv")
    order.to_csv(OUT / "order.csv")
    (OUT / "summary.json").write_text(
        json.dumps(
            {"gap_miss_pct": gaps.to_dict(orient="index"), "order": order.to_dict(orient="index")},
            indent=2,
        )
    )
    print(gaps.to_string())
    print(order.to_string())


if __name__ == "__main__":
    main()
