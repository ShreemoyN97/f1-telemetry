"""M4, the weekend pace update: build every weekend's session snapshots, score the blend
season by season, and write the results and the weights (history's share after each
session) to output/weekend/.

    python scripts/weekend_pace.py

2026 is scored on every round (rounds 4-23 were held back until the 2026 test ended).
Small fits (one ridge per snapshot type and season), so this runs on the laptop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import weekend

OUT = Path("output/weekend")
TABLE = Path("data/features/pace_laps.parquet")
LAST_2026_ROUND = 23  # the whole season, now that the 2026 test is done
ORDER = ["before", "FP1", "FP2", "FP3", "Q"]
SPRINT = ["sprint:before", "sprint:FP1", "sprint:SQ", "sprint:SS", "sprint:S", "sprint:Q"]


def period(season: pd.Series) -> np.ndarray:
    return np.select(
        [season <= 2021, season <= 2023, season <= 2025],
        ["2020-21", "2022-23", "2024-25"],
        f"2026 r1-{LAST_2026_ROUND}",
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(TABLE)
    snap = weekend.build("data/curated", table)
    snap = snap[~((snap["season"] == 2026) & (snap["round"] > LAST_2026_ROUND))]
    preds, weights = weekend.walk_forward(snap, range(2020, 2027))
    preds["lap_s"] = preds["reference_ms"] * preds["field_ratio"] / 1000
    preds["miss_s"] = (preds["predicted"] - preds["team_delta"]).abs() * preds["lap_s"]
    preds["history_miss_s"] = (preds["form"].fillna(0) - preds["team_delta"]).abs() * preds["lap_s"]
    preds["period"] = period(preds["season"])
    preds.to_parquet(OUT / "predictions.parquet", index=False)
    scores = preds.groupby(["kind", "period"])[["miss_s", "history_miss_s"]].mean()
    scores = scores.unstack("period").reindex([*ORDER, *SPRINT]).dropna(how="all")
    scores.round(3).to_csv(OUT / "scores.csv")
    shares = weekend.history_share(weights)
    shares.round(3).to_csv(OUT / "weights.csv", index=False)
    summary = {
        "miss_s": scores["miss_s"].round(3).to_dict(orient="index"),
        "history_only_miss_s": scores["history_miss_s"].round(3).to_dict(orient="index"),
        "history_share": shares.groupby("kind")["history_share"].median().round(2).to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(scores.round(3).to_string())
    print(shares.groupby("kind")["history_share"].median().round(2).to_string())


if __name__ == "__main__":
    main()
