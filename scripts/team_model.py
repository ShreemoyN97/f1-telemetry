"""Score the team-level pace model (f1telemetry.models.teams) on the three test periods.

    .venv/bin/python scripts/team_model.py

Small: about 1,750 rows and linear models, seconds of one CPU core. Writes
output/team_model/results.json (every model and baseline on every period) and
predictions.parquet (each team at each test race, with the ridge model's parts).
"""

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

from f1telemetry.models import teams as tm  # noqa: E402

PERIODS = {"2020-21": [2020, 2021], "2022-23": [2022, 2023], "2024-25": [2024, 2025]}
OUT = Path("output/team_model")
MODELS = {
    "ridge": lambda: tm.Ridge(alpha=10.0),
    "ridge_strong": lambda: tm.Ridge(alpha=100.0),
    "boosted": tm.boosted,
}


def main():
    laps = pd.read_parquet("data/features/pace_laps.parquet")
    teams = tm.build_teams(laps[laps["season"] <= 2025])
    OUT.mkdir(parents=True, exist_ok=True)
    teams.to_parquet(OUT / "teams.parquet", index=False)
    print(len(teams), "team-races,", teams[["season", "round"]].drop_duplicates().shape[0], "races")
    results, kept = [], []
    base = tm.baselines(teams)
    for period, seasons in PERIODS.items():
        b = base[base["season"].isin(seasons)]
        for name in ("zero", "last_race", "season_so_far"):
            results.append(
                {
                    "period": period,
                    "model": f"baseline: {name}",
                    "features": "",
                    **tm.score(b, name),
                }
            )
        for fs, cols in tm.FEATURE_SETS.items():
            for model, make in MODELS.items():
                p = tm.walk_forward(teams, cols, seasons, make)
                results.append({"period": period, "model": model, "features": fs, **tm.score(p)})
                if model == "ridge" and fs == "all":
                    kept.append(p.assign(period=period))
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    pd.concat(kept).to_parquet(OUT / "predictions.parquet", index=False)
    table = pd.DataFrame(results).pivot_table(
        index=["model", "features"], columns="period", values="mae_pct"
    )
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
