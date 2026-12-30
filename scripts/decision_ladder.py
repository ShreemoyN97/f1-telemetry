"""Re-run every model version the pace work went through, on today's code and data,
and gather the scores into one JSON file for the decisions dashboard.

Each step is one f1t-pace train run; its scores come from that run's model.json,
scores_by_race.csv and scores_by_condition.csv. Run from the repository root:
    .venv/bin/python scripts/decision_ladder.py
"""

import csv
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

OUT = Path("output/decisions")
PERIODS = {"2020-21": "2020,2021", "2022-23": "2022,2023", "2024-25": "2024,2025"}
# (order, model, step, decision, feature set, laps learned from)
STEPS = [
    (
        1,
        "pre_race",
        "First version",
        "Grid, qualifying gaps, tyres, weather, track",
        "pre_race",
        "clean",
    ),
    (
        2,
        "pre_race",
        "Anchored to long runs",
        "Predict against each weekend's practice long-run pace",
        "pre_race_anchored",
        "clean",
    ),
    (
        3,
        "pre_race",
        "Car layer",
        "Add each team's straight-line and corner speed profile",
        "pre_race_anchored_cars",
        "clean",
    ),
    (
        4,
        "pre_race",
        "Learn from clean racing laps",
        "Train only on laps free of traffic, restarts and blue flags",
        "pre_race_anchored_cars",
        "clean_racing",
    ),
    (
        1,
        "in_race",
        "First version",
        "Add the driver's last laps, gaps in the order and stint so far",
        "in_race",
        "clean",
    ),
    (
        2,
        "in_race",
        "Car layer",
        "Add each team's straight-line and corner speed profile",
        "in_race_cars",
        "clean",
    ),
    (
        3,
        "in_race",
        "Gaps on track",
        "Add the gap to the car ahead and behind at the start of the lap",
        "in_race_context",
        "clean",
    ),
    (
        4,
        "in_race",
        "Learn from clean racing laps",
        "Train only on laps free of traffic, restarts and blue flags",
        "in_race_context",
        "clean_racing",
    ),
]


def run(step, period):
    order, model, name, decision, features, train_on = step
    tag = f"{model}-{order}-{period}"
    work = OUT / "runs" / tag
    cmd = [
        ".venv/bin/f1t-pace",
        "train",
        "--data",
        "data/features",
        "--features",
        features,
        "--train-on",
        train_on,
        "--test-seasons",
        PERIODS[period],
        "--model-dir",
        str(work / "model"),
        "--output-dir",
        str(work / "output"),
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "2"}
    subprocess.run(cmd, check=True, capture_output=True, env=env)
    metrics = json.loads((work / "model" / "model.json").read_text())["walk_forward"]
    base = {
        "model": model,
        "order": order,
        "step": name,
        "decision": decision,
        "features": features,
        "train_on": train_on,
        "period": period,
    }
    summary = {
        **base,
        **{
            k: metrics[k]
            for k in (
                "model_mae_s",
                "median_mae_s",
                "last_lap_mae_s",
                "scored_laps",
                "clean_racing_model_mae_s",
                "clean_racing_last_lap_mae_s",
                "clean_racing_laps",
            )
        },
    }
    with open(work / "output" / "scores_by_condition.csv") as f:
        conditions = [
            {
                **base,
                "condition": r["lap_condition"],
                "model_mae_s": float(r["model"]),
                "last_lap_mae_s": float(r["last_lap"]),
                "laps": int(r["laps"]),
            }
            for r in csv.DictReader(f)
        ]
    with open(work / "output" / "scores_by_race.csv") as f:
        races = [
            {
                **base,
                "season": int(r["season"]),
                "round": int(r["round"]),
                "event": r["event"],
                "model_mae_s": float(r["model"]),
                "last_lap_mae_s": float(r["last_lap"]),
                "laps": int(r["laps"]),
            }
            for r in csv.DictReader(f)
        ]
    print("done", tag, summary["model_mae_s"], flush=True)
    return summary, conditions, races


def main():
    jobs = [(s, p) for s in STEPS for p in PERIODS]
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda j: run(*j), jobs))
    rows = [r[0] for r in results]
    out = {
        "rows": rows,
        "conditions": [c for r in results for c in r[1]],
        "races": [x for r in results for x in r[2]],
        "meta": [
            {
                "label": "decision_ladder.py",
                "value": Path(__file__).read_text(),
                "type": "code",
                "lang": "python",
            },
            {"label": "Input", "value": "data/features/pace_laps.parquet (2018-25 races)"},
            {"label": "Run at", "value": datetime.now(UTC).isoformat(timespec="seconds")},
        ],
    }
    (OUT / "decisions.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "decisions.json", len(rows), "runs")


if __name__ == "__main__":
    main()
