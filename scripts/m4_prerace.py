"""Does M4 (the weekend pace update) help the pre-race model? Step 10 against step 10 with
M4's estimates as inputs (_m4), as its anchor, or both, on 2020-25 and 2026 rounds 1-3.

    IMAGE_TAG=<training tag> LADDER_BACKEND=fargate python scripts/m4_prerace.py [report]

Runs on data/features/pace_laps_m4.parquet: the pace table with M4's columns, built by
weekend.add_to_laps. Results in output/m4_prerace/<period>/<variant>/.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402
import experiments  # noqa: E402

OUT = Path("output/m4_prerace")
TABLE = "data/features/pace_laps_m4.parquet"
PERIODS = {"2020-21": None, "2022-23": None, "2024-25": None, "2026": "1,2,3"}


def variants():
    s = experiments.step("pre_race", 10)
    with_m4 = s[4] + "_m4"
    return {
        "pre10": (s[4], {}),
        "pre10_m4": (with_m4, {}),
        "pre10_anchor_field": (s[4], {"anchor": "m4_field"}),
        "pre10_anchor_team": (s[4], {"anchor": "m4_team"}),
        "pre10_m4_anchor_team": (with_m4, {"anchor": "m4_team"}),
    }


def run() -> None:
    ladder.PERIODS["2026"] = "2026"
    s = experiments.step("pre_race", 10)
    jobs = [
        (period, name, features, params)
        for period, rounds in PERIODS.items()
        for name, (features, params) in variants().items()
        for params in [{**params, **({"test_rounds": rounds} if rounds else {})}]
    ]

    def one(job):
        period, name, features, params = job
        work = OUT / period / name
        if not (work / "model" / "model.json").exists():
            tag = f"m4-{period}-{name.replace('_', '-')}"
            ladder.run_cloud(work, features, s[5], period, tag, params=params, table=TABLE)

    with ThreadPoolExecutor(int(__import__("os").environ.get("LADDER_JOBS", "7"))) as pool:
        list(pool.map(one, jobs))


def report() -> None:
    rows = []
    for model in sorted(OUT.glob("*/*/model/model.json")):
        m = json.loads(model.read_text())["walk_forward"]
        rows.append(
            {
                "period": model.parts[-4],
                "variant": model.parts[-3],
                "mae_s": m["model_mae_s"],
                "clean_racing_mae_s": m.get("clean_racing_model_mae_s"),
            }
        )
    for p in sorted(OUT.glob("*/*/output/predictions.parquet")):
        pred = pd.read_parquet(p)
        clean = pred[pred["clean"]]
        bias = ((clean["model_ms"] - clean["lap_time_ms"]) / 1000).mean()
        for r in rows:
            if r["period"] == p.parts[-4] and r["variant"] == p.parts[-3]:
                r["bias_s"] = round(float(bias), 3)
    table = pd.DataFrame(rows)
    print(table.pivot(index="variant", columns="period", values="mae_s").to_string())
    print(table.pivot(index="variant", columns="period", values="bias_s").to_string())
    table.to_csv(OUT / "report.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1:] != ["report"]:
        run()
    report()
