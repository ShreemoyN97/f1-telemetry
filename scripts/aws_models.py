"""An experiment: AWS's open-source models against the in-race pace model (step 13).

    IMAGE_TAG=<training tag> AUTOML_TAG=<automl tag> LADDER_BACKEND=fargate \\
        python scripts/aws_models.py trial      # 2026 rounds 1-3: timing and a first look
    ... python scripts/aws_models.py periods    # 2020-21, 2022-23, 2024-25
    ... python scripts/aws_models.py report

Every run is scored as step 13 is, race by race on earlier races only, and on exactly the
same laps. AutoGluon and Mitra use step 13's features with a lap target (no per-sector
model: three times the training); "hgb13_lap" is the pace model on the same footing.
Chronos-Bolt reads only the laps so far. 2026 rounds 4-23 are not touched.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402
import experiments  # noqa: E402

OUT = Path("output/aws_models")
TRIAL = {"period": "2026", "rounds": "1,2,3"}
KINDS = {
    # Step 13 predicts each sector by default: every other run is told to predict laps.
    "hgb13_lap": ("hgb", {"target": "lap"}),
    "hgb13": ("hgb", {"target": "sectors"}),  # the default as it is
    "autogluon": ("autogluon", {"target": "lap"}),
    "mitra": ("mitra", {"target": "lap"}),
    "chronos": ("chronos", {"target": "lap"}),
    "chronos2": ("chronos2", {"target": "lap"}),  # Chronos-2, lap times only
    "chronos2_cov": ("chronos2_cov", {"target": "lap"}),  # and step 13's 74 features
}


def _run(name, period, rounds=None):
    kind, params = KINDS[name]
    step = experiments.step("in_race", 13)
    work = OUT / period / name
    if (work / "model" / "model.json").exists():
        return
    params = {**params, "model_kind": kind}
    if rounds:
        params["test_rounds"] = rounds
    ladder.run_cloud(work, step[4], step[5], period, f"aws-{period}-{name}", params=params)


def run(jobs):
    ladder.PERIODS["2026"] = "2026"
    # Each thread sets IMAGE_TAG before it starts its task: run image groups apart.
    for group in ({"hgb"}, {"autogluon", "mitra", "chronos", "chronos2", "chronos2_cov"}):
        mine = [j for j in jobs if KINDS[j[0]][0] in group]
        tag = "TRAIN_TAG" if group == {"hgb"} else "AUTOML_TAG"
        os.environ["IMAGE_TAG"] = os.environ[tag]
        with ThreadPoolExecutor(int(os.environ.get("LADDER_JOBS", "7"))) as pool:
            list(pool.map(lambda j: _run(*j), mine))


def report():
    rows = []
    for model in sorted(OUT.glob("*/*/model/model.json")):
        m = json.loads(model.read_text())["walk_forward"]
        period, name = model.parts[-4], model.parts[-3]
        rows.append(
            {
                "period": period,
                "model": name,
                "mae_s": m.get("model_mae_s"),
                "clean_racing_mae_s": m.get("clean_racing_model_mae_s"),
                "last_lap_mae_s": m.get("last_lap_mae_s"),
                "laps": m.get("scored_laps"),
                "chronos_forecast_laps": m.get("chronos_forecast_laps"),
            }
        )
    table = pd.DataFrame(rows).sort_values(["period", "mae_s"])
    print(table.to_string(index=False))
    table.to_csv(OUT / "report.csv", index=False)


def main() -> None:
    action = sys.argv[1]
    if action == "trial":
        names = sys.argv[2:] or list(KINDS)
        run([(n, TRIAL["period"], TRIAL["rounds"]) for n in names])
    elif action == "periods":
        names = [n for n in sys.argv[2:]] or ["hgb13_lap", "autogluon", "chronos"]
        run([(n, p, None) for p in ladder.PERIODS if p != "2026" for n in names])
    report()


if __name__ == "__main__":
    main()
