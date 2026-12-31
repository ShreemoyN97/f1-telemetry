"""Experiments on the ladder's steps, run as SageMaker training jobs.

    LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/experiments.py no_practice
    LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/experiments.py tune

no_practice  e: the car-profile steps on a table where wet-qualifying weekends keep only
             the season-average profile, not one from dry practice. Pass the variant
             table's path in NO_PRACTICE_TABLE.
tune         b: model settings against over-fitting, chosen on 2022-23 only, so the
             other periods stay a fair test of whatever is picked.
confirm      the best settings from tune on every period, with three seeds each.
combined     those settings on the no_practice table (NO_PRACTICE_TABLE), three seeds.
mate_confirm in-race steps 10 and 12 (teammate) with two more seeds each.
holdout      the chosen models on 2026, scored once, and on the other periods again.

Each run lands in output/decisions/experiments/<name>/<run>; results in <name>.json.
Finished runs are kept, so a stopped experiment picks up where it left off.
"""

import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402

KEYS = ("model_mae_s", "clean_racing_model_mae_s", "last_lap_mae_s")
# Settings to try: each against over-fitting on many weak team-level columns.
GRID = {
    "max_leaf_nodes": (15, 31),
    "min_samples_leaf": (20, 200, 1000),
    "l2_regularization": (1.0, 10.0),
    "max_features": (1.0, 0.5),
}
SHORT = {
    "max_leaf_nodes": "lv",
    "min_samples_leaf": "ml",
    "l2_regularization": "l2",
    "max_features": "ft",
}
# The best settings from tune (chosen on 2022-23), checked by confirm on every period
# with three seeds: 2020-21 and 2024-25 are periods they were not chosen on.
BEST = {
    ("in_race", 9): {
        "max_leaf_nodes": 15,
        "min_samples_leaf": 200,
        "l2_regularization": 1.0,
        "max_features": 1.0,
    },
    ("pre_race", 4): {
        "max_leaf_nodes": 31,
        "min_samples_leaf": 1000,
        "l2_regularization": 10.0,
        "max_features": 0.5,
    },
    ("pre_race", 9): {
        "max_leaf_nodes": 31,
        "min_samples_leaf": 1000,
        "l2_regularization": 1.0,
        "max_features": 0.5,
    },
}
# combined: the tuned settings on the table without the wet-weekend practice profiles,
# for the steps still in the running; each step takes the settings tuned nearest to it.
COMBINED = {
    ("pre_race", 3): ("pre_race", 4),
    ("pre_race", 4): ("pre_race", 4),
    ("pre_race", 9): ("pre_race", 9),
    ("in_race", 8): ("in_race", 9),
    ("in_race", 9): ("in_race", 9),
}
TUNE_STEPS = {("pre_race", 4), ("pre_race", 9), ("in_race", 9)}


def step(model, order):
    return next(s for s in ladder.STEPS if (s[1], s[0]) == (model, order))


def plan(name):
    """(run name, step, period, params, table) for every run of the experiment."""
    if name == "no_practice":
        table = os.environ["NO_PRACTICE_TABLE"]
        steps = [step("pre_race", 3), step("pre_race", 4), step("in_race", 2), step("in_race", 8)]
        return [
            (f"{s[1]}-{s[0]}-{p}", s, p, ladder.step_params(s[0]), table)
            for s in steps
            for p in ladder.PERIODS
        ]
    if name == "tune":
        runs = []
        for model, order in sorted(TUNE_STEPS):
            for values in itertools.product(*GRID.values()):
                params = dict(zip(GRID, values, strict=True))
                label = "-".join(f"{SHORT[k]}{v:g}" for k, v in params.items())
                runs.append(
                    (
                        f"{model}-{order}-2022-23-{label}",
                        step(model, order),
                        "2022-23",
                        params,
                        None,
                    )
                )
        return runs
    if name == "confirm":
        runs = []
        for (model, order), params in BEST.items():
            for period in ladder.PERIODS:
                for seed in (0, 1, 2):
                    runs.append(
                        (
                            f"{model}-{order}-{period}-s{seed}",
                            step(model, order),
                            period,
                            {**params, "random_state": seed},
                            None,
                        )
                    )
        return runs
    if name == "combined":
        table = os.environ["NO_PRACTICE_TABLE"]
        runs = []
        for (model, order), best in COMBINED.items():
            for period in ladder.PERIODS:
                for seed in (0, 1, 2):
                    runs.append(
                        (
                            f"{model}-{order}-{period}-s{seed}",
                            step(model, order),
                            period,
                            {**BEST[best], "random_state": seed},
                            table,
                        )
                    )
        return runs
    if name == "mate_confirm":
        # Seed 0 of each is the ladder's own run (output/decisions/runs).
        return [
            (
                f"in_race-{order}-{period}-s{seed}",
                step("in_race", order),
                period,
                {"random_state": seed},
                None,
            )
            for order in (10, 12)
            for period in ladder.PERIODS
            for seed in (1, 2)
        ]
    if name == "holdout":
        # 2026, scored once with the chosen models (decisions 0005 and 0006), each race
        # predicted from every earlier race, with and without the battery layer
        # (_energy). Declared before the run: the version with _energy is the one
        # reported for 2026; the other shows what the battery features add. The other
        # periods run again on the same table, for the era and layout changes.
        ladder.PERIODS["2026"] = "2026"
        runs = []
        for model, order in (("pre_race", 10), ("in_race", 12)):
            base = step(model, order)
            for energy in ("", "_energy"):
                s = (
                    base[0],
                    base[1],
                    base[2] + (" + battery" if energy else ""),
                    base[3],
                    base[4] + energy,
                    base[5],
                )
                for period in ladder.PERIODS:
                    runs.append((f"{model}-{order}{energy}-{period}", s, period, {}, None))
        return runs
    raise SystemExit(f"unknown experiment {name}")


def run(out, run_name, s, period, params, table):
    work = out / run_name
    if not (work / "model" / "model.json").exists():
        ladder.run_cloud(work, s[4], s[5], period, run_name, params=params, table=table)
    metrics = json.loads((work / "model" / "model.json").read_text())["walk_forward"]
    return {
        "run": run_name,
        "model": s[1],
        "order": s[0],
        "step": s[2],
        "period": period,
        **params,
        **{k: metrics[k] for k in KEYS},
    }


def main():
    name = sys.argv[1]
    out = ladder.OUT / "experiments" / name
    with ThreadPoolExecutor(ladder.JOBS) as pool:
        rows = list(pool.map(lambda r: run(out, *r), plan(name)))
    (ladder.OUT / "experiments" / f"{name}.json").write_text(json.dumps(rows, indent=1))
    print("wrote", len(rows), "runs")


if __name__ == "__main__":
    main()
