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
weather      the chosen models with the detailed weather layer, on 2020-25.
sectors      the in-race default with the field's live drift, by sector, and wet laps.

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
import decision_ladder as ladder

from f1telemetry.models import pace  # noqa: E402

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
    if name == "weather":
        # The chosen models with the detailed weather layer (_wx), on 2020-25 only:
        # 2026 is spent (decision 0007). The same models without it are the holdout's
        # runs on these periods, on the same columns.
        runs = []
        for model, order in (("pre_race", 10), ("in_race", 12)):
            base = step(model, order)
            s = (base[0], base[1], base[2] + " + weather", base[3], base[4] + "_wx", base[5])
            for period in ladder.PERIODS:
                runs.append((f"{model}-{order}_wx-{period}", s, period, {}, None))
        return runs
    if name == "sectors":
        # On 2020-25, from the in-race default (step 12): the field's live sector and lap
        # drift (_field), predicting each sector and adding them up (target sectors), and
        # learning wet laps too (_wet, trained on clean_racing_wet, scored on wet laps
        # apart). The default itself runs again first, on this table, as the baseline.
        base = step("in_race", 12)
        variants = [
            ("", "", base[5], None),
            ("_field", " + field now", base[5], None),
            ("", ", by sector", base[5], "sectors"),
            ("_field", " + field now, by sector", base[5], "sectors"),
            ("_field_wet", " + field now + wet laps", "clean_racing_wet", None),
        ]
        runs = []
        for layers, label, train_on, target in variants:
            s = (base[0], base[1], base[2] + label, base[3], base[4] + layers, train_on)
            tag = layers + ("_sectors" if target else "")
            params = {"target": target or "lap"}
            for period in ladder.PERIODS:
                runs.append((f"in_race-12{tag}-{period}", s, period, params, None))
        return runs
    if name == "sectors_confirm":
        # Seeds 1 and 2 of the baseline (step 12) and of "field now, by sector"; seed 0 of
        # each is the sectors experiment's run. Then a wet model of its own, used only for
        # wet laps: learning from every lap or from wet laps only, with the untuned
        # settings (pace.FIRST_SETTINGS), since the tuned ones fight a model fitting both.
        base = step("in_race", 12)
        field = (
            base[0],
            base[1],
            base[2] + " + field now, by sector",
            base[3],
            base[4] + "_field",
            base[5],
        )
        runs = [
            (f"in_race-12{tag}-{period}-s{seed}", s, period, {**params, "random_state": seed}, None)
            for tag, s, params in (("", base, {}), ("_field_sectors", field, {"target": "sectors"}))
            for period in ladder.PERIODS
            for seed in (1, 2)
        ]
        for train_on in ("clean_racing_wet", "wet_clean"):
            s = (
                base[0],
                base[1],
                base[2] + f" + field now + wet, on {train_on}",
                base[3],
                base[4] + "_field_wet",
                train_on,
            )
            for period in ladder.PERIODS:
                runs.append(
                    (f"wet-{train_on}-{period}", s, period, dict(pace.FIRST_SETTINGS), None)
                )
        return runs
    if name == "mixed":
        # Mixed races, on the table with the track wetness level (WET_TABLE): one model
        # learning dry and wet laps with the wetness level, untuned (roomier) and tuned;
        # and a wet-only model, the chooser's second opinion (scripts/chooser.py).
        table = os.environ["WET_TABLE"]
        base = step("in_race", 12)
        variants = [
            ("one-untuned", "clean_racing_wet", dict(pace.FIRST_SETTINGS)),
            ("one-tuned", "clean_racing_wet", {}),
            ("wet-only", "wet_clean", dict(pace.FIRST_SETTINGS)),
        ]
        runs = []
        for tag, train_on, params in variants:
            s = (
                base[0],
                base[1],
                base[2] + f" + field now + wetness, {tag}",
                base[3],
                base[4] + "_field_wet",
                train_on,
            )
            for period in ladder.PERIODS:
                runs.append((f"{tag}-{period}", s, period, params, table))
        return runs
    if name == "overnight":
        # The pre-race default (step 10) by sector, on every period; and the in-race
        # default (step 13) with bigger and smaller leaves, on 2022-23 first, as the
        # first tuning was: the sector table has three rows a lap.
        pre = step("pre_race", 10)
        runs = [
            (f"pre_race-10_sectors-{p}", pre, p, {"target": "sectors"}, None)
            for p in ladder.PERIODS
        ]
        inr = step("in_race", 13)
        for leaf in (100, 600):
            params = {"target": "sectors", "min_samples_leaf": leaf}
            runs.append((f"in_race-13-leaf{leaf}-2022-23", inr, "2022-23", params, None))
        params = {"target": "sectors", "max_leaf_nodes": 31, "min_samples_leaf": 600}
        runs.append(("in_race-13-leaves31-leaf600-2022-23", inr, "2022-23", params, None))
        return runs
    if name == "wet2":
        # Wet laps against the driver's last lap (target vs_last_lap), with the field's
        # lap-on-lap change: on wet laps only, untuned and tuned; and one model of every
        # lap the same way, for every condition at once.
        base = step("in_race", 12)
        variants = [
            ("wet-last-untuned", "wet_clean", dict(pace.FIRST_SETTINGS)),
            ("wet-last-tuned", "wet_clean", {}),
            ("all-last-untuned", "clean_racing_wet", dict(pace.FIRST_SETTINGS)),
        ]
        runs = []
        for tag, train_on, params in variants:
            s = (
                base[0],
                base[1],
                base[2] + f" + field now + wetness, {tag}",
                base[3],
                base[4] + "_field_wet",
                train_on,
            )
            for period in ladder.PERIODS:
                runs.append(
                    (f"{tag}-{period}", s, period, {**params, "target": "vs_last_lap"}, None)
                )
        return runs
    if name == "leaves":
        # Step 13 with smaller leaves (100 laps), better on 2022-23 (overnight): every
        # period with three seeds, and 50 laps on 2022-23.
        inr = step("in_race", 13)
        runs = [
            (
                f"in_race-13-leaf100-{p}-s{seed}",
                inr,
                p,
                {"target": "sectors", "min_samples_leaf": 100, "random_state": seed},
                None,
            )
            for p in ladder.PERIODS
            for seed in (0, 1, 2)
            if (p, seed) != ("2022-23", 0)  # the overnight run
        ]
        runs.append(
            (
                "in_race-13-leaf50-2022-23",
                inr,
                "2022-23",
                {"target": "sectors", "min_samples_leaf": 50},
                None,
            )
        )
        return runs
    if name == "window":
        # Step 13 with the field's window at 2 and 10 minutes instead of 5, each on a
        # table built with F1T_FIELD_WINDOW_S (WINDOW_TABLE_120, WINDOW_TABLE_600).
        inr = step("in_race", 13)
        return [
            (
                f"in_race-13-window{w}-{p}",
                inr,
                p,
                {"target": "sectors"},
                os.environ[f"WINDOW_TABLE_{w}"],
            )
            for w in (120, 600)
            for p in ladder.PERIODS
        ]
    if name == "field2":
        # Step 13 with the two-minute drift beside the five-minute one (_field2).
        inr = step("in_race", 13)
        s = (inr[0], inr[1], inr[2] + " + two minutes", inr[3], inr[4] + "_field2", inr[5])
        return [
            (f"in_race-13_field2-{p}", s, p, {"target": "sectors"}, None) for p in ladder.PERIODS
        ]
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
        **{k: v for k, v in metrics.items() if k.startswith("wet_")},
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
