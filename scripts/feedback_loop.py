"""The feedback loop on 2026: one race weekend at a time, predict, score, diagnose, fix.

For round r, every model is trained on every race before it (2018 to round r-1 of 2026)
and predicts round r only, on Fargate:

    in13        the in-race default (step 13: the field right now, by sector)
    in13_ers    step 13 with the battery layer (_ers: battery age, energy limits, the
                driver's lift and coast, clipping and deployment on earlier laps)
    pre10       the pre-race default (step 10)
    pre10_ers   step 10 with the battery layer (battery age, new parts, energy limits)
    wet         the wet model, when the race had wet laps

Then, on the laptop, the misses are split by team, tyre, stint, part of the race, sector
and energy behaviour (diagnose) and written to output/feedback/2026-rNN/, with a line in
output/feedback/log.json. A fix agreed after round r is used from round r+1 on, and is
checked on 2020-25 too (the guard runs) so it cannot quietly break the older seasons.
Rounds after 6 stay unscored until the loop ends.

    python scripts/feedback_loop.py run 1          the runs for round 1, then diagnose
    python scripts/feedback_loop.py diagnose 1     diagnose again from saved runs
    python scripts/feedback_loop.py guard ers      a layer on 2020-25 (in-race, step 13)
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402
import experiments  # noqa: E402

from f1telemetry.models import pace  # noqa: E402

SEASON = 2026
LAST_ROUND = 6
OUT = Path("output/feedback")
TABLE = Path("data/features/pace_laps.parquet")
# Fixes agreed so far, by the round they start at: {round: {run: (features, params)}}.
FIXES: dict[int, dict] = {}
ERA_WEIGHTS = (3.0, 10.0)


def _with_layer(features: str, layer: str) -> str:
    """The feature-set name with a layer added in its place (pace.layer_names order)."""
    order = ["_energy", "_ers", "_wx", "_field", "_field2", "_wet"]
    later = [
        o for o in order[order.index(layer) + 1 :] if features.endswith(o) or o + "_" in features
    ]
    if not later:
        return features + layer
    cut = features.index(later[0])
    return features[:cut] + layer + features[cut:]


def runs(rnd: int) -> list[tuple]:
    """(name, step tuple, params) for the round's runs."""
    inr, pre = experiments.step("in_race", 13), experiments.step("pre_race", 10)
    sectors = {"target": "sectors"}

    def variant(s, layer, label):
        return (s[0], s[1], s[2] + label, s[3], _with_layer(s[4], layer), s[5])

    out = [
        ("in13", inr, sectors),
        ("in13_ers", variant(inr, "_ers", " + battery"), sectors),
        ("pre10", pre, {}),
    ]
    if rnd <= 2:  # dropped after round 2: worse in both races
        out.append(("pre10_ers", variant(pre, "_ers", " + battery"), {}))
    laps = pd.read_parquet(TABLE, columns=["season", "round", "wet_clean"])
    if laps[(laps["season"] == SEASON) & (laps["round"] == rnd)]["wet_clean"].any():
        wet = pace.WET_MODEL
        s = (inr[0], inr[1], "Wet model", inr[3], wet["features"], wet["train_on"])
        out.append(("wet", s, {"target": wet["target"]}))
    if rnd == 2:  # 2026 laps weighted up (proposed after round 1), dropped after round 2
        for w in ERA_WEIGHTS:
            out.append((f"in13_w{w:g}", inr, {**sectors, "era_weight": w}))
            out.append((f"pre10_w{w:g}", pre, {"era_weight": w}))
    for start, fixes in sorted(FIXES.items()):
        if rnd >= start:
            for name, (features, params) in fixes.items():
                base = next(r for r in out if r[0] == name.split("+")[0])
                s = (*base[1][:4], features, base[1][5])
                out.append((name, s, {**base[2], **params}))
    return out


def run(rnd: int) -> None:
    ladder.PERIODS[str(SEASON)] = str(SEASON)
    work = OUT / f"{SEASON}-r{rnd:02d}"

    def one(r):
        name, s, params = r
        if not (work / name / "model" / "model.json").exists():
            tag = f"fb-r{rnd:02d}-{name}"
            ladder.run_cloud(
                work / name, s[4], s[5], str(SEASON), tag, params={**params, "test_rounds": rnd}
            )

    with ThreadPoolExecutor(ladder.JOBS) as pool:
        list(pool.map(one, runs(rnd)))
    diagnose(rnd)


def guard(layer: str) -> None:
    """Step 13 with the layer on 2020-25, beside step 13's own three seeds."""
    inr = experiments.step("in_race", 13)
    s = (inr[0], inr[1], inr[2] + " " + layer, inr[3], _with_layer(inr[4], layer), inr[5])
    work = OUT / "guard" / layer.strip("_")

    def one(period):
        if not (work / period / "model" / "model.json").exists():
            ladder.run_cloud(
                work / period,
                s[4],
                s[5],
                period,
                f"fb-guard{layer}-{period}",
                params={"target": "sectors"},
            )

    with ThreadPoolExecutor(ladder.JOBS) as pool:
        list(pool.map(one, ladder.PERIODS))
    for period in ladder.PERIODS:
        m = json.loads((work / period / "model" / "model.json").read_text())["walk_forward"]
        print(period, m["model_mae_s"])


def guard_weight(weights=(3.0, 10.0)) -> None:
    """Era weighting on 2022-25 for both chosen models: 2022-23 starts the ground-effect
    era as 2026 starts its own; in 2020-21 every earlier race is the same era, so a
    weight changes nothing there."""
    jobs = []
    for model, order, params in (("in_race", 13, {"target": "sectors"}), ("pre_race", 10, {})):
        s = experiments.step(model, order)
        for w in weights:
            for period in ("2022-23", "2024-25"):
                jobs.append((s, period, w, f"{model}-{order}-w{w:g}-{period}", params))
    work = OUT / "guard" / "era_weight"

    def one(job):
        s, period, w, name, params = job
        if not (work / name / "model" / "model.json").exists():
            tag = "fb-" + name.replace("_race", "")
            ladder.run_cloud(
                work / name, s[4], s[5], period, tag, params={**params, "era_weight": w}
            )

    with ThreadPoolExecutor(ladder.JOBS) as pool:
        list(pool.map(one, jobs))
    for job in jobs:
        m = json.loads((work / job[3] / "model" / "model.json").read_text())["walk_forward"]
        print(job[3], m["model_mae_s"])


# The splits a diagnosis looks at, each a column of the joined lap table.
def _splits(d: pd.DataFrame) -> dict[str, pd.Series]:
    lap_share = d["lap_number"] / d.groupby("driver")["lap_number"].transform("max")
    return {
        "team": d["team"],
        "compound": d["compound"].fillna("?"),
        "tyre_age": pd.cut(d["tyre_life_laps"], [0, 5, 10, 15, 20, 30, 80]).astype(str),
        "part_of_race": pd.cut(lap_share, [0, 0.25, 0.5, 0.75, 1.0]).astype(str),
        "traffic": np.where(d["gap_ahead_s"] < 1.0, "within 1 s", "clear").astype(str),
        "clip_trend": pd.qcut(d["driver_clip_trend"], 4, duplicates="drop").astype(str),
        "coast_trend": pd.qcut(d["driver_coast_trend"], 4, duplicates="drop").astype(str),
        "battery_age": d["races_since_es"].astype(str),
    }


def _summary(p: pd.DataFrame) -> dict:
    err = (p["model_ms"] - p["lap_time_ms"]) / 1000
    last = (p["last_lap_ms"] - p["lap_time_ms"]).abs() / 1000
    if not len(p):  # a run with no laps of this kind (a race with one wet lap)
        return {"laps": 0, "mae_s": None, "bias_s": None, "last_lap_mae_s": None}
    return {
        "laps": int(len(p)),
        "mae_s": round(float(err.abs().mean()), 4),
        "bias_s": round(float(err.mean()), 4),
        "last_lap_mae_s": round(float(last.mean()), 4),
    }


def _scored_runs(work: Path, laps: pd.DataFrame):
    """(name, scored laps) for every run of the round; each in-race run also as
    name+live, with the live correction (pace.LIVE_CORRECTION, agreed after round 1)."""
    for folder in sorted(
        p for p in work.iterdir() if (p / "output" / "predictions.parquet").exists()
    ):
        p = pd.read_parquet(folder / "output" / "predictions.parquet")
        p = p.merge(
            laps.drop(columns=["event"]), on=["season", "round", "driver", "lap_number"], how="left"
        )
        if folder.name == "wet":
            yield folder.name, p[p["wet_clean"]]
            continue
        yield folder.name, p[p["clean"]]
        if folder.name.startswith("in"):
            live = p.assign(model_ms=pace.live_correct(p, **pace.LIVE_CORRECTION))
            yield folder.name + "+live", live[live["clean"]]


def _diagnose_one(scored: pd.DataFrame) -> dict:
    entry = {"all": _summary(scored), "clean_racing": _summary(scored[scored["clean_racing"]])}
    err = (scored["model_ms"] - scored["lap_time_ms"]) / 1000
    for split, values in _splits(scored).items():
        frame = pd.DataFrame({"key": values, "err": err, "abs": err.abs()})
        g = frame.groupby("key").agg(
            mae_s=("abs", "mean"), bias_s=("err", "mean"), n=("err", "size")
        )
        entry[split] = g[g["n"] >= 10].round(4).reset_index().to_dict("records")
    worst = scored.assign(err_s=err).reindex(err.abs().sort_values(ascending=False).index)
    cols = ["driver", "team", "lap_number", "compound", "tyre_life_laps", "err_s"]
    entry["worst"] = worst[cols].head(10).round(3).to_dict("records")
    return entry


def diagnose(rnd: int) -> dict:
    work = OUT / f"{SEASON}-r{rnd:02d}"
    cols = [
        "season", "round", "event", "driver", "lap_number", "team", "compound",
        "tyre_life_laps", "stint", "gap_ahead_s", "driver_clip_trend", "driver_coast_trend",
        "driver_last_clip_m", "driver_last_coast_m", "races_since_es", "es_new",
    ]  # fmt: skip
    laps = pd.read_parquet(TABLE, columns=cols)
    laps = laps[(laps["season"] == SEASON) & (laps["round"] == rnd)]
    report = {"season": SEASON, "round": rnd, "event": laps["event"].iloc[0], "runs": {}}
    for name, scored in _scored_runs(work, laps):
        report["runs"][name] = _diagnose_one(scored)
    (work / "diagnosis.json").write_text(json.dumps(report, indent=1, default=str))
    log_path = OUT / "log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    log = [e for e in log if e["round"] != rnd]
    log.append(
        {
            "round": rnd,
            "event": report["event"],
            "scores": {k: v["all"] for k, v in report["runs"].items()},
            "fixes_in_use": {str(k): list(v) for k, v in FIXES.items() if k <= rnd},
        }
    )
    log_path.write_text(json.dumps(sorted(log, key=lambda e: e["round"]), indent=1))
    return report


def main() -> None:
    action, arg = sys.argv[1], sys.argv[2]
    if action == "run":
        run(int(arg))
    elif action == "diagnose":
        print(json.dumps(diagnose(int(arg))["runs"], indent=1, default=str)[:4000])
    elif action == "guard" and arg == "era_weight":
        guard_weight()
    elif action == "guard":
        guard(arg if arg.startswith("_") else "_" + arg)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
