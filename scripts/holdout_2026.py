"""2026 rounds 7-23, scored once: the honest test after the feedback loop (rounds 1-6).

Real laps only (no synthetic laps: those were a test aid for rounds 2-6). Each race is
predicted by models trained on every race before it, 2018 to the round before, on Fargate:

    in13    the in-race default (step 13, by sector)
    pre10   the pre-race default (step 10)
    wet     the wet model, scored on wet laps

The live correction is scored beside step 13 from the same predictions, as an option.
Results in output/holdout_2026/.

    IMAGE_TAG=<tag> LADDER_BACKEND=fargate python scripts/holdout_2026.py run
    python scripts/holdout_2026.py report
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

from f1telemetry.models import pace  # noqa: E402

OUT = Path("output/holdout_2026")
ROUNDS = list(range(7, 24))


def runs() -> list[tuple]:
    inr, pre = experiments.step("in_race", 13), experiments.step("pre_race", 10)
    wet = pace.WET_MODEL
    return [
        ("in13", inr[4], inr[5], {"target": "sectors"}),
        ("pre10", pre[4], pre[5], {}),
        ("wet", wet["features"], wet["train_on"], {"target": wet["target"]}),
    ]


def run() -> None:
    ladder.PERIODS["2026"] = "2026"

    def one(job):
        name, features, train_on, params = job
        work = OUT / name
        if not (work / "model" / "model.json").exists():
            params = {**params, "test_rounds": ",".join(map(str, ROUNDS))}
            ladder.run_cloud(work, features, train_on, "2026", f"holdout-{name}", params=params)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(one, runs()))


def _score(p: pd.DataFrame) -> dict:
    err = (p["model_ms"] - p["lap_time_ms"]) / 1000
    last = (p["last_lap_ms"] - p["lap_time_ms"]).abs() / 1000
    if not len(p):
        return {"laps": 0, "mae_s": None, "bias_s": None, "last_lap_mae_s": None}
    return {
        "laps": int(len(p)),
        "mae_s": round(float(err.abs().mean()), 4),
        "bias_s": round(float(err.mean()), 4),
        "last_lap_mae_s": round(float(last.mean()), 4),
    }


def report() -> dict:
    out, by_round = {}, {}
    for name in ("in13", "pre10", "wet"):
        path = OUT / name / "output" / "predictions.parquet"
        if not path.exists():
            continue
        p = pd.read_parquet(path)
        p = p[p["round"].isin(ROUNDS)]
        variants = {name: p}
        if name == "in13":
            variants["in13+live"] = p.assign(model_ms=pace.live_correct(p, **pace.LIVE_CORRECTION))
        for v, q in variants.items():
            q = q[q["wet_clean"]] if v == "wet" else q[q["clean"]]
            out[v] = _score(q)
            out[v + " (clean racing)"] = _score(q[q["clean_racing"].fillna(False).astype(bool)])
            by_round[v] = {int(r): _score(g)["mae_s"] for r, g in q.groupby("round")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores.json").write_text(json.dumps({"overall": out, "by_round": by_round}, indent=1))
    print(pd.DataFrame(out).T.to_string())
    print(pd.DataFrame(by_round).round(3).to_string())
    return out


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
