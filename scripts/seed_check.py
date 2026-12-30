"""How much of a gap between two model versions is noise: re-run the leading ladder
steps with other seeds for early stopping's held-back laps, on SageMaker.

    LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/seed_check.py

Seed 0 is the ladder's own run (output/decisions/runs). Writes output/decisions/seeds.json
with every run's scores and each step's mean and spread across seeds.
"""

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402

SEEDS = (1, 2)
CHECK = {"in_race": (3, 4, 5, 8, 9), "pre_race": (2, 3, 4, 9)}
KEYS = ("model_mae_s", "clean_racing_model_mae_s")


def scores(work: Path) -> dict:
    metrics = json.loads((work / "model" / "model.json").read_text())["walk_forward"]
    return {k: metrics[k] for k in KEYS}


def run(step, period, seed):
    order, model, name, _, features, train_on = step
    tag = f"{model}-{order}-{period}"
    work = ladder.OUT / "seeds" / f"{tag}-seed{seed}"
    if not (work / "model" / "model.json").exists():
        ladder.run_cloud(
            work,
            features,
            train_on,
            period,
            f"{tag}-s{seed}",
            seed=seed,
            params=ladder.step_params(order),
        )
    return {
        "model": model,
        "order": order,
        "step": name,
        "period": period,
        "seed": seed,
        **scores(work),
    }


def main():
    steps = [s for s in ladder.STEPS if s[0] in CHECK[s[1]]]
    jobs = [(s, p, seed) for s in steps for p in ladder.PERIODS for seed in SEEDS]
    with ThreadPoolExecutor(ladder.JOBS) as pool:
        rows = list(pool.map(lambda j: run(*j), jobs))
    for step in steps:  # seed 0: the ladder's own run
        for period in ladder.PERIODS:
            work = ladder.OUT / "runs" / f"{step[1]}-{step[0]}-{period}"
            rows.append(
                {
                    "model": step[1],
                    "order": step[0],
                    "step": step[2],
                    "period": period,
                    "seed": 0,
                    **scores(work),
                }
            )
    summary = []
    for step in steps:
        for period in ladder.PERIODS:
            mine = [
                r
                for r in rows
                if (r["model"], r["order"], r["period"]) == (step[1], step[0], period)
            ]
            for key in KEYS:
                values = [r[key] for r in mine]
                summary.append(
                    {
                        "model": step[1],
                        "order": step[0],
                        "step": step[2],
                        "period": period,
                        "metric": key,
                        "mean": round(statistics.mean(values), 4),
                        "spread": round(max(values) - min(values), 4),
                        "seeds": len(values),
                    }
                )
    out = ladder.OUT / "seeds.json"
    out.write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    print("wrote", out, len(rows), "runs")


if __name__ == "__main__":
    main()
