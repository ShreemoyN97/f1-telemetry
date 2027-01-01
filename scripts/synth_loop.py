"""Synthetic 2026 laps for the feedback loop, one generator per round.

    IMAGE_TAG=<training tag> SYNTH_TAG=<synth tag> LADDER_BACKEND=fargate \\
        .venv/bin/python scripts/synth_loop.py generate 2 3 4 5 6
    ... scripts/synth_loop.py score 2

generate: for each round r, the real clean 2026 laps before r, as runs (one per stint)
and their laps, go up to S3 with the round's test plan (synthetic.test_plan); a Fargate
task trains a MOSTLY AI generator on them in local mode and writes the planned runs;
back on the laptop the statistics are compared (stats.json) and the
synthetic laps saved under data/features/synthetic/ (never committed, never scored).

score: train the chosen models on the real table plus round r's synthetic laps and
predict round r's real laps (runs in13_syn and pre10_syn of output/feedback/2026-rNN,
which feedback_loop.py diagnose reads beside the others).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import decision_ladder as ladder  # noqa: E402
import experiments  # noqa: E402
import feedback_loop as loop  # noqa: E402

from f1telemetry.cli import fargate as fg  # noqa: E402
from f1telemetry.cli import sagemaker as sm  # noqa: E402
from f1telemetry.models import synthetic  # noqa: E402

WORK = Path("output/synthetic")
DATA = Path("data/features/synthetic")
MINUTES = 30


def _models():
    return experiments.step("in_race", 13), experiments.step("pre_race", 10)


def _columns() -> list[str]:
    inr, pre = _models()
    return synthetic.columns([inr[4], pre[4]])


def generate(rnd: int, laps: pd.DataFrame, aws, cluster) -> None:
    out = WORK / f"{synthetic.SEASON}-r{rnd:02d}"
    if (DATA / f"synthetic_r{rnd:02d}.parquet").exists():
        print("have", rnd, flush=True)
        return
    real = synthetic.sample(laps, rnd, _columns())
    runs, run_laps = synthetic.to_runs(real)
    plan = synthetic.test_plan(runs, run_laps.groupby("run_id").size().mean())
    bodies = {}
    for name, frame in (("runs", runs), ("laps", run_laps), ("plan", plan)):
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False)
        bodies[name] = buffer.getvalue()
    digest = hashlib.sha256(b"".join(bodies.values())).hexdigest()[:16]
    for name, body in bodies.items():
        aws.client("s3").put_object(
            Bucket=aws.bucket, Key=f"features/synth/{digest}/{name}.parquet", Body=body
        )
    key = f"features/synth/{digest}/runs.parquet"
    print(
        f"round {rnd}: {len(runs)} real runs ({len(real)} laps) -> plan of {len(plan)} runs"
        f" for {plan['driver'].nunique()} drivers",
        flush=True,
    )
    name = f"f1t-synth-r{rnd:02d}-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    settings = {"job": "synth", "minutes": MINUTES}
    for attempt in range(4):
        task = ladder._retry(
            lambda: cluster.start(
                name, os.environ["SYNTH_TAG"], f"s3://{aws.bucket}/{key}", settings
            )
        )
        stopped = ladder._retry(lambda t=task: cluster.wait(t))
        ok, again, why = fg.outcome(stopped)
        if ok:
            break
        if not again or attempt == 3:
            raise RuntimeError(f"{name}: {why} (logs: {fg.LOG_GROUP})")
    ladder._collect(aws, name, out / "generator")
    got = out / "generator" / "output"
    syn = synthetic.from_runs(
        pd.read_parquet(got / "syn_runs.parquet"), pd.read_parquet(got / "syn_laps.parquet")
    )
    stats = synthetic.compare(synthetic.from_runs(runs, run_laps), syn)
    stats["laps_per_driver"] = syn.groupby("driver").size().describe().round(0).to_dict()
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    synthetic.write(syn, DATA, f"synthetic_r{rnd:02d}")
    print(f"round {rnd}: {len(syn)} synthetic laps, {fg.seconds(stopped)} s", flush=True)


SHARES = (1.0, 0.5)


def score(rnd: int) -> None:
    """in13_syn and pre10_syn for round rnd, on real + synthetic laps."""
    laps = pd.read_parquet(loop.TABLE)
    syn = pd.read_parquet(DATA / f"synthetic_r{rnd:02d}.parquet")
    keep = [*synthetic.KEYS, *_columns(), "wet_clean", "clean_racing_wet", "session_id"]
    keep += ["driver_number", "stint", "tyre_life_laps", "rules_era"]
    keep = [c for c in dict.fromkeys(keep) if c in laps]
    table = synthetic.combine(laps[keep], syn)
    path = synthetic.write(table, DATA, f"pace_laps_syn_r{rnd:02d}")
    ladder.PERIODS[str(synthetic.SEASON)] = str(synthetic.SEASON)
    inr, pre = _models()
    work = loop.OUT / f"{synthetic.SEASON}-r{rnd:02d}"
    # From round 3, the versions agreed after round 2: in-race at share 1, pre-race at
    # full weight.
    runs = [("pre10_syn", pre, {})]
    if rnd == 2:
        runs.append(("in13_syn", inr, {"target": "sectors"}))
    for share in (
        SHARES if rnd == 2 else ()
    ):  # the synthetic laps together counting as this share of real
        tag = f"{share:g}".replace(".", "")
        runs.append((f"in13_syn_s{tag}", inr, {"target": "sectors", "synthetic_share": share}))
        runs.append((f"pre10_syn_s{tag}", pre, {"synthetic_share": share}))
    if rnd > 2:
        runs.append(("in13_syn_s1", inr, {"target": "sectors", "synthetic_share": 1.0}))

    def one(r):
        name, s, params = r
        if not (work / name / "model" / "model.json").exists():
            ladder.run_cloud(
                work / name,
                s[4],
                s[5],
                str(synthetic.SEASON),
                f"fb-r{rnd:02d}-{name}",
                params={**params, "test_rounds": rnd},
                table=str(path),
            )

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, runs))
    loop.diagnose(rnd)


def main() -> None:
    action, rounds = sys.argv[1], [int(r) for r in sys.argv[2:]]
    if action == "generate":
        laps = pd.read_parquet(loop.TABLE)
        aws = sm.Aws()
        cluster = fg.Fargate(aws)
        with ThreadPoolExecutor(len(rounds)) as pool:
            list(pool.map(lambda r: generate(r, laps, aws, cluster), rounds))
    elif action == "score":
        for r in rounds:
            score(r)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
