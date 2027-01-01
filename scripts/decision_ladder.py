"""Re-run every model version the pace work went through, on today's code and data,
and gather the scores into one JSON file for the decisions dashboard.

Each step is one f1t-pace train run; its scores come from that run's model.json,
scores_by_race.csv and scores_by_condition.csv. Run from the repository root:
    .venv/bin/python scripts/decision_ladder.py
    LADDER_BACKEND=fargate IMAGE_TAG=<tag> .venv/bin/python scripts/decision_ladder.py
    (or LADDER_BACKEND=sagemaker; LADDER_ON_DEMAND=1 for on-demand instead of spot)

The sagemaker backend runs each step as a SageMaker training job instead of on this
laptop (spot, four at a time: the account's limit), then downloads its scores into the
same folders. Finished runs are kept either way, so a stopped ladder picks up where it
left off. IMAGE_TAG is the tag `make train-push` printed; it must hold today's code.
"""

import csv
import json
import os
import queue
import subprocess
import threading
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
        "Each team's straight-line and corner speed; dry practice when qualifying is wet",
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
        5,
        "pre_race",
        "Relative qualifying gaps",
        "Gaps in units of each weekend's spread, as the field has bunched up",
        "pre_race_anchored_cars_rel",
        "clean_racing",
    ),
    (
        6,
        "pre_race",
        "Car shape, not speed",
        "What each car is good at, whatever its overall pace",
        "pre_race_anchored_shape_rel",
        "clean_racing",
    ),
    (
        7,
        "pre_race",
        "Street circuits",
        "Whether the track is a street, semi-street or permanent circuit",
        "pre_race_anchored_shape_rel_street",
        "clean_racing",
    ),
    (
        8,
        "pre_race",
        "Car upgrades",
        "The parts each team declared new at this race, by area of the car (2024 on)",
        "pre_race_anchored_shape_rel_street_upg",
        "clean_racing",
    ),
    (
        9,
        "pre_race",
        "Car design",
        "How each car is built: engine maker, works engine, suspension layout, gearbox",
        "pre_race_anchored_shape_rel_street_upg_specs",
        "clean_racing",
    ),
    (
        10,
        "pre_race",
        "Tuned, no practice stand-in",
        "Simpler trees against over-fitting; wet-qualifying weekends keep the season-average "
        "car profile (decision 0005)",
        "pre_race_anchored_cars",
        "clean_racing",
    ),
    (
        11,
        "pre_race",
        "Team form",
        "The team's race pace so far (this season, last 3 races, last season) and the "
        "team-level model's prediction, from earlier races only",
        "pre_race_anchored_cars_team",
        "clean_racing",
    ),
    (
        12,
        "pre_race",
        "Teammate",
        "The driver's race pace against the teammate at earlier races (step 10, without team form)",
        "pre_race_anchored_cars_mate",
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
        "Each team's straight-line and corner speed; dry practice when qualifying is wet",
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
    (
        5,
        "in_race",
        "Relative qualifying gaps",
        "Gaps in units of each weekend's spread, as the field has bunched up",
        "in_race_context_rel",
        "clean_racing",
    ),
    (
        6,
        "in_race",
        "Car shape, not speed",
        "What each car is good at, whatever its overall pace",
        "in_race_context_shape_rel",
        "clean_racing",
    ),
    (
        7,
        "in_race",
        "Street circuits",
        "Whether the track is a street, semi-street or permanent circuit",
        "in_race_context_shape_rel_street",
        "clean_racing",
    ),
    (
        8,
        "in_race",
        "Car upgrades",
        "The parts each team declared new at this race, by area of the car (2024 on)",
        "in_race_context_shape_rel_street_upg",
        "clean_racing",
    ),
    (
        9,
        "in_race",
        "Car design",
        "How each car is built: engine maker, works engine, suspension layout, gearbox",
        "in_race_context_shape_rel_street_upg_specs",
        "clean_racing",
    ),
    (
        10,
        "in_race",
        "Tuned, no practice stand-in",
        "Simpler trees against over-fitting; wet-qualifying weekends keep the season-average "
        "car profile (decision 0005)",
        "in_race_context_shape_rel_street_upg",
        "clean_racing",
    ),
    (
        11,
        "in_race",
        "Team form",
        "The team's race pace so far (this season, last 3 races, last season) and the "
        "team-level model's prediction, from earlier races only",
        "in_race_context_shape_rel_street_upg_team",
        "clean_racing",
    ),
    (
        12,
        "in_race",
        "Teammate",
        "The teammate's laps already finished in this race, and the driver against the "
        "teammate at earlier races (step 10, without team form)",
        "in_race_context_shape_rel_street_upg_mate",
        "clean_racing",
    ),
    (
        13,
        "in_race",
        "Field now, by sector",
        "What the field's laps and sectors show over the last five minutes, against earlier "
        "in each car's stint; each sector predicted on its own, with its own wind, and the "
        "three added up (decision 0008)",
        "in_race_context_shape_rel_street_upg_mate_field",
        "clean_racing",
    ),
]
# Steps that predict each sector and add them up, not the lap (apps/pace.py --target).
SECTOR_STEPS = {("in_race", 13)}


# Runs at a time, each on 2 threads: 2 leaves half of an 8-core laptop free.
BACKEND = os.environ.get("LADDER_BACKEND", "local")
# The account allows one spot instance of each GPU type (CPU types have none), so each
# parallel job borrows its own type. More types: fewer jobs stuck waiting for capacity.
SPOT_TYPES = (
    "ml.g6.xlarge,ml.g6.2xlarge,ml.g6.4xlarge,ml.g5.xlarge,ml.g5.2xlarge,ml.g5.4xlarge,"
    "ml.g6e.xlarge,ml.g6e.2xlarge"
).split(",")
# ... and 4 spot training instances in all, whatever their types.
# On Fargate, 7 tasks of 4 vCPU fit the account's 30 vCPU.
CLOUD_JOBS = {"sagemaker": "4", "fargate": "7"}
JOBS = int(os.environ.get("LADDER_JOBS", CLOUD_JOBS.get(BACKEND, "2")))
if BACKEND == "sagemaker" and os.environ.get("LADDER_ON_DEMAND") == "1":
    JOBS = min(JOBS, 3)  # one job per GPU family in ON_DEMAND_TYPES


# On demand costs about 2.5 times spot and rarely waits for capacity. A job may list
# several types, and SageMaker takes the first one free; the quota (one instance per type)
# is checked against every type listed, so each parallel job has a family of its own.
ON_DEMAND = os.environ.get("LADDER_ON_DEMAND") == "1"
ON_DEMAND_TYPES = [
    "ml.g6.xlarge,ml.g6.2xlarge,ml.g6.4xlarge",
    "ml.g5.xlarge,ml.g5.2xlarge,ml.g5.4xlarge",
    "ml.g6e.xlarge,ml.g6e.2xlarge,ml.g6e.4xlarge",
]
FREE_TYPES = queue.Queue()
for _type in ON_DEMAND_TYPES if ON_DEMAND else SPOT_TYPES:
    FREE_TYPES.put(_type)


def run_cloud(work, features, train_on, period, tag, seed=None, params=None, table=None):
    """One step as a cloud training run, on Fargate or SageMaker by LADDER_BACKEND; its
    model and scores land in work. params: model settings (min_samples_leaf, ...);
    table: another training table to use."""
    if BACKEND == "fargate":
        _run_fargate(work, features, train_on, period, tag, seed, params, table)
        return
    instance = FREE_TYPES.get()
    try:
        _run_sagemaker(work, features, train_on, period, tag, instance, seed, params, table)
    finally:
        FREE_TYPES.put(instance)


def _retry(call, tries=6):
    """A call to AWS, tried again after a network error (the laptop's Wi-Fi drops)."""
    import time

    from botocore.exceptions import ConnectionError as AwsConnectionError
    from botocore.exceptions import SSLError

    for attempt in range(tries):
        try:
            return call()
        except (AwsConnectionError, SSLError):
            if attempt == tries - 1:
                raise
            time.sleep(20 * (attempt + 1))


def _job_name(tag, stamp):
    """f1t-ladder-<tag>-<time>, within SageMaker's 63 characters and with no "_". A
    long tag is cut and given a short hash of the whole tag, so names stay unique."""
    import hashlib

    tag = tag.replace("_", "-").replace(".", "p")
    room = 63 - len("f1t-ladder--") - len(stamp)
    if len(tag) > room:
        tag = tag[: room - 7].rstrip("-") + "-" + hashlib.sha1(tag.encode()).hexdigest()[:6]
    return f"f1t-ladder-{tag}-{stamp}"


def _run_args(features, train_on, period, seed, params):
    """The run's settings, as f1t-sagemaker's command line would give them."""
    import argparse

    from f1telemetry.cli import sagemaker as sm

    args = argparse.Namespace(
        features=features,
        train_on=train_on,
        test_seasons=PERIODS[period],
        **{k: None for k in sm.MODEL_PARAMS},
    )
    args.random_state = seed
    for key, value in (params or {}).items():
        setattr(args, key, value)
    return args


def _collect(aws, name, work):
    """Download the run's model.tar.gz and output.tar.gz from S3 and unpack them."""
    import tarfile

    from f1telemetry.cli import sagemaker as sm

    s3 = aws.client("s3")
    work.mkdir(parents=True, exist_ok=True)
    for archive, folder in (("model.tar.gz", "model"), ("output.tar.gz", "output")):
        local = work / archive
        _retry(
            lambda a=archive, f=local: s3.download_file(
                aws.bucket, f"jobs/{name}/output/{a}", str(f)
            )
        )
        with tarfile.open(local) as tar:
            tar.extractall(work / folder, members=sm.safe_members(tar))
        local.unlink()


_FARGATE = []
_FARGATE_LOCK = threading.Lock()


def _run_fargate(work, features, train_on, period, tag, seed, params, table):
    import time

    from f1telemetry.cli import fargate as fg
    from f1telemetry.cli import sagemaker as sm

    with _FARGATE_LOCK:
        if not _FARGATE:
            aws = sm.Aws()
            _FARGATE.append((aws, fg.Fargate(aws)))
    aws, cluster = _FARGATE[0]
    settings = sm.hyperparameters(_run_args(features, train_on, period, seed, params))
    table = Path(table) if table else Path("data/features") / sm.TABLE
    table_s3 = sm.upload_table(aws, table) + sm.TABLE
    for attempt in range(4):  # a spot task can be taken back: start it again
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
        name = _job_name(tag, stamp)
        task = _retry(
            lambda n=name: cluster.start(
                n, os.environ["IMAGE_TAG"], table_s3, settings, spot=not ON_DEMAND
            )
        )
        print("started", name, flush=True)
        stopped = _retry(lambda t=task: cluster.wait(t))
        ok, again, why = fg.outcome(stopped)
        if ok:
            break
        if not again or attempt == 3:
            raise RuntimeError(f"{name}: {why} (logs: {fg.LOG_GROUP})")
        print("restarting", name, why, flush=True)
        time.sleep(10)
    _collect(aws, name, work)
    print("billed", name, fg.seconds(stopped), "s", flush=True)


def _run_sagemaker(work, features, train_on, period, tag, instance, seed, params, table):
    import time

    from f1telemetry.cli import sagemaker as sm

    aws = sm.Aws()
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    args = _run_args(features, train_on, period, seed, params)
    args.image_tag = os.environ["IMAGE_TAG"]
    args.instance_type = instance
    args.on_demand = ON_DEMAND
    args.max_minutes = 60
    args.job_name = _job_name(tag, stamp)
    table = Path(table) if table else Path("data/features") / sm.TABLE
    request = sm.training_job(args, aws, sm.upload_table(aws, table))
    client = aws.client("sagemaker")
    for attempt in range(30):  # a type's one spot instance can take minutes to free up
        try:
            _retry(lambda: client.create_training_job(**request))
            break
        except client.exceptions.ResourceLimitExceeded:
            if attempt == 29:
                raise
            time.sleep(60)
    name = request["TrainingJobName"]
    print("started", name, flush=True)
    while (job := _retry(lambda: client.describe_training_job(TrainingJobName=name)))[
        "TrainingJobStatus"
    ] not in sm.DONE:
        time.sleep(30)
    if job["TrainingJobStatus"] != "Completed":
        raise RuntimeError(f"{name}: {job.get('FailureReason', job['TrainingJobStatus'])}")
    _collect(aws, name, work)
    print("billed", name, job.get("BillableTimeInSeconds"), "s", flush=True)


def step_params(order):
    """Model settings for a step: steps 1 to 9 ran before tuning, so they keep the first
    settings and stay reproducible; later steps take the tuned defaults."""
    from f1telemetry.models.pace import FIRST_SETTINGS

    return dict(FIRST_SETTINGS) if order <= 9 else {}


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
    params = step_params(order)
    if (model, order) in SECTOR_STEPS:
        params["target"] = "sectors"
    if (work / "output" / "scores_by_race.csv").exists():
        pass  # finished runs are kept
    elif BACKEND in CLOUD_JOBS:
        run_cloud(work, features, train_on, period, tag, params=params)
    else:
        for key, value in params.items():
            cmd += [f"--{key.replace('_', '-')}", str(value)]
        subprocess.run(cmd, check=True, capture_output=True, env=env)
    base = {
        "model": model,
        "order": order,
        "step": name,
        "decision": decision,
        "features": features,
        "train_on": train_on,
        "period": period,
    }
    return results(work, base, tag)


def results(work, base, tag):
    """A finished run's summary, scores by lap condition and scores by race."""
    metrics = json.loads((work / "model" / "model.json").read_text())["walk_forward"]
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


# 2026, scored once (decision 0007) by `experiments.py holdout`: the chosen version of
# each model, with the battery layer as declared before the run. Shown beside the
# ladder, never re-run by it.
HOLDOUT = {"pre_race": "pre_race-10_energy-2026", "in_race": "in_race-12_energy-2026"}


def holdout():
    found = []
    for model, run_name in HOLDOUT.items():
        work = OUT / "experiments" / "holdout" / run_name
        if not (work / "model" / "model.json").exists():
            continue
        order = int(run_name.split("-")[1].split("_")[0])
        s = next(x for x in STEPS if (x[1], x[0]) == (model, order))
        base = {
            "model": model,
            "order": order,
            "step": s[2],
            "decision": s[3] + " Scored once on 2026, with the battery layer.",
            "features": s[4] + "_energy",
            "train_on": s[5],
            "period": "2026",
        }
        found.append(results(work, base, run_name))
    return found


def main():
    jobs = [(s, p) for s in STEPS for p in PERIODS]
    with ThreadPoolExecutor(JOBS) as pool:
        done = list(pool.map(lambda j: run(*j), jobs))
    done += holdout()
    rows = [r[0] for r in done]
    out = {
        "rows": rows,
        "conditions": [c for r in done for c in r[1]],
        "races": [x for r in done for x in r[2]],
        "meta": [
            {
                "label": "decision_ladder.py",
                "value": Path(__file__).read_text(),
                "type": "code",
                "lang": "python",
            },
            {
                "label": "Input",
                "value": "data/features/pace_laps.parquet (2018-26 races): the ladder scored on "
                "2020-25, the chosen versions once on 2026",
            },
            {"label": "Run at", "value": datetime.now(UTC).isoformat(timespec="seconds")},
        ],
    }
    (OUT / "decisions.json").write_text(json.dumps(out, indent=1))
    print("wrote", OUT / "decisions.json", len(rows), "runs")


if __name__ == "__main__":
    main()
