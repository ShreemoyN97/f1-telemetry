"""Build the race pace training table, and train and score the pace model.

    f1t-pace build --curated data/curated --out data/features/pace_laps.parquet
    f1t-pace train --data data/features --model-dir models/pace --test-seasons 2021

train scores the model race by race on --test-seasons (each race predicted from earlier
races only), then fits the final model on every race and saves it.

The same command runs in the training container, locally under Docker or on SageMaker.
There SageMaker's folders are the defaults: data from /opt/ml/input/data/train, settings
from /opt/ml/input/config/hyperparameters.json, the model to /opt/ml/model and the
scores to /opt/ml/output/data. Command-line options override them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

# pace.FEATURE_SETS, named here so the command starts without importing pandas: each
# base set with any of the layers (see pace.layer_names), at most one of _cars and _shape.
BASE_NAMES = [
    "pre_race",
    "in_race",
    "pre_race_anchored",
    "in_race_anchored",
    "in_race_context",
    "in_race_anchored_context",
]
FEATURE_NAMES = [
    f"{name}{car}{rel}{street}{upg}{spec}{team}{mate}{en}"
    for name in BASE_NAMES
    for car in ("", "_cars", "_shape")
    for rel in ("", "_rel")
    for street in ("", "_street")
    for upg in ("", "_upg")
    for spec in ("", "_specs")
    for team in ("", "_team")
    for mate in ("", "_mate")
    for en in ("", "_energy")
]

OPT_ML = Path(os.environ.get("SM_OPT_ML", "/opt/ml"))
DEFAULTS = {
    "data": os.environ.get("SM_CHANNEL_TRAIN", str(OPT_ML / "input/data/train")),
    "model_dir": os.environ.get("SM_MODEL_DIR", str(OPT_ML / "model")),
    "output_dir": os.environ.get("SM_OUTPUT_DATA_DIR", str(OPT_ML / "output/data")),
    "hyperparameters": str(OPT_ML / "input/config/hyperparameters.json"),
}
MODEL_PARAMS = (
    "max_iter",
    "learning_rate",
    "max_leaf_nodes",
    "l2_regularization",
    "random_state",
    "min_samples_leaf",  # laps a leaf needs: larger fits less noise between teams
    "max_features",  # share of features each split may look at
)
INT_PARAMS = ("max_iter", "max_leaf_nodes", "random_state", "min_samples_leaf")
TABLE = "pace_laps.parquet"


def build(args: argparse.Namespace) -> None:
    from f1telemetry.pace import build_laps

    laps = build_laps(args.curated)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    laps.to_parquet(out, index=False)
    races = laps.groupby("season")["session_id"].nunique().to_dict()
    print(f"{out}: {len(laps)} laps, {int(laps['clean'].sum())} clean, races {races}")


def _settings(args: argparse.Namespace) -> dict:
    """Hyperparameters from SageMaker's file, overridden by command-line options.

    SageMaker passes every value as a string, so numbers are converted here.
    """
    from f1telemetry.pace import DEFAULT_FEATURES, DEFAULT_TRAIN_ON

    settings: dict = {
        "features": DEFAULT_FEATURES["in_race"],
        "test_seasons": "",
        "train_on": DEFAULT_TRAIN_ON,
    }
    path = Path(args.hyperparameters)
    if path.exists():
        settings.update(json.loads(path.read_text()))
    for key in ("features", "test_seasons", "train_on", *MODEL_PARAMS):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    for key in MODEL_PARAMS:
        if key in settings:
            settings[key] = float(settings[key])
            if key in INT_PARAMS:
                settings[key] = int(settings[key])
    seasons = str(settings["test_seasons"]).replace(" ", "")
    settings["test_seasons"] = [int(s) for s in seasons.split(",") if s]
    return settings


def train(args: argparse.Namespace) -> None:
    import joblib
    import pandas as pd

    from f1telemetry.pace import FEATURE_SETS, fit, make_model, races, score, walk_forward

    settings = _settings(args)
    features = FEATURE_SETS[settings["features"]]
    params = {k: settings[k] for k in MODEL_PARAMS if k in settings}

    data = Path(args.data)
    laps = pd.read_parquet(data / TABLE if data.is_dir() else data)
    print(f"{len(laps)} laps from {data}; features {settings['features']}; params {params}")
    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    if settings["test_seasons"]:
        started = time.monotonic()
        predictions = walk_forward(
            laps,
            features,
            settings["test_seasons"],
            lambda: make_model(settings["features"], **params),
            train_on=settings["train_on"],
        )
        clean = predictions[predictions["clean"]]
        by_race = score(clean, ["season", "round", "event"])
        by_race.to_csv(output_dir / "scores_by_race.csv")
        # Every lap by what happened on it: where the model misses, and by how much.
        score(predictions, ["lap_condition"]).sort_values("laps", ascending=False).to_csv(
            output_dir / "scores_by_condition.csv"
        )
        overall = score(clean).iloc[0]
        metrics = {
            f"{k}_mae_s": round(float(overall[k]), 4) for k in ("model", "median", "last_lap")
        }
        metrics["scored_laps"] = int(overall["laps"])
        racing = score(predictions[predictions["clean_racing"]]).iloc[0]
        for k in ("model", "last_lap"):
            metrics[f"clean_racing_{k}_mae_s"] = round(float(racing[k]), 4)
        metrics["clean_racing_laps"] = int(racing["laps"])
        # One "name=value" per line, for SageMaker's metric definitions to pick up.
        for name, value in metrics.items():
            print(f"{name}={value}")
        print(f"walk-forward took {time.monotonic() - started:.0f} s")

    model = fit(
        laps,
        features,
        lambda: make_model(settings["features"], **params),
        train_on=settings["train_on"],
    )
    joblib.dump(model, model_dir / "model.joblib")
    clean = laps[laps[settings["train_on"]]]
    trained_on = races(clean)
    meta = {
        "model": "race_pace",
        "target": "lap_time_ms / reference_ms"
        + (" / anchor (weekend long-run pace)" if "anchored" in settings["features"] else ""),
        "features": features,
        "feature_set": settings["features"],
        "train_on": settings["train_on"],
        "params": params,
        "trained_on": {"races": len(trained_on), "first": trained_on[0], "last": trained_on[-1]},
        "laps": len(clean),
        "walk_forward": {"test_seasons": settings["test_seasons"], **metrics},
    }
    (model_dir / "model.json").write_text(json.dumps(meta, indent=2))
    print(f"saved {model_dir / 'model.joblib'} trained on {len(trained_on)} races")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build the training table from the curated zone")
    b.add_argument("--curated", default="data/curated")
    b.add_argument("--out", default=f"data/features/{TABLE}")

    t = sub.add_parser("train", help="score race by race, then train the final model")
    t.add_argument("--data", default=DEFAULTS["data"], help=f"folder holding {TABLE}, or the file")
    t.add_argument("--model-dir", default=DEFAULTS["model_dir"])
    t.add_argument("--output-dir", default=DEFAULTS["output_dir"])
    t.add_argument("--hyperparameters", default=DEFAULTS["hyperparameters"])
    t.add_argument(
        "--features",
        choices=FEATURE_NAMES,
        help="anchored sets predict pace against the weekend's long runs, not pole",
    )
    t.add_argument("--test-seasons", help="seasons to score race by race, e.g. 2020,2021")
    t.add_argument(
        "--train-on",
        choices=["clean", "clean_racing"],
        help="laps to learn from: every clean lap, or only clean laps in clear air "
        "(no restarts, traffic or lapping); scoring is on clean laps either way",
    )
    t.add_argument("--max-iter", type=int)
    t.add_argument("--learning-rate", type=float)
    t.add_argument("--max-leaf-nodes", type=int)
    t.add_argument("--l2-regularization", type=float)
    t.add_argument("--random-state", type=int, help="seed for early stopping's held-back laps")
    t.add_argument("--min-samples-leaf", type=int)
    t.add_argument("--max-features", type=float)

    args = parser.parse_args(argv)
    if args.command == "build":
        build(args)
        return
    try:
        train(args)
    except Exception:
        # SageMaker shows this file as the job's failure reason.
        failure = OPT_ML / "output/failure"
        if failure.parent.exists():
            failure.write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main(sys.argv[1:])
