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
    f"{name}{car}{rel}{street}{upg}{spec}{team}{mate}{en}{ers}{wx}{field}{field2}{wet}{m4}"
    for name in BASE_NAMES
    for car in ("", "_cars", "_shape")
    for rel in ("", "_rel")
    for street in ("", "_street")
    for upg in ("", "_upg")
    for spec in ("", "_specs")
    for team in ("", "_team")
    for mate in ("", "_mate")
    for en in ("", "_energy")
    for ers in ("", "_ers")
    for wx in ("", "_wx")
    for field in ("", "_field")
    for field2 in ("", "_field2")
    for wet in ("", "_wet")
    for m4 in ("", "_m4")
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
    from f1telemetry.models.pace import build_laps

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
    from f1telemetry.models.pace import DEFAULT_FEATURES, DEFAULT_TARGET, DEFAULT_TRAIN_ON

    settings: dict = {
        "features": DEFAULT_FEATURES["in_race"],
        "test_seasons": "",
        "test_rounds": "",
        "era_weight": 1.0,
        "synthetic_share": 0.0,
        "model_kind": "hgb",
        "anchor": "",
        "train_on": DEFAULT_TRAIN_ON,
        "target": None,
    }
    path = Path(args.hyperparameters)
    if path.exists():
        settings.update(json.loads(path.read_text()))
    keys = (
        "features", "test_seasons", "test_rounds", "era_weight", "synthetic_share",
        "model_kind", "anchor", "train_on", "target",
    )  # fmt: skip
    for key in (*keys, *MODEL_PARAMS):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    for key in MODEL_PARAMS:
        if key in settings:
            settings[key] = float(settings[key])
            if key in INT_PARAMS:
                settings[key] = int(settings[key])
    if not settings["target"]:
        settings["target"] = DEFAULT_TARGET.get(settings["features"], "lap")
    seasons = str(settings["test_seasons"]).replace(" ", "")
    settings["test_seasons"] = [int(s) for s in seasons.split(",") if s]
    settings["era_weight"] = float(settings.get("era_weight") or 1.0)
    settings["synthetic_share"] = float(settings.get("synthetic_share") or 0.0)
    rounds = str(settings.get("test_rounds") or "").replace(" ", "")
    settings["test_rounds"] = [int(r) for r in rounds.split(",") if r]
    return settings


def train(args: argparse.Namespace) -> None:
    import joblib
    import pandas as pd

    from f1telemetry.models import sectors
    from f1telemetry.models.pace import FEATURE_SETS, fit, make_model, races, score, walk_forward

    settings = _settings(args)
    features = FEATURE_SETS[settings["features"]]
    params = {k: settings[k] for k in MODEL_PARAMS if k in settings}

    data = Path(args.data)
    laps = pd.read_parquet(data / TABLE if data.is_dir() else data)
    by_sector = settings["target"] == "sectors"
    # anchor: what an anchored model predicts each lap against. Default: the weekend's
    # practice long runs. m4_field: M4's field estimate; m4_team: M4's estimate for the
    # team (the field's, moved by the team's gap to it).
    if settings.get("anchor") == "m4_field":
        laps["anchor"] = laps["m4_field_ratio"].fillna(laps["anchor"])
    elif settings.get("anchor") == "m4_team":
        team = laps["m4_field_ratio"] * (1 + laps["m4_team_delta"])
        laps["anchor"] = team.fillna(laps["anchor"])
    from f1telemetry.models.pace import LastLapAnchored

    kind = settings.get("model_kind") or "hgb"

    def new_model():
        if kind in ("autogluon", "mitra"):  # an experiment: see f1telemetry.models.foundation
            from f1telemetry.models import foundation
            from f1telemetry.models.pace import ANCHORED, Anchored

            model = foundation.AutoGluonRegressor(kind)
            model = Anchored(model) if settings["features"] in ANCHORED else model
        else:
            model = make_model(settings["features"], **params)
        return LastLapAnchored(model) if settings["target"] == "vs_last_lap" else model

    if by_sector:
        # Predict each sector, then add the three up: one row per lap and sector.
        # An anchored set works as it is: the weekend's anchor scales each sector alike.
        extra = ["field_sector_drift_2m"] if "_field2" in settings["features"] else []
        if "_ers" in settings["features"]:
            from f1telemetry.processing import energymap

            extra += energymap.SECTOR_LIVE
        features = list(dict.fromkeys([*features, *sectors.SECTOR_FEATURES, *extra]))
        laps = sectors.long_table(laps, features + ["last_ratio"])
    print(f"{len(laps)} laps from {data}; features {settings['features']}; params {params}")
    model_dir, output_dir = Path(args.model_dir), Path(args.output_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = {}
    if settings["test_seasons"]:
        started = time.monotonic()
        if kind in ("chronos", "chronos2", "chronos2_cov"):
            from f1telemetry.models import foundation

            predictions = foundation.chronos_walk_forward(
                laps,
                settings["test_seasons"],
                settings["test_rounds"] or None,
                train_on=settings["train_on"],
                covariates=features if kind == "chronos2_cov" else None,
                version=1 if kind == "chronos" else 2,
            )
        else:
            predictions = walk_forward(
                laps,
                features,
                settings["test_seasons"],
                new_model,
                train_on=settings["train_on"],
                test_rounds=settings["test_rounds"] or None,
                era_weight=settings["era_weight"],
                synthetic_share=settings["synthetic_share"],
            )
        if by_sector:
            predictions = sectors.to_laps(predictions)
        # Every lap's prediction, to compare models on exactly the same laps.
        predictions.to_parquet(output_dir / "predictions.parquet", index=False)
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
        if "wet_clean" in predictions:
            wet = predictions[predictions["wet_clean"].fillna(False).astype(bool)]
            if len(wet):
                wet_score = score(wet).iloc[0]
                for k in ("model", "last_lap"):
                    metrics[f"wet_{k}_mae_s"] = round(float(wet_score[k]), 4)
                metrics["wet_laps"] = int(wet_score["laps"])
        if "has_context" in predictions:  # Chronos: laps it forecast, not the fallback
            metrics["chronos_forecast_laps"] = int(clean["has_context"].sum())
        # One "name=value" per line, for SageMaker's metric definitions to pick up.
        for name, value in metrics.items():
            print(f"{name}={value}")
        print(f"walk-forward took {time.monotonic() - started:.0f} s")

    if kind == "hgb":  # the experiments are scored only: no model to keep
        model = fit(
            laps,
            features,
            new_model,
            train_on=settings["train_on"],
        )
        joblib.dump(model, model_dir / "model.joblib")
    clean = laps[laps[settings["train_on"]]]
    trained_on = races(clean)
    meta = {
        "model": "race_pace",
        "target": (
            "each sector's time / its share of the reference lap, added up"
            if by_sector
            else "lap_time_ms / reference_ms"
        )
        + (" / anchor (weekend long-run pace)" if "anchored" in settings["features"] else "")
        + (" / the driver's last lap" if settings["target"] == "vs_last_lap" else ""),
        "features": features,
        "feature_set": settings["features"],
        "train_on": settings["train_on"],
        "params": params,
        "trained_on": {"races": len(trained_on), "first": trained_on[0], "last": trained_on[-1]},
        "laps": len(clean),
        "walk_forward": {
            "test_seasons": settings["test_seasons"],
            "test_rounds": settings["test_rounds"],
            "era_weight": settings["era_weight"],
            "synthetic_share": settings["synthetic_share"],
            "model_kind": kind,
            "anchor": settings.get("anchor") or "long runs",
            **metrics,
        },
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
    t.add_argument("--test-rounds", help="only these rounds of the test seasons, e.g. 1,2")
    t.add_argument("--era-weight", type=float, help="weight of laps from the race's own era")
    t.add_argument("--anchor", help="m4_field or m4_team: M4's estimate as the anchor")
    t.add_argument("--model-kind", help="hgb (default), or autogluon, mitra, chronos")
    t.add_argument(
        "--synthetic-share", type=float, help="synthetic laps' total weight, as a share of real"
    )
    t.add_argument(
        "--train-on",
        choices=["clean", "clean_racing", "clean_racing_wet", "wet_clean"],
        help="laps to learn from: every clean lap, or only clean laps in clear air "
        "(no restarts, traffic or lapping); scoring is on clean laps either way",
    )
    t.add_argument(
        "--target",
        choices=["lap", "sectors", "vs_last_lap"],
        help="predict the lap time, each sector's and add them up, or the lap against "
        "the driver's last lap, dry or wet (for wet laps)",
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
