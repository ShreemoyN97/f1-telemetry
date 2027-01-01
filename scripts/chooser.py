"""Mixed races: choose between the dry and the wet model lap by lap, and compare.

    WET_TABLE=<pace_laps with wetness> .venv/bin/python scripts/chooser.py

The chooser blends the two models' predictions with a weight set by how wet the track
is right now (GATE features):

    weight = 1 / (1 + exp(-(a + b . wetness)))     prediction = weight x wet + (1 - weight) x dry

It is fitted race by race over 2020-25 on the predictions for earlier races only (each
of those already made without seeing its own race), by least absolute error. Until the
earlier races hold MIN_WET_LAPS wet laps it falls back to a rule: the wet model on wet
tyres or in rain, else the dry model.

Scored on three kinds of lap: dry races, crossover laps (slicks in a race that had wet
running) and wet laps, against the dry model, the wet model, the rule, the single models
that learn both (experiments.py mixed) and the driver's last lap, dry or wet.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OUT = Path("output/decisions/experiments")
PERIODS = ("2020-21", "2022-23", "2024-25")
KEY = ["season", "round", "driver", "lap_number"]
GATE = [
    "field_wet_share",
    "field_full_wet_share",
    "rain_30min_mm",
    "rain_60min_mm",
    "wet_compound",
    "rain_station",
]
MIN_WET_LAPS = 200
MODELS = {
    "dry": ("sectors", "in_race-12_field_sectors"),  # step 13: field now, by sector
    # Wet laps only, each lap against the driver's last one (experiments.py wet2).
    "wet": ("wet2", "wet-last-tuned"),
    # One model of every lap, with the wetness level: against pole, and against the
    # driver's last lap.
    "one_vs_pole": ("mixed", "one-untuned"),
    "one_vs_last": ("wet2", "all-last-untuned"),
}


def _gate(params: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(params[0] + X @ params[1:])))


def fit_gate(X: np.ndarray, dry: np.ndarray, wet: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """The gate's parameters that minimise the blend's mean absolute error."""

    def loss(params):
        w = _gate(params, X)
        return np.mean(np.abs(w * wet + (1 - w) * dry - actual))

    start = np.zeros(X.shape[1] + 1)
    start[0] = -3.0  # start near "dry", most laps are
    return minimize(loss, start, method="Powell", options={"maxiter": 20000}).x


def predictions(table: pd.DataFrame) -> pd.DataFrame:
    """Every model's predicted lap time on the test laps of 2020-25, with conditions."""
    merged = None
    for name, (experiment, run) in MODELS.items():
        parts = [
            pd.read_parquet(OUT / experiment / f"{run}-{p}" / "output" / "predictions.parquet")
            for p in PERIODS
        ]
        p = pd.concat(parts)[[*KEY, "model_ms", "lap_time_ms"]]
        p = p.rename(columns={"model_ms": name})
        merged = p if merged is None else merged.merge(p.drop(columns="lap_time_ms"), on=KEY)
    cols = [*KEY, "session_id", "clean", "wet_clean", "reference_ms", "last_any_ratio", *GATE]
    laps = table[cols].astype({"season": "int64", "round": "int64"})
    merged = merged.astype({"season": "int64", "round": "int64"}).merge(laps, on=KEY)
    merged = merged[merged["clean"] | merged["wet_clean"]].copy()
    wet_race = merged.groupby("session_id")["wet_clean"].transform("any")
    merged["condition"] = np.where(
        merged["wet_clean"], "wet", np.where(wet_race, "crossover", "dry race")
    )
    merged["last_lap"] = merged["last_any_ratio"] * merged["reference_ms"]
    rule = (merged["wet_compound"] > 0) | (merged["rain_station"] > 0)
    merged["rule"] = np.where(rule, merged["wet"], merged["dry"])
    return merged


def choose(laps: pd.DataFrame) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    """The chooser's prediction for each lap, from a gate fitted on earlier races; and
    the last fit's parameters and the features' scale."""
    X_all = laps[GATE].fillna(0.0).to_numpy(float)
    scale = X_all.std(axis=0)
    scale[scale == 0] = 1.0
    X_all = X_all / scale
    out = pd.Series(np.nan, index=laps.index)
    order = sorted(set(zip(laps["season"], laps["round"], strict=True)))
    race = list(zip(laps["season"], laps["round"], strict=True))
    race = pd.Series(race, index=laps.index)
    params, fitted_on = None, 0
    for i, key in enumerate(order):
        here = race == key
        before = race.isin(order[:i])
        wet_before = int((before & laps["wet_clean"]).sum())
        if wet_before >= MIN_WET_LAPS and (params is None or wet_before > fitted_on):
            b = before.to_numpy()
            params = fit_gate(
                X_all[b],
                laps["dry"].to_numpy()[b],
                laps["wet"].to_numpy()[b],
                laps["lap_time_ms"].to_numpy()[b],
            )
            fitted_on = wet_before  # refit only when new wet laps arrive
        h = here.to_numpy()
        if params is None:
            out[here] = laps.loc[here, "rule"]
        else:
            w = _gate(params, X_all[h])
            out[here] = w * laps.loc[here, "wet"].to_numpy() + (1 - w) * laps.loc[here, "dry"]
    return out, params, scale


def main():
    table = pd.read_parquet(os.environ["WET_TABLE"])
    laps = predictions(table)
    laps["chooser"], params, scale = choose(laps)
    names = ["dry", "wet", "rule", "one_vs_pole", "one_vs_last", "chooser", "last_lap"]
    rows = []
    for condition, group in [("all", laps), *laps.groupby("condition")]:
        row = {"condition": condition, "laps": len(group)}
        for n in names:
            row[n] = round(float((group[n] - group["lap_time_ms"]).abs().mean() / 1000), 4)
        rows.append(row)
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    weights = {"intercept": round(float(params[0]), 3)}
    weights |= dict(zip(GATE, np.round(params[1:] / scale, 3).tolist(), strict=True))
    print("gate (last fit, per unit of each feature):", weights)
    (OUT / "chooser.json").write_text(json.dumps({"scores": rows, "gate": weights}, indent=1))


if __name__ == "__main__":
    main()
