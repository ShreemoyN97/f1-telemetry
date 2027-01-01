"""Models from AWS's open-source tools, tried against the pace model (an experiment).

- AutoGluon: Amazon's AutoML. It trains LightGBM, CatBoost, XGBoost and a neural network
  on the same features as the pace model and stacks them (model kind "autogluon").
- Mitra: Amazon's pretrained model for tables, run through AutoGluon. It reads up to
  10,000 example laps as worked examples and predicts from them, with no fine-tuning on
  CPU (model kind "mitra").
- Chronos-Bolt: Amazon's pretrained forecaster. It reads only a driver's pace on the clean
  laps so far in the race and forecasts the next lap, with no features and no training
  (model kind "chronos").

The weights come from Hugging Face inside the training task; no lap data leaves it.
All three need the automl image (deploy/aws/docker/Dockerfile.automl), not the training image.
"""

from __future__ import annotations

import tempfile
from typing import Any

import numpy as np
import pandas as pd

KINDS = ("autogluon", "mitra", "chronos", "chronos2", "chronos2_cov")
AUTOGLUON_SECONDS = 120  # per race: each race is trained again on every earlier race
MITRA_SECONDS = 900  # Mitra on CPU is slow: per race
AUTOGLUON_MODELS = {"GBM": {}, "CAT": {}, "XGB": {}, "NN_TORCH": {}}
MITRA_ROWS = 4_000  # 10,000 needs about 35 GB on CPU; the task has 28
CHRONOS_MODEL = "amazon/chronos-bolt-base"
CHRONOS_CONTEXT = 64  # laps of a driver's race the forecaster reads at most
CHRONOS_BATCH = 512


def _plain(X: pd.DataFrame) -> pd.DataFrame:
    """Every column as plain float64, missing as NaN: AutoGluon misreads pandas' nullable
    Int64 and Float64 columns."""
    return pd.DataFrame(
        {c: pd.to_numeric(X[c], errors="coerce").astype("float64") for c in X},
    ).reset_index(drop=True)


class AutoGluonRegressor:
    """fit / predict like a scikit-learn regressor, so walk_forward can use it as it is.

    kind "autogluon": LightGBM, CatBoost, XGBoost and a neural network, stacked, on every
    training lap, for AUTOGLUON_SECONDS. kind "mitra": Mitra on the last MITRA_ROWS laps
    (the table is in race order, so these are the most recent races)."""

    def __init__(self, kind: str = "autogluon", seconds: int | None = None):
        self.kind = kind
        self.seconds = seconds or (MITRA_SECONDS if kind == "mitra" else AUTOGLUON_SECONDS)

    def fit(self, X: pd.DataFrame, y: pd.Series, sample_weight: Any = None):
        from autogluon.tabular import TabularPredictor

        data = _plain(X)
        data["_y"] = np.asarray(y, dtype=float)
        weight = None
        if sample_weight is not None:
            data["_w"] = np.asarray(sample_weight, dtype=float)
            weight = "_w"
        if self.kind == "mitra":
            data = data.tail(MITRA_ROWS)
            models = {"MITRA": {"fine_tune": False}}
        else:
            models = AUTOGLUON_MODELS
        self._dir = tempfile.mkdtemp(prefix="ag-")
        self.predictor = TabularPredictor(
            label="_y",
            problem_type="regression",
            eval_metric="mean_absolute_error",  # the score the pace model is judged on
            sample_weight=weight,
            path=self._dir,
            verbosity=2 if self.kind == "mitra" else 0,  # Mitra's log, to see why it stops
        ).fit(
            data,
            hyperparameters=models,
            time_limit=self.seconds,
            num_gpus=0,
            fit_weighted_ensemble=self.kind != "mitra",
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predictor.predict(_plain(X)).to_numpy(dtype=float)


def contexts(laps: pd.DataFrame, rows: pd.DataFrame) -> list[np.ndarray]:
    """For each row (a lap to predict), the driver's pace on clean laps before it in the
    same race, oldest first, at most CHRONOS_CONTEXT laps."""
    clean = laps[laps["clean"]].sort_values("lap_number")
    history = {
        key: (g["lap_number"].to_numpy(), g["ratio"].to_numpy(dtype=float))
        for key, g in clean.groupby(["season", "round", "driver"])
    }
    out = []
    for season, rnd, driver, lap in rows[["season", "round", "driver", "lap_number"]].itertuples(
        index=False
    ):
        laps_done, ratios = history.get((season, rnd, driver), (np.array([]), np.array([])))
        out.append(ratios[laps_done < lap][-CHRONOS_CONTEXT:])
    return out


def chronos_forecast(series: list[np.ndarray], model: str = CHRONOS_MODEL) -> np.ndarray:
    """The median forecast of the next value of each series (NaN for an empty one)."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(model, device_map="cpu", dtype=torch.float32)
    out = np.full(len(series), np.nan)
    todo = [i for i, s in enumerate(series) if len(s)]
    for start in range(0, len(todo), CHRONOS_BATCH):
        batch = todo[start : start + CHRONOS_BATCH]
        inputs = [torch.tensor(series[i], dtype=torch.float32) for i in batch]
        quantiles, _ = pipeline.predict_quantiles(
            inputs, prediction_length=1, quantile_levels=[0.5]
        )
        out[batch] = quantiles[:, 0, 0].numpy()
    return out


class _Placeholder:
    """Fits nothing and predicts NaN: walk_forward's rows and baselines, without a model."""

    def fit(self, X, y, **kw):
        return self

    def predict(self, X):
        return np.full(len(X), np.nan)


def chronos_walk_forward(
    laps: pd.DataFrame,
    test_seasons,
    test_rounds=None,
    train_on: str = "clean",
    covariates: list[str] | None = None,
    version: int = 1,
) -> pd.DataFrame:
    """walk_forward's predictions, with Chronos-Bolt's forecast as the model. A lap with
    no clean lap before it in the race (the first laps) gets the driver's last lap, as
    the last-lap baseline does; has_context marks the laps Chronos really forecast."""
    from f1telemetry.models.pace import walk_forward

    rows = walk_forward(
        laps,
        ["last_ratio"],
        test_seasons,
        _Placeholder,
        train_on=train_on,
        test_rounds=test_rounds,
    )
    test = laps[laps["season"].isin(set(test_seasons))]
    if version == 2:
        ratio = chronos2_forecast(test, rows, covariates or [])
    else:
        ratio = chronos_forecast(contexts(test, rows))
    rows["has_context"] = ~np.isnan(ratio)
    rows["model_ms"] = np.where(
        rows["has_context"], ratio * rows["reference_ms"], rows["last_lap_ms"]
    )
    return rows


# --- Chronos-2: the forecaster with covariates ---------------------------------------
CHRONOS2_MODEL = "amazon/chronos-2"


def chronos2_forecast(
    laps: pd.DataFrame, rows: pd.DataFrame, covariates: list[str], model: str = CHRONOS2_MODEL
) -> np.ndarray:
    """Chronos-2's median forecast of each row's pace. Each row's series is the driver's
    clean laps before it in the race; with covariates, their values on those laps and on
    the lap being predicted go in too (every feature is known before a lap starts), and
    all cars on the same lap of a race are forecast together (cross-learning), so
    covariates that hold for a whole race, like qualifying gaps, can be compared across
    cars. Empty history: NaN."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(model, device_map="cpu", dtype=torch.float32)
    clean = laps[laps["clean"]].sort_values("lap_number")
    cols = [c for c in covariates if c in laps]
    values = lambda frame: {  # noqa: E731
        c: pd.to_numeric(frame[c], errors="coerce").astype(float).fillna(0.0).to_numpy()
        for c in cols
    }
    history = {key: g for key, g in clean.groupby(["season", "round", "driver"])}
    full = laps.set_index(["season", "round", "driver", "lap_number"])
    full = full[~full.index.duplicated()]
    out = np.full(len(rows), np.nan)
    keyed = rows.reset_index(drop=True)
    for _, group in keyed.groupby(["season", "round", "lap_number"]):
        inputs, where = [], []
        for i, r in group.iterrows():
            h = history.get((r["season"], r["round"], r["driver"]))
            if h is None:
                continue
            h = h[h["lap_number"] < r["lap_number"]].tail(CHRONOS_CONTEXT)
            if h.empty:
                continue
            item = {"target": h["ratio"].to_numpy(dtype=float)}
            if cols:
                key = (r["season"], r["round"], r["driver"], r["lap_number"])
                if key not in full.index:
                    continue
                item["past_covariates"] = values(h)
                item["future_covariates"] = values(full.loc[[key]])
            inputs.append(item)
            where.append(i)
        if not inputs:
            continue
        quantiles, _ = pipeline.predict_quantiles(
            inputs,
            prediction_length=1,
            quantile_levels=[0.5],
            cross_learning=bool(cols),
            batch_size=max(256, len(inputs) * (len(cols) + 1)),
        )
        out[where] = [float(q[0, 0, 0]) for q in quantiles]
    return out
