"""Sector times: what the field shows right now, and a model that predicts each sector.

Each lap has three sector times (they add up to the lap time exactly). Measured against
the weekend's own sector split, they show where on the track pace is changing: a wind
that turns into a straight, a drying line in one sector, the track rubbering in.

    share_s{k}             sector k's share of a lap, from the weekend's practice and
                           qualifying push laps: known before the race
    s{k}_ratio             sector time / (reference lap x share): 1.0 is pole pace there
    last_s{k}_ratio        the driver's sector k on their last clean lap
    stint_median_s{k}_ratio  median of the driver's clean sector k so far this stint

The field's live features (pace.py's _field layer), from laps finished before this lap
started, within WINDOW_S:
    field_s{k}_drift       median over those laps of (sector ratio - that driver's stint
                           median before it): how much quicker or slower sector k is
                           running now than earlier in each car's stint, the car taken out
    field_drift            the same for the whole lap
    field_recent_ratio     median lap ratio of those laps

The sector model (target "sectors" in apps/pace.py) predicts each sector with the lap's
features plus that sector's own (SECTOR_FEATURES), and adds the three up to a lap time:
long_table turns the lap table into one row per lap and sector, to_laps turns the
predictions back.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

SECTORS = (1, 2, 3)
# The field's laps finished in the last five minutes; F1T_FIELD_WINDOW_S builds a table
# with another window, to compare.
WINDOW_S = int(os.environ.get("F1T_FIELD_WINDOW_S", "300"))
PUSH = 1.07  # practice and qualifying laps within 107% of the session's best set the split
# The same drift over the last two minutes only (pace.py's _field2 layer): fresher, if
# noisier, beside the five-minute figures.
SHORT_WINDOW_S = 120
FIELD_SHORT = ["field_drift_2m", *[f"field_s{k}_drift_2m" for k in SECTORS]]
# How wet the track is now: the share of the field's laps finished in the window on
# intermediates or full wets, and on full wets (pace.py's _wet layer).
# field_lap_change: the median change of the field's laps from each car's lap before,
# dry or wet: in the wet, the track drying (negative) or getting wetter (positive).
WETNESS = ["field_wet_share", "field_full_wet_share", "field_lap_change"]
FIELD_FEATURES = [
    "field_drift",
    "field_recent_ratio",
    *[f"field_s{k}_drift" for k in SECTORS],
]
# In the long table, one row per sector: these take the sector's values, and last_ratio
# and stint_median_ratio are the driver's on that sector.
SECTOR_FEATURES = [
    "sector",
    "share",
    "sector_headwind_ms",
    "sector_crosswind_ms",
    "field_sector_drift",
]


def sector_shares(curated: str | Path) -> pd.DataFrame:
    """season, round and share_s1..3: each sector's share of a push lap that weekend."""
    curated = Path(curated)
    parts = []
    for session_type in ("practice", "qualifying", "sprint_qualifying", "sprint"):
        folder = curated / "laps"
        cols = ["session_id", "season", "lap_time_ms", "sector1_ms", "sector2_ms", "sector3_ms"]
        laps = pd.read_parquet(folder, columns=cols, filters=[("session_type", "==", session_type)])
        parts.append(laps)
    laps = pd.concat(parts).dropna()
    laps = laps[laps["lap_time_ms"] > 0]
    best = laps.groupby("session_id")["lap_time_ms"].transform("min")
    laps = laps[laps["lap_time_ms"] <= best * PUSH]
    laps["round"] = laps["session_id"].str[5:7].astype(int)
    for k in SECTORS:
        laps[f"share_s{k}"] = laps[f"sector{k}_ms"] / laps["lap_time_ms"]
    shares = laps.groupby(["season", "round"])[[f"share_s{k}" for k in SECTORS]].median()
    shares = shares.div(shares.sum(axis=1), axis=0)  # a split that adds up to one lap
    return shares.reset_index().astype({"season": "int64", "round": "int64"})


def add_sector_ratios(laps: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """The lap table with share_s{k}, s{k}_ratio and the driver's history per sector."""
    cols = [c for c in laps if c.startswith(("share_s", "s1_", "s2_", "s3_"))]
    cols += [c for c in laps if c.startswith(("last_s", "stint_median_s"))]
    laps = laps.drop(columns=cols)
    keyed = laps.astype({"season": "int64", "round": "int64"})
    laps = keyed.merge(shares, on=["season", "round"], how="left")
    laps.index = keyed.index
    order = laps.index
    laps = laps.sort_values(["session_id", "driver", "lap_number"])
    for k in SECTORS:
        ref = laps["reference_ms"] * laps[f"share_s{k}"]
        laps[f"s{k}_ratio"] = laps[f"sector{k}_ms"].astype(float) / ref
        clean = laps[f"s{k}_ratio"].where(laps["clean"])
        by_driver = clean.groupby([laps["session_id"], laps["driver"]])
        laps[f"last_s{k}_ratio"] = by_driver.transform(lambda s: s.shift().ffill())
        by_stint = clean.groupby([laps["session_id"], laps["driver"], laps["stint"]])
        laps[f"stint_median_s{k}_ratio"] = by_stint.transform(
            lambda s: s.shift().expanding().median()
        )
    return laps.loc[order]


def _rolling(
    ended: pd.DataFrame, column: str, how: str = "median", window_s: int | None = None
) -> pd.Series:
    """Per session, the median (or mean) of column over laps that ended in the window
    (WINDOW_S unless given) before each lap's end (inclusive), indexed like ended."""
    window_s = window_s or WINDOW_S
    out = pd.Series(np.nan, index=ended.index)
    for _, group in ended.groupby("session_id"):
        values = group.set_index(pd.to_timedelta(group["lap_end_ms"], unit="ms"))[column]
        rolled = getattr(values.rolling(f"{window_s}s"), how)()
        out.loc[group.index] = rolled.to_numpy()
    return out


def add_field(laps: pd.DataFrame) -> pd.DataFrame:
    """The lap table with FIELD_FEATURES, from the field's laps finished before each lap
    started (add_sector_ratios first)."""
    laps = laps.drop(columns=[c for c in FIELD_FEATURES + FIELD_SHORT + WETNESS if c in laps])
    # Wet laps count too, so the field shows a track drying out or getting wetter.
    racing = laps["clean"] | laps.get("wet_clean", False)
    done = laps[racing & laps["lap_end_ms"].notna()].copy()
    done["lap_end_ms"] = done["lap_end_ms"].astype("float64")
    done = done.sort_values(["session_id", "lap_end_ms"])
    done["lap_drift"] = done["ratio"] - done["stint_median_ratio"]
    rolled = {
        "field_drift": _rolling(done, "lap_drift"),
        "field_recent_ratio": _rolling(done, "ratio"),
    }
    rolled["field_drift_2m"] = _rolling(done, "lap_drift", window_s=SHORT_WINDOW_S)
    if "last_any_ratio" in done:
        done["lap_change"] = done["ratio"] - done["last_any_ratio"]
        rolled["field_lap_change"] = _rolling(done, "lap_change")
    for k in SECTORS:
        done[f"drift_s{k}"] = done[f"s{k}_ratio"] - done[f"stint_median_s{k}_ratio"]
        rolled[f"field_s{k}_drift"] = _rolling(done, f"drift_s{k}")
        rolled[f"field_s{k}_drift_2m"] = _rolling(done, f"drift_s{k}", window_s=SHORT_WINDOW_S)
    field = done[["session_id", "lap_end_ms"]].assign(**rolled).sort_values("lap_end_ms")
    # Every timed lap counts towards the field's tyres, clean or not.
    tyres = laps[laps["lap_end_ms"].notna() & laps["compound"].notna()].copy()
    tyres["lap_end_ms"] = tyres["lap_end_ms"].astype("float64")
    tyres = tyres.sort_values(["session_id", "lap_end_ms"])
    tyres["wet"] = tyres["compound"].isin(["INTERMEDIATE", "WET"]).astype(float)
    tyres["full_wet"] = (tyres["compound"] == "WET").astype(float)
    tyres = tyres[["session_id", "lap_end_ms"]].assign(
        field_wet_share=_rolling(tyres, "wet", "mean"),
        field_full_wet_share=_rolling(tyres, "full_wet", "mean"),
    )
    field = pd.merge_asof(
        tyres.sort_values("lap_end_ms"),
        field,
        on="lap_end_ms",
        by="session_id",
        direction="backward",
        tolerance=float(WINDOW_S * 1000),
    ).sort_values("lap_end_ms")
    out = laps.assign(_row=np.arange(len(laps)))
    timed = out.dropna(subset=["lap_start_ms"]).copy()
    timed["lap_start_ms"] = timed["lap_start_ms"].astype("float64")
    timed = pd.merge_asof(
        timed.sort_values("lap_start_ms")[["_row", "session_id", "lap_start_ms"]],
        field,
        left_on="lap_start_ms",
        right_on="lap_end_ms",
        by="session_id",
        direction="backward",
        allow_exact_matches=False,  # a lap that ends as this one starts is this car's own
        tolerance=float(WINDOW_S * 1000),
    )
    found = [c for c in [*FIELD_FEATURES, *FIELD_SHORT, *WETNESS] if c in timed]
    out = out.merge(timed[["_row", *found]], on="_row", how="left")
    out.index = laps.index
    return out.drop(columns="_row")


def long_table(laps: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per lap and sector, with the lap's features and the sector's own, named so
    pace.walk_forward runs on it unchanged: ratio, reference_ms, lap_time_ms, last_ratio
    and stint_median_ratio are the sector's."""
    keep = ["season", "round", "event", "driver", "lap_number", "clean", "clean_racing"]
    keep += ["lap_condition", *(m for m in ("wet_clean", "clean_racing_wet") if m in laps)]
    base = laps[list(dict.fromkeys(keep + [f for f in features if f in laps]))]
    parts = []
    for k in SECTORS:
        ref = laps["reference_ms"] * laps[f"share_s{k}"]
        part = base.assign(
            sector=float(k),
            share=laps[f"share_s{k}"],
            ratio=laps[f"s{k}_ratio"],
            reference_ms=ref,
            lap_time_ms=laps[f"sector{k}_ms"].astype(float),
            last_ratio=laps[f"last_s{k}_ratio"],
            stint_median_ratio=laps[f"stint_median_s{k}_ratio"],
            sector_headwind_ms=laps.get(f"headwind_s{k}_ms", np.nan),
            sector_crosswind_ms=laps.get(f"crosswind_s{k}_ms", np.nan),
            field_sector_drift=laps.get(f"field_s{k}_drift", np.nan),
            field_sector_drift_2m=laps.get(f"field_s{k}_drift_2m", np.nan),
            sector_last_clip_m=laps.get(f"last_s{k}_clip_m", np.nan),
            sector_last_coast_m=laps.get(f"last_s{k}_coast_m", np.nan),
            sector_last_brake_m=laps.get(f"last_s{k}_brake_m", np.nan),
        )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def to_laps(predictions: pd.DataFrame) -> pd.DataFrame:
    """Sector predictions added up to one row per lap; laps missing a sector are left out."""
    key = ["season", "round", "event", "driver", "lap_number"]
    marks = [c for c in ("clean", "clean_racing", "lap_condition", "wet_clean") if c in predictions]
    sums = ["lap_time_ms", "reference_ms", "model_ms", "median_ms", "last_lap_ms"]
    grouped = predictions.groupby(key, sort=False)
    laps = grouped[sums].sum(min_count=1)
    laps["sectors"] = grouped.size()
    laps[marks] = grouped[marks].first()
    laps["has_history"] = grouped["has_history"].all()
    return laps[laps["sectors"] == len(SECTORS)].drop(columns="sectors").reset_index()
