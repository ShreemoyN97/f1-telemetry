"""M5, tyre wear: how much each compound slows down per lap at this race.

What a race showed (the target): per race, one least-squares fit over every clean racing
lap of the race,

    lap time (s) = driver's level + fuel * lap number + offset[compound]
                   + wear[compound] * tyre age

Fuel (the lap-by-lap gain as the car gets lighter) and wear are told apart by the pit
stops: a new set resets the tyre age, not the lap number. Compounds are named by their
place in the weekend's allocation (hard, medium, soft), whatever Pirelli's C number.

What is known before the race (the evidence): practice long runs at this event (each
compound's lap-by-lap change in a run, fuel and wear together, as pace.long_runs
measures it), the wear the last time the race ran on this layout, and track temperature.
The predictor is fitted per compound on earlier seasons only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace

COMPOUNDS = {0: "HARD", 1: "MEDIUM", 2: "SOFT"}  # compound_rank within the weekend
MIN_LAPS = 40  # laps on a compound in a race to measure its wear
MIN_AGE_SPREAD = 8  # tyre ages it covers
FUEL_TYPICAL = -0.058  # s a lap: the median race fit, 2018-26
FUEL_RANGE = (-0.15, 0.0)  # a race's own fuel fit outside this is not believed


def _rank_name(rank: pd.Series) -> pd.Series:
    return rank.map(COMPOUNDS)


def race_wear(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per race: fuel (s a lap) and per compound its wear (s per lap of tyre age) and
    offset (s against the hard), with laps and stints behind each. Returns (compounds,
    races)."""
    laps = table[table["clean_racing"].fillna(False).astype(bool)].copy()
    laps = laps[laps["compound_rank"].isin(COMPOUNDS)]
    laps["tyre"] = _rank_name(laps["compound_rank"])
    laps["y"] = laps["lap_time_ms"] / 1000
    rows, races = [], []
    for (season, rnd, event), d in laps.groupby(["season", "round", "event"]):
        d = d.dropna(subset=["y", "tyre_life_laps", "lap_number"])
        counts = d.groupby("tyre").agg(
            laps=("y", "size"), spread=("tyre_life_laps", lambda a: a.max() - a.min())
        )
        counts["stints"] = d.drop_duplicates(["driver", "stint"]).groupby("tyre").size()
        ok = counts[(counts["laps"] >= MIN_LAPS) & (counts["spread"] >= MIN_AGE_SPREAD)]
        d = d[d["tyre"].isin(ok.index)]
        if d["tyre"].nunique() < 1 or d["driver"].nunique() < 5:
            continue
        drivers = pd.get_dummies(d["driver"]).to_numpy(float)
        tyres = list(ok.index)
        age = np.column_stack([(d["tyre"] == t) * d["tyre_life_laps"].astype(float) for t in tyres])
        offsets = [(d["tyre"] == t).to_numpy(float) for t in tyres[1:]]
        y = d["y"].to_numpy(float)
        lap = d["lap_number"].to_numpy(float)
        X = np.column_stack([drivers, lap, age, *offsets])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        k = drivers.shape[1]
        fuel, fixed = beta[k], False
        if not FUEL_RANGE[0] <= fuel <= FUEL_RANGE[1]:
            # fuel and wear not told apart here (a compound run in one part of the race
            # only): take the typical fuel gain and fit the rest
            fuel, fixed = FUEL_TYPICAL, True
            X = np.column_stack([drivers, age, *offsets])
            rest, *_ = np.linalg.lstsq(X, y - fuel * lap, rcond=None)
            beta = np.r_[rest[:k], fuel, rest[k:]]
            X = np.column_stack([drivers, lap, age, *offsets])
        wear = beta[k + 1 : k + 1 + len(tyres)]
        off = np.r_[0.0, beta[k + 1 + len(tyres) :]]
        resid = d["y"].to_numpy(float) - X @ beta
        races.append(
            {"season": season, "round": rnd, "event": event, "fuel": fuel, "fuel_fixed": fixed,
             "laps": len(d),
             "resid_s": float(np.median(np.abs(resid)))}
        )  # fmt: skip
        for t, w, o in zip(tyres, wear, off, strict=True):
            rows.append(
                {"season": season, "round": rnd, "event": event, "tyre": t, "wear": w,
                 "offset": o, "laps": int(ok.loc[t, "laps"]), "stints": int(ok.loc[t, "stints"])}
            )  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(races)


def practice_wear(curated: str | Path) -> pd.DataFrame:
    """Per event and compound: the median lap-by-lap change over practice long runs
    (s a lap; fuel burn and wear together), and the runs behind it."""
    laps = pace._read(Path(curated), "laps", session_type="practice")
    laps = laps[laps["lap_time_ms"].notna()]
    runs = pace.long_runs(laps)
    if runs.empty:
        return pd.DataFrame(columns=["event", "tyre", "practice", "practice_runs"])
    # slope is per lap as a fraction of the run's median lap: back to seconds
    runs["slope_s"] = runs["slope"] * runs["lap_time_ms"] / 1000
    per_run = runs.drop_duplicates(["session_id", "driver", "compound", "slope"])
    # practice names the compound; its rank at the weekend comes from the race table
    return (
        per_run.groupby(["event", "compound"])
        .agg(practice=("slope_s", "median"), practice_runs=("slope_s", "size"))
        .reset_index()
    )


def evidence(curated: str | Path, table: pd.DataFrame, wear: pd.DataFrame) -> pd.DataFrame:
    """wear with what was known before each race: practice, the last race on this
    layout, track temperature and its gap to practice."""
    curated = Path(curated)
    names = table[["event", "compound", "compound_rank"]].dropna().drop_duplicates()
    names = names[names["compound_rank"].isin(COMPOUNDS)]
    names["tyre"] = _rank_name(names["compound_rank"])
    prac = practice_wear(curated).merge(
        names[["event", "compound", "tyre"]], on=["event", "compound"]
    )
    prac = prac.groupby(["event", "tyre"])[["practice", "practice_runs"]].median().reset_index()
    out = wear.merge(prac, on=["event", "tyre"], how="left")
    lay = pd.read_parquet(curated / "event_layouts")[["season", "round", "layout_id"]]
    out = out.merge(lay, on=["season", "round"], how="left").sort_values(["season", "round"])
    out["last"] = out.groupby(["layout_id", "tyre"])["wear"].shift()
    w = pd.read_parquet(curated / "weather", columns=["session_id", "track_temp_c"])
    w["event"] = w["session_id"].str.rsplit("-", n=1).str[0]
    w["code"] = w["session_id"].str.rsplit("-", n=1).str[1]
    temp = w.groupby(["event", "code"])["track_temp_c"].mean().unstack()
    practice = [c for c in ("FP1", "FP2", "FP3") if c in temp]
    temps = pd.DataFrame(
        {"temp": temp.get("R"), "temp_gap": temp.get("R") - temp[practice].mean(axis=1)}
    ).reset_index()
    return out.merge(temps, on="event", how="left")


PLAUSIBLE = (-0.1, 0.4)  # s per lap of tyre age: race fits outside are not learned from
RIDGE = 1e-3  # per training race, on the gaps to the compound's mean (s a lap)


def _gaps(d: pd.DataFrame, mean: float) -> np.ndarray:
    """Practice (fuel burn taken out) and the last race on this layout, each as its gap
    to the compound's mean wear; 0 where missing."""
    practice = (d["practice"] - FUEL_TYPICAL).fillna(mean) - mean
    last = d["last"].fillna(mean) - mean
    return np.column_stack([practice.to_numpy(float), last.to_numpy(float)])


def walk_forward(ev: pd.DataFrame, test_seasons, min_seasons: int = 2) -> pd.DataFrame:
    """Per race and compound, the predicted wear (s per lap of tyre age): the compound's
    median over earlier seasons, moved by practice and the last race on this layout with
    weights fitted per compound on earlier seasons (ridge). Better than the compound's
    median alone in every period, 2020-26. base_mean is that median, for comparison."""
    ev = ev[ev["wear"].between(*PLAUSIBLE) | ev["wear"].isna()]
    out = []
    for season in sorted(set(test_seasons)):
        train = ev[(ev["season"] < season) & ev["wear"].notna()]
        if train["season"].nunique() < min_seasons:
            continue
        for tyre, t in ev[ev["season"] == season].groupby("tyre"):
            tr = train[train["tyre"] == tyre]
            mean = float(tr["wear"].median())
            A, y = _gaps(tr, mean), tr["wear"].to_numpy(float) - mean
            b = np.linalg.solve(A.T @ A + RIDGE * len(tr) * np.eye(2), A.T @ y)
            out.append(
                t.assign(predicted=mean + _gaps(t, mean) @ b, base_mean=mean,
                         w_practice=b[0], w_last=b[1])
            )  # fmt: skip
    return pd.concat(out, ignore_index=True)
