"""Energy maps: where on the lap each car brakes, coasts, clips and deploys.

F1's feed has no battery channel. Each car's samples (about four a second: speed,
throttle, brake on/off, gear) show the effects, and each sample is placed on the lap by
distance (speed integrated over the lap, scaled to the session's typical lap length) and
by sector (from the lap's own sector times). Each gets one state:

    brake    brake on: recharging under braking
    coast    off throttle, off brake, above 120 km/h: lift and coast, saving or recharging
             before a corner
    part     part throttle
    clip     full throttle, top gears, above 200 km/h, speed falling: recharging at full
             throttle or the battery run dry
    unknown  the feed dropped out: throttle missing, speed held (left out of every total)
    deploy   full throttle and pulling harder than this car's own usual at that speed in
             this session: extra deployment (the weakest of the inferences)
    full     full throttle otherwise

    label_session   one row per sample with lap, sector, distance and state
    lap_energy      metres in each state per lap, whole lap and per sector (LAP_COLUMNS)
    lap_map         time share of each state per lap and 50 m of track (for drawings)
    build           lap_energy for every session of the given seasons and kinds

At 300 km/h a car moves about 20 m between samples, so zones are good and exact points
are not; brake is on or off, with no pressure.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["brake", "coast", "part", "full", "clip", "deploy"]
SECTORS = (1, 2, 3)
COAST_MIN_KPH = 120.0
CLIP_MIN_KPH = 200.0
CLIP_MIN_GEAR = 7
FULL_THROTTLE = 99.0
OFF_THROTTLE = 5.0
LOSING_KPH = 0.5  # speed falling by more than this from one sample to the next
DEPLOY_EXTRA = 4.0  # km/h a second above the car's median acceleration at that speed
SPEED_BAND_KPH = 20.0
SAMPLE_GAP_MS = (100, 400)
BIN_M = 50.0
LAP_COLUMNS = [f"{s}_m" for s in STATES] + [
    f"s{k}_{s}_m" for k in SECTORS for s in ("brake", "coast", "clip", "deploy")
]
KINDS = {"R": "race", "Q": "qualifying", "S": "sprint"}


def label_session(samples: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """Every sample of a session's timed laps with driver, lap_number, sector, dist_m,
    the metres it covers (step_m) and its state."""
    s = samples.sort_values(["driver_number", "session_time_ms"]).copy()
    by_car = s.groupby("driver_number")
    s["dt"] = by_car["session_time_ms"].diff()
    s["dv"] = by_car["speed_kph"].diff()
    timed = laps.dropna(subset=["lap_start_ms", "lap_end_ms"]).copy()
    timed["driver_number"] = timed["driver_number"].astype(s["driver_number"].dtype)
    keep = ["driver_number", "lap_start_ms", "lap_end_ms", "lap_number", "driver"]
    keep += ["sector1_ms", "sector2_ms"]
    s = pd.merge_asof(
        s.sort_values("session_time_ms"),
        timed[keep].sort_values("lap_start_ms"),
        left_on="session_time_ms",
        right_on="lap_start_ms",
        by="driver_number",
        direction="backward",
    )
    s = s[s["session_time_ms"] < s["lap_end_ms"]].copy()
    if s.empty:
        return s
    elapsed = (s["session_time_ms"] - s["lap_start_ms"]).astype(float)
    s1 = s["sector1_ms"].astype(float)
    s12 = s1 + s["sector2_ms"].astype(float)
    s["sector"] = np.where(elapsed < s1, 1, np.where(elapsed < s12, 2, 3))
    s.loc[s12.isna(), "sector"] = 0
    # Distance: speed over the time since the previous sample of the same lap.
    s = s.sort_values(["driver_number", "session_time_ms"])
    gap = s.groupby(["driver_number", "lap_number"])["session_time_ms"].diff()
    gap = gap.fillna(elapsed).clip(upper=SAMPLE_GAP_MS[1])
    s["step_m"] = s["speed_kph"] / 3.6 * gap / 1000.0
    lap_m = s.groupby(["driver_number", "lap_number"])["step_m"].transform("sum")
    typical = s.groupby(["driver_number", "lap_number"])["step_m"].sum().median()
    s["dist_m"] = s.groupby(["driver_number", "lap_number"])["step_m"].cumsum() / lap_m * typical
    s["step_m"] = s["step_m"] / lap_m * typical
    s["state"] = _states(s)
    return s.drop(columns=["lap_start_ms", "lap_end_ms", "sector1_ms", "sector2_ms"])


def _states(s: pd.DataFrame) -> pd.Series:
    good = s["dt"].between(*SAMPLE_GAP_MS)
    accel = (s["dv"] / s["dt"] * 1000.0).where(good)  # km/h a second
    accel = accel.groupby([s["driver_number"], s["lap_number"]]).transform(
        lambda a: a.rolling(3, center=True, min_periods=1).mean()
    )
    full = s["throttle_pct"] >= FULL_THROTTLE
    band = (s["speed_kph"] // SPEED_BAND_KPH).astype(int)
    usual = accel.where(full).groupby([s["driver_number"], band]).transform("median")
    brake = s["brake"].astype(bool)
    # Feed drop-outs: throttle missing, speed held, brake reading on. Not a state.
    frozen = s["throttle_pct"].isna()
    state = np.select(
        [
            frozen,
            brake,
            (s["throttle_pct"] < OFF_THROTTLE) & (s["speed_kph"] > COAST_MIN_KPH),
            ~full,
            full
            & good
            & (s["dv"] < -LOSING_KPH)
            & (s["speed_kph"] > CLIP_MIN_KPH)
            & (s["gear"] >= CLIP_MIN_GEAR),
            full & (accel > usual + DEPLOY_EXTRA),
        ],
        ["unknown", "brake", "coast", "part", "clip", "deploy"],
        default="full",
    )
    return pd.Series(state, index=s.index)


def lap_energy(labelled: pd.DataFrame) -> pd.DataFrame:
    """driver, lap_number and LAP_COLUMNS: metres in each state, whole lap and per sector."""
    keys = ["driver", "lap_number"]
    whole = labelled.pivot_table(index=keys, columns="state", values="step_m", aggfunc="sum")
    whole = whole.reindex(columns=STATES).fillna(0.0).add_suffix("_m")
    parts = labelled[labelled["sector"] > 0]
    parts = parts.pivot_table(
        index=keys, columns=["sector", "state"], values="step_m", aggfunc="sum"
    )
    for k in SECTORS:
        for state in ("brake", "coast", "clip", "deploy"):
            col = (k, state)
            whole[f"s{k}_{state}_m"] = parts[col] if col in parts else 0.0
    return whole[LAP_COLUMNS].fillna(0.0).reset_index()


def lap_map(labelled: pd.DataFrame, bin_m: float = BIN_M) -> pd.DataFrame:
    """driver, lap_number, bin_m (start of each stretch of track) and the time share of
    each state there."""
    d = labelled.assign(bin_m=(labelled["dist_m"] // bin_m) * bin_m)
    shares = d.pivot_table(
        index=["driver", "lap_number", "bin_m"], columns="state", values="dt", aggfunc="count"
    )
    shares = shares.reindex(columns=STATES).fillna(0.0)
    shares = shares.div(shares.sum(axis=1), axis=0)
    return shares.reset_index()


def _paths(curated: Path, season: int, kind: str, session_id: str) -> tuple[Path, Path]:
    folder = f"season={season}/session_type={kind}"
    return curated / "laps" / folder, curated / "car_samples" / folder / f"{session_id}.parquet"


def session_energy(curated: str | Path, season: int, kind: str, session_id: str):
    """lap_energy for one session, with session_id, or None without car data."""
    laps_dir, cars = _paths(Path(curated), season, kind, session_id)
    if not cars.exists():
        return None
    laps = pd.read_parquet(laps_dir, filters=[("session_id", "==", session_id)])
    columns = ["driver_number", "session_time_ms", "speed_kph", "throttle_pct", "brake", "gear"]
    labelled = label_session(pd.read_parquet(cars, columns=columns), laps)
    if labelled.empty:
        return None
    out = lap_energy(labelled)
    team = laps.drop_duplicates("driver").set_index("driver")["team"]
    return out.assign(session_id=session_id, team=out["driver"].map(team))


def _one(args):
    return session_energy(*args)


def build(curated: str | Path, seasons: list[int], kinds=("race", "qualifying", "sprint")):
    """lap_energy for every session of seasons and kinds, in parallel."""
    curated = Path(curated)
    jobs = []
    for season in seasons:
        for kind in kinds:
            folder = curated / "car_samples" / f"season={season}" / f"session_type={kind}"
            jobs += [(curated, season, kind, p.stem) for p in sorted(folder.glob("*.parquet"))]
    with ProcessPoolExecutor(max_workers=4) as pool:
        parts = [p for p in pool.map(_one, jobs) if p is not None]
    return pd.concat(parts, ignore_index=True)


def write(curated: str | Path, seasons: list[int]) -> Path:
    """Build lap_energy for seasons into curated/energy_laps/season=YYYY/part.parquet."""
    curated = Path(curated)
    for season in seasons:
        table = build(curated, [season])
        table["kind"] = table["session_id"].str.rsplit("-", n=1).str[1]
        out = curated / "energy_laps" / f"season={season}"
        out.mkdir(parents=True, exist_ok=True)
        table.to_parquet(out / "part.parquet", index=False)
        print(season, len(table), "laps", flush=True)
    return curated / "energy_laps"


# Features (pace.py's _ers layer), each known when it is used.
# In-race only: the driver's laps already finished in this race.
LIVE = [
    "driver_last_coast_m",  # lift and coast on the previous lap
    "driver_last_clip_m",  # clipping on the previous lap
    "driver_last_deploy_m",
    "driver_coast_trend",  # last three laps against the stint's first three: saving more
    "driver_clip_trend",
]
# Per sector, for the sector model: the driver's previous lap in that sector.
SECTOR_LIVE = ["sector_last_clip_m", "sector_last_coast_m", "sector_last_brake_m"]
TREND_LAPS = 3


def add_to_laps(
    laps: pd.DataFrame, curated: str | Path | None, energy: pd.DataFrame | None = None
) -> pd.DataFrame:
    """The lap table with LIVE and, per sector, last_s{k}_{clip,coast,brake}_m, from
    curated/energy_laps (or the energy table given)."""
    drop = [c for c in laps if c in LIVE or (c.startswith("last_s") and c.endswith("_m"))]
    laps = laps.drop(columns=drop)
    if energy is None:
        folder = Path(curated) / "energy_laps"
        if not folder.exists():
            return laps.assign(**{c: np.nan for c in LIVE})
        energy = pd.read_parquet(folder)
    e = energy
    e = e[e["kind"].isin(["R", "S"])].drop(columns=["team", "kind"])
    key = ["session_id", "driver", "lap_number"]
    cols = ["coast_m", "clip_m", "deploy_m"]
    cols += [f"s{k}_{s}_m" for k in SECTORS for s in ("clip", "coast", "brake")]
    df = laps[[*key, "stint"]].assign(_row=laps.index)
    df = df.merge(e[key + cols], on=key, how="left").sort_values(key)
    by = df.groupby(["session_id", "driver"])
    out = pd.DataFrame(index=df["_row"].values)
    for c in cols:
        name = f"last_{c}" if c.startswith("s") else f"driver_last_{c}"
        out[name] = by[c].shift(1).values
    stint = df.groupby(["session_id", "driver", "stint"])
    n = stint.cumcount()
    for c in ("coast", "clip"):
        done = stint[f"{c}_m"].shift(1)  # this stint's finished laps only
        groups = [df["session_id"], df["driver"], df["stint"]]
        recent = done.groupby(groups).transform(
            lambda v: v.rolling(TREND_LAPS, min_periods=TREND_LAPS).mean()
        )
        # The stint's first laps, once more laps than twice TREND_LAPS have finished,
        # so the start and the recent laps never overlap and nothing comes from later.
        start = done.groupby(groups).transform(lambda v: v.iloc[1 : 1 + TREND_LAPS].mean())
        out[f"driver_{c}_trend"] = (recent - start.where(n > 2 * TREND_LAPS)).values
    return laps.join(out.reindex(laps.index))
