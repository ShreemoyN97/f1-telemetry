"""The car layer: what each team's car is good at, weekend by weekend.

From every driver's fastest dry qualifying lap, it measures the minimum speed through the
track's slow, medium and fast corners and the speed-trap top speed, then compares each
team with the field that weekend. A team's profile uses only its own cars' laps.

    car_profiles: one row per (season, round, team)
      team_top_speed_delta    speed trap, km/h faster (+) or slower (-) than the field median
      team_slow_delta         minimum speed in slow corners, km/h against the field
      team_medium_delta       the same in medium corners
      team_fast_delta         the same in fast corners
      team_car_fit            corner deltas weighted by this track's mix of corners
      team_*_shape            the car's shape, not its speed: each delta in units of the
                              field's spread, less the team's average over all four. A
                              fast car and a slow car with the same strengths match.
      team_shape_fit          corner shapes weighted by this track's mix of corners
      *_season                each delta and shape averaged over the team's earlier
                              weekends of the season, a steadier view than one session
      track_slow_share, track_medium_share, track_fast_share, track_corners
                              the track's corners by type, from the fastest lap

Qualifying runs before the race, so every column is known at the start of the race.
Wet qualifying (more than WET_SHARE of laps on wet tyres) says little about a dry car,
and neither does too little telemetry: such a weekend gets no profile of its own, but
keeps its season averages. Dry practice standing in for wet qualifying was tried and
made the models worse (decision record 0005).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SLOW_KPH = 130.0  # corners taken below this are slow; from here to FAST_KPH, medium
FAST_KPH = 210.0
CORNER_WINDOW = 2  # samples each side (about 0.5 s at 4 Hz) a corner's minimum must hold
CORNER_DROP_KPH = 10.0  # a corner is at least this much slower than the straight before it
MATCH_FRACTION = 0.008  # of the lap: where to look for a corner on another driver's lap
KINDS = ("slow", "medium", "fast")
QUALIFYING = ("Q", "SQ")  # Q first; SQ only where a weekend has no usable Q
MEASURES = ["top_speed", *KINDS]
DELTAS = [f"team_{m}_delta" for m in MEASURES] + ["team_car_fit"]
SHAPES = [f"team_{m}_shape" for m in MEASURES] + ["team_shape_fit"]
TRACK = [f"track_{k}_share" for k in KINDS] + ["track_corners"]
FEATURES = DELTAS + [f"{c}_season" for c in DELTAS] + TRACK  # the car's speed
SHAPE = SHAPES + [f"{c}_season" for c in SHAPES] + TRACK  # the car's shape


def lap_distance(times_ms: np.ndarray, speeds_kph: np.ndarray) -> np.ndarray:
    """Distance in metres at each sample, from speed integrated over time."""
    t, v = times_ms / 1000, speeds_kph / 3.6
    steps = np.diff(t) * (v[1:] + v[:-1]) / 2
    return np.r_[0.0, np.cumsum(steps)]


def find_corners(speeds_kph: np.ndarray) -> np.ndarray:
    """Indices of corner apexes: the slowest point within CORNER_WINDOW samples either
    side, at least CORNER_DROP_KPH under the fastest point since the previous corner."""
    v = np.asarray(speeds_kph, dtype="float64")
    n, k = len(v), CORNER_WINDOW
    apexes, last = [], 0
    for i in range(n):
        lo, hi = max(0, i - k), min(n, i + k + 1)
        if v[i] > v[lo:hi].min() or (apexes and i - apexes[-1] <= k):
            continue
        if v[last : i + 1].max() - v[i] >= CORNER_DROP_KPH:
            apexes.append(i)
            last = i
    return np.array(apexes, dtype=int)


def corner_kind(speed_kph: float) -> str:
    return "slow" if speed_kph < SLOW_KPH else "medium" if speed_kph < FAST_KPH else "fast"


def _trace(car: pd.DataFrame, lap) -> tuple[np.ndarray, np.ndarray] | None:
    """A lap's position along the lap (0 to 1) and speed at each sample."""
    window = (car["driver_number"] == lap.driver_number) & car["session_time_ms"].between(
        lap.lap_start_ms, lap.lap_end_ms
    )
    c = car[window & car["speed_kph"].notna()].sort_values("session_time_ms")
    if len(c) < 50:
        return None
    v = c["speed_kph"].to_numpy("float64")
    d = lap_distance(c["session_time_ms"].to_numpy("float64"), v)
    if d[-1] < 1000:  # a lap of under 1 km is broken telemetry
        return None
    return d / d[-1], v


def session_profile(laps: pd.DataFrame, car: pd.DataFrame) -> pd.DataFrame | None:
    """Per team in one qualifying session: speed trap and corner minimum speeds, against
    the field. None when the session was wet or has too little telemetry."""
    from f1telemetry.models.pace import WET_COMPOUNDS, WET_SHARE  # pace imports this module

    laps = laps[laps["source"] == "f1"]
    timed = laps[laps["lap_time_ms"].notna()]
    if timed.empty or timed["compound"].isin(WET_COMPOUNDS).mean() > WET_SHARE:
        return None
    good = timed[
        timed["is_accurate"].fillna(False).astype(bool)
        & ~timed["deleted"].fillna(False).astype(bool)
        & timed["lap_start_ms"].notna()
        & ~timed["compound"].isin(WET_COMPOUNDS)
    ]
    best = good.sort_values("lap_time_ms").drop_duplicates("driver_number")
    if len(best) < 6:
        return None

    reference = None
    for lap in best.itertuples():  # the fastest lap with telemetry sets the corners
        if (reference := _trace(car, lap)) is not None:
            break
    if reference is None:
        return None
    ref_s, ref_v = reference
    apexes = find_corners(ref_v)
    if len(apexes) < 4:
        return None
    corners = pd.DataFrame({"at": ref_s[apexes], "kind": [corner_kind(v) for v in ref_v[apexes]]})

    rows = []
    for lap in best.itertuples():
        trace = _trace(car, lap)
        if trace is None:
            continue
        s, v = trace
        mins = []
        for at in corners["at"]:
            near = v[(s >= at - MATCH_FRACTION) & (s <= at + MATCH_FRACTION)]
            mins.append(near.min() if len(near) else np.nan)
        by_kind = pd.Series(mins).groupby(corners["kind"]).mean()
        rows.append({"team": lap.team, **{k: by_kind.get(k, np.nan) for k in KINDS}})
    if len(rows) < 6:
        return None
    drivers = pd.DataFrame(rows)
    teams = drivers.groupby("team")[list(KINDS)].mean()
    teams["top_speed"] = good.groupby("team")["speed_st_kph"].max()
    profile = (teams - teams.median()).rename(
        columns={"top_speed": "team_top_speed_delta", **{k: f"team_{k}_delta" for k in KINDS}}
    )
    share = corners["kind"].value_counts(normalize=True)
    for k in KINDS:
        profile[f"track_{k}_share"] = share.get(k, 0.0)
    profile["track_corners"] = len(corners)
    profile["team_car_fit"] = sum(
        profile[f"team_{k}_delta"].fillna(0) * profile[f"track_{k}_share"] for k in KINDS
    )
    return add_shape(profile).reset_index()


def add_shape(profile: pd.DataFrame) -> pd.DataFrame:
    """The car's shape: each team's deltas in units of the field's spread, less the
    team's own average of them, so a car quicker everywhere by the same margin has a
    shape of zero. Needs the team_*_delta and track_*_share columns."""
    deltas = profile[[f"team_{m}_delta" for m in MEASURES]]
    z = deltas / deltas.std().replace(0, np.nan)
    shape = z.sub(z.mean(axis=1), axis=0)
    for m in MEASURES:
        profile[f"team_{m}_shape"] = shape[f"team_{m}_delta"]
    profile["team_shape_fit"] = sum(
        profile[f"team_{k}_shape"].fillna(0) * profile[f"track_{k}_share"] for k in KINDS
    )
    return profile


def _sessions(curated: Path, code: str) -> dict[tuple[int, int], Path]:
    kind = {"Q": "qualifying", "SQ": "sprint_qualifying"}[code]
    found = {}
    for path in (curated / "laps").glob(f"season=*/session_type={kind}/*-{code}.parquet"):
        season, rnd, _ = path.stem.split("-")
        found[(int(season), int(rnd))] = path
    return found


def build_car_profiles(curated: str | Path, seasons: list[int] | None = None) -> pd.DataFrame:
    """Car profiles for every weekend, from dry qualifying (Q, else sprint qualifying). A
    weekend with neither has a row per team with only its season averages."""
    curated = Path(curated)
    by_code = {code: _sessions(curated, code) for code in QUALIFYING}
    weekends = sorted(set().union(*(by_code[c] for c in QUALIFYING)))
    if seasons:
        weekends = [w for w in weekends if w[0] in seasons]
    parts = []
    for season, rnd in weekends:
        for code in QUALIFYING:
            laps_path = by_code[code].get((season, rnd))
            if laps_path is None:
                continue
            car_path = Path(str(laps_path).replace("/laps/", "/car_samples/"))
            if not car_path.exists():
                continue
            profile = session_profile(pd.read_parquet(laps_path), pd.read_parquet(car_path))
            if profile is not None:
                parts.append(profile.assign(season=season, round=rnd, session=code))
                break
        else:  # no dry qualifying: the teams, so the season averages still reach the race
            teams = pd.read_parquet(by_code["Q"].get((season, rnd)) or by_code["SQ"][(season, rnd)])
            parts.append(
                pd.DataFrame({"team": teams["team"].dropna().unique()}).assign(
                    season=season, round=rnd, session=None
                )
            )
    columns = ["season", "round", "team", "session", *dict.fromkeys(FEATURES + SHAPE)]
    if not parts:
        return pd.DataFrame(columns=columns)
    cars = pd.concat(parts, ignore_index=True).sort_values(["season", "round", "team"])
    for col in DELTAS + SHAPES + TRACK:
        if col not in cars:
            cars[col] = np.nan
    # Season to date: the team's average over its earlier weekends this season.
    by_team = cars.groupby(["season", "team"])
    for col in DELTAS + SHAPES:
        cars[f"{col}_season"] = by_team[col].transform(lambda s: s.shift().expanding().mean())
    return cars[columns].reset_index(drop=True)
