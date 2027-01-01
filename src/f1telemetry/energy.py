"""Battery use, as far as public car data shows it.

F1's feed has no battery or energy channel. What it shows is the effect: when a car's
battery runs dry on a straight, or the driver harvests, it slows at full throttle in top
gear ("clipping"). In 2026, with half the power from the battery, that happens on about
17% of such samples, against 4 to 8% in 2024-25.

    clip share     the share of a lap's full-throttle, top-gear samples above 200 km/h
                   whose speed is falling

Features (pace.py's _energy layer), each from what is known when it is used:
    team_quali_clip_delta   the team's clip share in this weekend's qualifying (Q, else
                            sprint qualifying) against the field's median team
    field_quali_clip        the field's median clip share there: how hungry the track is
In-race models also get the race so far:
    driver_last_clip        the driver's clip share on the previous lap
    driver_race_clip        the driver's mean clip share over the race's earlier laps
"""

from pathlib import Path

import numpy as np
import pandas as pd

MIN_SPEED_KPH = 200.0
MIN_GEAR = 7
FULL_THROTTLE = 99.0
LOSING_KPH = 0.5  # a fall in speed from one sample to the next that counts as clipping
SAMPLE_GAP_MS = (100, 400)  # ignore pairs of samples further apart (gaps in the feed)
MIN_SAMPLES = 5  # fewer full-throttle samples on a lap than this: no clip share

QUALI_FEATURES = ["team_quali_clip_delta", "field_quali_clip"]
RACE_FEATURES = ["driver_last_clip", "driver_race_clip"]
QUALIFYING = {"Q": "qualifying", "SQ": "sprint_qualifying"}


def lap_clipping(laps: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    """session_id, driver, lap_number and clip_share for each lap of one session."""
    s = samples.sort_values(["driver_number", "session_time_ms"])
    by_car = s.groupby("driver_number")
    s = s.assign(dv=by_car["speed_kph"].diff(), dt=by_car["session_time_ms"].diff())
    s = s[
        (s["throttle_pct"] >= FULL_THROTTLE)
        & (s["speed_kph"] > MIN_SPEED_KPH)
        & (s["gear"] >= MIN_GEAR)
        & s["dt"].between(*SAMPLE_GAP_MS)
    ]
    s = s.assign(losing=s["dv"] < -LOSING_KPH).sort_values("session_time_ms")
    timed = laps.dropna(subset=["lap_start_ms"]).copy()
    timed["driver_number"] = timed["driver_number"].astype(s["driver_number"].dtype)
    timed = timed.sort_values("lap_start_ms")
    found = pd.merge_asof(
        s,
        timed[["driver_number", "lap_start_ms", "lap_end_ms", "lap_number", "driver"]],
        left_on="session_time_ms",
        right_on="lap_start_ms",
        by="driver_number",
        direction="backward",
    )
    found = found[found["session_time_ms"] < found["lap_end_ms"]]
    per_lap = found.groupby(["driver", "lap_number"])["losing"].agg(["mean", "size"])
    per_lap = per_lap[per_lap["size"] >= MIN_SAMPLES]
    out = per_lap["mean"].rename("clip_share").reset_index()
    return out.assign(session_id=laps["session_id"].iloc[0])


def _session(curated: Path, season: int, session_type: str, session_id: str):
    laps = curated / "laps" / f"season={season}" / f"session_type={session_type}"
    cars = curated / "car_samples" / f"season={season}" / f"session_type={session_type}"
    car_file = cars / f"{session_id}.parquet"
    if not car_file.exists():
        return None
    lap_rows = pd.read_parquet(laps, filters=[("session_id", "==", session_id)])
    if lap_rows.empty:
        return None
    columns = ["driver_number", "session_time_ms", "speed_kph", "throttle_pct", "gear"]
    clip = lap_clipping(lap_rows, pd.read_parquet(car_file, columns=columns))
    return clip.merge(lap_rows[["driver", "lap_number", "team"]], on=["driver", "lap_number"])


def quali_clipping(curated: str | Path, events: pd.DataFrame) -> pd.DataFrame:
    """QUALI_FEATURES for each team at each (season, round) in events."""
    curated = Path(curated)
    rows = []
    for season, rnd in events[["season", "round"]].drop_duplicates().itertuples(index=False):
        for code, session_type in QUALIFYING.items():
            clip = _session(curated, season, session_type, f"{season}-{rnd:02d}-{code}")
            if clip is not None and len(clip):
                break
        else:
            continue
        team = clip.groupby("team")["clip_share"].median()
        field = float(team.median())
        rows += [
            {
                "season": season,
                "round": rnd,
                "team": t,
                "team_quali_clip_delta": v - field,
                "field_quali_clip": field,
            }
            for t, v in team.items()
        ]
    return pd.DataFrame(rows, columns=["season", "round", "team", *QUALI_FEATURES])


def race_clipping(curated: str | Path, sessions: pd.DataFrame) -> pd.DataFrame:
    """RACE_FEATURES for each race lap, from the driver's earlier laps of that race."""
    curated = Path(curated)
    parts = []
    for season, session_id in (
        sessions[["season", "session_id"]].drop_duplicates().itertuples(index=False)
    ):
        clip = _session(curated, int(season), "race", session_id)
        if clip is not None and len(clip):
            parts.append(clip)
    if not parts:
        return pd.DataFrame(columns=["session_id", "driver", "lap_number", *RACE_FEATURES])
    clip = pd.concat(parts).sort_values(["session_id", "driver", "lap_number"])
    # The figures as they stand after each lap; add_energy gives each lap those of the
    # latest earlier lap, so a lap with too few samples of its own is skipped over.
    by = clip.groupby(["session_id", "driver"])["clip_share"]
    clip["driver_race_clip"] = by.transform(lambda s: s.expanding().mean())
    clip["driver_last_clip"] = clip["clip_share"]
    return clip[["session_id", "driver", "lap_number", *RACE_FEATURES]]


def add_energy(laps: pd.DataFrame, curated: str | Path) -> pd.DataFrame:
    """The lap table with QUALI_FEATURES and RACE_FEATURES."""
    laps = laps.drop(columns=[c for c in QUALI_FEATURES + RACE_FEATURES if c in laps])
    quali = quali_clipping(curated, laps)
    laps = laps.merge(quali, on=["season", "round", "team"], how="left")
    race = race_clipping(curated, laps).rename(columns={"lap_number": "after_lap"})
    order = laps.index
    laps = laps.sort_values("lap_number")
    out = pd.merge_asof(
        laps,
        race.sort_values("after_lap"),
        left_on="lap_number",
        right_on="after_lap",
        by=["session_id", "driver"],
        direction="backward",
        allow_exact_matches=False,
    )
    out.index = laps.index
    out = out.loc[order].drop(columns="after_lap")
    for col in QUALI_FEATURES + RACE_FEATURES:
        out[col] = out[col].astype(float) if col in out else np.nan
    return out
