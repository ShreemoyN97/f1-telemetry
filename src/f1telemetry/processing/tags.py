"""The context layer: what happened on each lap, so a lap time comes with its reason.

lap_tags has one row per lap of every session, keyed like laps, with a column per tag.
Some tags are F1's own records; the rest are worked out from timing and are guesses,
listed in INFERRED. A lap can carry several tags at once (a VSC lap that is also an in-lap).

  From F1's timing and race control:
    green, yellow, safety_car, vsc, red_flag   track status during the lap
    start_lap                                  lap 1 of a race or sprint, from the grid
    in_lap, out_lap                            the lap into or out of the pits
    blue_flag                                  shown blue flags (being lapped) during the lap
    wet                                        on intermediate or wet tyres
    deleted                                    lap time deleted by the stewards

  Worked out (INFERRED):
    restart_lap      the first lap after a lap under a safety car, VSC or red flag
    gap_ahead_s      time since the car in front, on any lap, crossed the line
    gap_behind_s     time until the car behind crossed the line
    traffic          under TRAFFIC_S behind a car: in its wake, within attack range (DRS
                     to 2025, the overtake mode's extra power from 2026)
    dirty_air        TRAFFIC_S to CLEAR_AIR_S behind: losing downforce, not yet in attack range
    clear_air        nothing within CLEAR_AIR_S ahead
    lapping          catching a car at least a lap down
    fighting         within TRAFFIC_S of a car on the same lap, ahead or behind
    positions_gained places gained during the lap (negative when lost)
    pace_vs_stint    lap time against the driver's median green lap of the stint, as a fraction
    push, managing   in a race: clear-air green laps well under or over the stint's pace
    lap_kind         in practice and qualifying: out, hot, cool_down, in, long_run or other;
                     in races: race
    lap_condition    one label per lap, the most disruptive of: red_flag, wet, safety_car,
                     vsc, in_lap, out_lap, start, restart, yellow, blue_flag, lapping,
                     traffic, dirty_air, else clear_air (in practice and qualifying: lap_kind)

  clear_racing marks the laps that show a car's own race pace: green, no stop, not the
  start or a restart, not wet, in clear air or dirty air but not traffic, not lapping or
  being lapped. These are the laps the pace model should learn from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Attack range (DRS, then from 2026 the overtake mode), and where a following car loses
# most downforce.
TRAFFIC_S = 1.0
CLEAR_AIR_S = 2.0
PUSH_FRACTION = -0.004  # 0.4% under the stint's median pace
MANAGING_FRACTION = 0.008  # 0.8% over it
HOT_FRACTION = 0.03  # a qualifying or practice lap within 3% of the driver's best
COOL_DOWN_FRACTION = 0.15  # a lap 15% or more off the driver's best, between pushes
WET_COMPOUNDS = ("INTERMEDIATE", "WET")
RACES = ("race", "sprint")
NEUTRALISED = "[4567]"  # track status: 4 safety car, 5 red flag, 6 VSC, 7 VSC ending
KEY = ["session_id", "driver_number", "lap_number"]
INFERRED = [
    "restart_lap",
    "gap_ahead_s",
    "gap_behind_s",
    "traffic",
    "dirty_air",
    "clear_air",
    "lapping",
    "fighting",
    "positions_gained",
    "pace_vs_stint",
    "push",
    "managing",
    "lap_kind",
    "lap_condition",
    "clear_racing",
]
CONDITIONS = [
    "red_flag",
    "wet",
    "safety_car",
    "vsc",
    "in_lap",
    "out_lap",
    "start",
    "restart",
    "yellow",
    "blue_flag",
    "lapping",
    "traffic",
    "dirty_air",
    "clear_air",
]


def _status(laps: pd.DataFrame, codes: str) -> pd.Series:
    return laps["track_status"].fillna("").str.contains(f"[{codes}]", regex=True)


def _gaps(laps: pd.DataFrame) -> pd.DataFrame:
    """Gaps on track at the start line, to whichever cars crossed just before and after,
    whatever lap they were on, and the lap the car ahead was on."""
    crossings = laps.dropna(subset=["lap_start_ms"]).sort_values("lap_start_ms")
    t = crossings["lap_start_ms"].to_numpy("float64")
    drivers = crossings["driver_number"].to_numpy()
    lap = crossings["lap_number"].to_numpy("float64")
    ahead = np.full(len(t), np.nan)
    behind = np.full(len(t), np.nan)
    ahead_lap = np.full(len(t), np.nan)
    for i in range(len(t)):
        j = i - 1  # the nearest earlier crossing by another car
        while j >= 0 and drivers[j] == drivers[i]:
            j -= 1
        if j >= 0:
            ahead[i], ahead_lap[i] = (t[i] - t[j]) / 1000, lap[j]
        k = i + 1
        while k < len(t) and drivers[k] == drivers[i]:
            k += 1
        if k < len(t):
            behind[i] = (t[k] - t[i]) / 1000
    out = crossings[KEY].copy()
    out["gap_ahead_s"], out["gap_behind_s"] = ahead, behind
    out["ahead_lap_offset"] = ahead_lap - lap  # negative: the car ahead is laps down
    return out


def _blue_flags(laps: pd.DataFrame, race_control: pd.DataFrame | None) -> pd.Series:
    """True where race control showed the driver a blue flag during the lap."""
    blue = pd.Series(False, index=laps.index)
    if race_control is None or race_control.empty or "flag" not in race_control:
        return blue
    flags = race_control[(race_control["flag"] == "BLUE") & race_control["driver_number"].notna()]
    if flags.empty or "lap_start_utc" not in laps:
        return blue
    start = pd.to_datetime(laps["lap_start_utc"], utc=True)
    end = start + pd.to_timedelta(laps["lap_time_ms"].fillna(0), unit="ms")
    times = pd.to_datetime(flags["utc"], utc=True)
    numbers = laps["driver_number"].astype(str)
    for number, at in zip(flags["driver_number"].astype(str), times, strict=True):
        hit = (numbers == number) & (start <= at) & (at <= end)
        blue |= hit
    return blue


def tag_session(
    laps: pd.DataFrame, race_control: pd.DataFrame | None, session_type: str
) -> pd.DataFrame:
    """One row of tags per lap of one session."""
    laps = laps.sort_values(KEY).reset_index(drop=True)
    tags = laps[KEY].copy()
    tags["green"] = laps["track_status"].fillna("") == "1"
    tags["yellow"] = _status(laps, "2")
    tags["safety_car"] = _status(laps, "4")
    tags["red_flag"] = _status(laps, "5")
    tags["vsc"] = _status(laps, "67")
    tags["in_lap"] = laps["pit_in_ms"].notna()
    tags["out_lap"] = laps["pit_out_ms"].notna()
    tags["wet"] = laps["compound"].isin(WET_COMPOUNDS)
    tags["deleted"] = laps["deleted"].fillna(False).astype(bool)
    tags["blue_flag"] = _blue_flags(laps, race_control)
    race = session_type in RACES
    tags["start_lap"] = race & (laps["lap_number"] == 1)

    by_driver = laps.groupby(["session_id", "driver_number"])
    previous = by_driver["track_status"].shift().fillna("")
    tags["restart_lap"] = (
        race & previous.str.contains(NEUTRALISED, regex=True) & ~_status(laps, NEUTRALISED[1:-1])
    )

    tags = tags.merge(_gaps(laps), on=KEY, how="left")
    ahead, behind = tags["gap_ahead_s"], tags["gap_behind_s"]
    tags["traffic"] = ahead < TRAFFIC_S
    tags["dirty_air"] = (ahead >= TRAFFIC_S) & (ahead < CLEAR_AIR_S)
    tags["clear_air"] = ~(ahead < CLEAR_AIR_S)  # no car ahead counts as clear
    tags["lapping"] = tags["traffic"] & (tags["ahead_lap_offset"] <= -1)
    same_lap_ahead = tags["traffic"] & (tags["ahead_lap_offset"] == 0)
    tags["fighting"] = race & (same_lap_ahead | (behind < TRAFFIC_S))
    position = laps["position"].astype("float64")
    gained = by_driver["position"].shift().astype("float64") - position
    tags["positions_gained"] = gained if race else np.nan

    green = tags["green"] & ~tags["in_lap"] & ~tags["out_lap"] & ~tags["start_lap"]
    tags["pace_vs_stint"] = _pace_vs_stint(laps, green)
    racing = (
        race
        & tags["green"]
        & tags["clear_air"]
        & ~tags["in_lap"]
        & ~tags["out_lap"]
        & ~tags["start_lap"]
        & ~tags["restart_lap"]
    )
    tags["push"] = racing & (tags["pace_vs_stint"] < PUSH_FRACTION)
    tags["managing"] = racing & (tags["pace_vs_stint"] > MANAGING_FRACTION)

    tags["lap_kind"] = "race" if race else _lap_kinds(laps, tags)
    tags["clear_racing"] = (
        race
        & tags["green"]
        & ~tags["in_lap"]
        & ~tags["out_lap"]
        & ~tags["start_lap"]
        & ~tags["restart_lap"]
        & ~tags["wet"]
        & ~tags["traffic"]
        & ~tags["blue_flag"]
        & laps["lap_time_ms"].notna()
    )
    tags["lap_condition"] = lap_condition(tags) if race else tags["lap_kind"]
    return tags.drop(columns="ahead_lap_offset")


def lap_condition(tags: pd.DataFrame) -> pd.Series:
    """One label per race lap: the most disruptive thing that happened on it, so that
    every lap, clean or not, falls in exactly one group (CONDITIONS, most disruptive
    first). The separate tags stay, since a lap can carry several."""
    condition = pd.Series("clear_air", index=tags.index)
    for name, mask in reversed(_condition_masks(tags)):
        condition[mask.fillna(False).astype(bool)] = name
    return condition


def _condition_masks(tags: pd.DataFrame) -> list[tuple[str, pd.Series]]:
    return [
        ("red_flag", tags["red_flag"]),
        ("wet", tags["wet"]),
        ("safety_car", tags["safety_car"]),
        ("vsc", tags["vsc"]),
        ("in_lap", tags["in_lap"]),
        ("out_lap", tags["out_lap"]),
        ("start", tags["start_lap"]),
        ("restart", tags["restart_lap"]),
        ("yellow", tags["yellow"]),
        ("blue_flag", tags["blue_flag"]),
        ("lapping", tags["lapping"]),
        ("traffic", tags["traffic"]),
        ("dirty_air", tags["dirty_air"]),
    ]


def _pace_vs_stint(laps: pd.DataFrame, green: pd.Series) -> pd.Series:
    """Each lap against the stint's trend: a straight line through its green laps, fitted
    on lap number, which takes out the steady gain from burning fuel and the steady loss
    from tyre wear. Stints with too few green laps for a line use their median."""
    expected = pd.Series(np.nan, index=laps.index)
    for _, stint in laps[green].groupby(["session_id", "driver_number", "stint"]):
        x = stint["lap_number"].to_numpy("float64")
        y = stint["lap_time_ms"].to_numpy("float64")
        ok = ~np.isnan(y)
        if ok.sum() >= 5:
            fit = np.polyfit(x[ok], y[ok], 1)
            middle = np.median(y[ok] - np.polyval(fit, x[ok]))  # robust to a slow lap
            line = np.polyval(fit, x) + middle
        else:
            line = np.full(len(x), np.nanmedian(y) if ok.any() else np.nan)
        expected[stint.index] = line
    # Laps outside the green ones (pit laps, SC laps) are compared with the stint's median.
    fallback = expected.groupby([laps["session_id"], laps["driver_number"], laps["stint"]])
    expected = expected.fillna(fallback.transform("median"))
    return laps["lap_time_ms"] / expected - 1


def _lap_kinds(laps: pd.DataFrame, tags: pd.DataFrame) -> pd.Series:
    """Practice and qualifying: out-laps, hot laps, cool-down laps, in-laps, long runs."""
    from f1telemetry.models.pace import long_runs

    best = laps.groupby("driver_number")["lap_time_ms"].transform("min")
    off_best = laps["lap_time_ms"] / best - 1
    kind = pd.Series("other", index=laps.index)
    kind[off_best <= HOT_FRACTION] = "hot"
    kind[(off_best >= COOL_DOWN_FRACTION) | laps["lap_time_ms"].isna()] = "cool_down"
    if laps["session_id"].iloc[0].split("-")[-1].startswith("FP"):
        on_run = laps.index.isin(long_runs(laps).index)  # long_runs keeps the laps' index
        kind[on_run & (kind != "hot")] = "long_run"
    kind[tags["out_lap"].to_numpy()] = "out"
    kind[tags["in_lap"].to_numpy()] = "in"
    return kind


def build_lap_tags(curated: str | Path, out: str | Path | None = None) -> dict[str, int]:
    """Tag every session in the curated zone; write lap_tags beside laps.

    Returns laps tagged per session type."""
    curated = Path(curated)
    out = Path(out) if out else curated / "lap_tags"
    counts: dict[str, int] = {}
    for path in sorted((curated / "laps").glob("season=*/session_type=*/*.parquet")):
        laps = pd.read_parquet(path)
        laps = laps[laps["source"] == "f1"] if "source" in laps else laps
        if laps.empty:
            continue
        kind = path.parent.name.split("=", 1)[1]
        rc_path = Path(str(path).replace("/laps/", "/race_control/"))
        rc = pd.read_parquet(rc_path) if rc_path.exists() else None
        tags = tag_session(laps, rc, kind)
        target = out / path.parent.parent.name / path.parent.name / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        tags.to_parquet(target, index=False)
        counts[kind] = counts.get(kind, 0) + len(tags)
    return counts
