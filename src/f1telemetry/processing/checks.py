"""F1 data checks a generic profiler can't make: each knows what a real lap looks like.

Each check takes the pace training table (pace.build_laps) and returns the rows that break
it, so a report can count them and show examples. None of them change the data.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

SECTOR_TOLERANCE_MS = 50  # F1 rounds each sector to the millisecond; allow for that
SLOW_CLEAN_RATIO = 1.20  # a clean lap more than 20% slower than pole is suspect
MIN_DRIVER_LAPS = 100  # clean laps a driver needs in a season for a style of their own
KEY = ["session_id", "driver_number", "lap_number"]


def duplicate_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """The same driver's lap of a session appears more than once."""
    return laps[laps.duplicated(KEY, keep=False)]


def sectors_dont_add_up(laps: pd.DataFrame) -> pd.DataFrame:
    """The three sector times differ from the lap time by more than rounding."""
    sectors = laps[["sector1_ms", "sector2_ms", "sector3_ms"]]
    timed = laps[sectors.notna().all(axis=1) & laps["lap_time_ms"].notna()]
    total = timed[["sector1_ms", "sector2_ms", "sector3_ms"]].sum(axis=1)
    return timed[(total - timed["lap_time_ms"]).abs() > SECTOR_TOLERANCE_MS]


def laps_out_of_order(laps: pd.DataFrame) -> pd.DataFrame:
    """A lap starts before the driver's previous lap of the session started."""
    ordered = laps.dropna(subset=["lap_start_ms"]).sort_values(KEY)
    previous = ordered.groupby(["session_id", "driver_number"])["lap_start_ms"].shift()
    return ordered[ordered["lap_start_ms"] < previous]


def clean_start_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Lap 1 counted as a clean lap, though it starts from the grid, not at speed."""
    return laps[laps["clean"].astype(bool) & (laps["lap_number"] == 1)]


def clean_restart_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """A clean lap straight after a lap under the safety car, VSC or red flag, when the
    field is still bunched up and the tyres are cold."""
    ordered = laps.sort_values(KEY)
    before = ordered.groupby(["session_id", "driver_number"])["track_status"].shift()
    neutralised = before.fillna("").str.contains("[4567]", regex=True)
    return ordered[ordered["clean"].astype(bool) & neutralised]


def slow_clean_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Clean laps far slower than pole: a damaged car, a spin or a missed flag."""
    return laps[laps["clean"].astype(bool) & (laps["ratio"] > SLOW_CLEAN_RATIO)]


def teams_with_extra_drivers(laps: pd.DataFrame) -> pd.DataFrame:
    """Teams that raced more than two drivers in a season: swaps and stand-ins."""
    drivers = laps.groupby(["season", "team"], observed=True)["driver"].nunique()
    extra = drivers[drivers > 2].index
    return laps.set_index(["season", "team"]).loc[extra].reset_index()


def drivers_with_few_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """Drivers with too few clean laps in a season to learn a driving style from."""
    clean = laps[laps["clean"].astype(bool)]
    counts = clean.groupby(["season", "driver"], observed=True).size()
    few = counts[counts < MIN_DRIVER_LAPS].index
    return clean.set_index(["season", "driver"]).loc[few].reset_index()


def seasons_without_ten_teams(laps: pd.DataFrame) -> pd.DataFrame:
    """A season with more or fewer than ten team names: a rename mid-season, or a gap."""
    teams = laps.groupby("season", observed=True)["team"].nunique()
    odd = teams[teams != 10].index
    return laps[laps["season"].isin(odd)]


CHECKS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "duplicate laps": duplicate_laps,
    "sectors don't add up to the lap": sectors_dont_add_up,
    "laps out of order": laps_out_of_order,
    "lap 1 counted as clean": clean_start_laps,
    "first lap after a neutralisation counted as clean": clean_restart_laps,
    "clean laps over 20% off pole": slow_clean_laps,
    "teams with more than two drivers in a season": teams_with_extra_drivers,
    "drivers with under 100 clean laps in a season": drivers_with_few_laps,
    "seasons without exactly ten teams": seasons_without_ten_teams,
}


def run_checks(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per check: how many laps break it, and in how many races."""
    rows = []
    for name, check in CHECKS.items():
        found = check(laps)
        rows.append(
            {
                "check": name,
                "laps": len(found),
                "share": len(found) / len(laps) if len(laps) else 0.0,
                "races": found["session_id"].nunique() if len(found) else 0,
            }
        )
    return pd.DataFrame(rows)
