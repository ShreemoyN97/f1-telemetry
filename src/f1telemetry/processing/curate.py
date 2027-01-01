"""Build the curated zone of the data lake from the raw zone.

Each raw session (written by f1t-backfill) becomes one Parquet file per table:
    <out>/laps/season=2018/session_type=race/2018-10-R.parquet

Every table has one fixed schema, so all files of a table can be queried together (by
Athena, DuckDB or pyarrow) with season and session_type as partitions. Durations are
whole milliseconds, clock times are UTC, and every row carries session_id
("<season>-<round>-<code>", e.g. "2018-10-R"). Rows are de-duplicated on each table's key.
Laps and pit stops record their source: "f1" (F1's timing service) or "ergast".
Readings that are not real become nulls: gear 128 and speeds over 400 km/h (sensor
glitches) and throttle 104 (F1's "no reading", sent while the car sits stopped in the
garage). The raw zone keeps the original values.

Needs pandas and pyarrow (the "source" extra).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from f1telemetry.ingestion.backfill import MARKER

log = logging.getLogger("f1t.curate")

SESSION_TYPES = {
    "FP1": "practice",
    "FP2": "practice",
    "FP3": "practice",
    "Q": "qualifying",
    "SQ": "sprint_qualifying",
    "S": "sprint",
    "R": "race",
}

# Rules eras: the 2022 ground-effect cars and the 2026 engine and chassis rules.
ERAS = [(2018, 2021, "2018-2021"), (2022, 2025, "2022-2025"), (2026, 9999, "2026-")]

BUILD_DIR = "_build"
# Raise when the curated output changes, so every session is rebuilt on the next run.
CURATE_VERSION = 2

# Codes F1 sends when the DRS flap is open; 8 means eligible, 0 to 3 closed.
DRS_OPEN = (10, 12, 14)
MAX_SPEED_KPH = 400  # faster readings are sensor glitches

S, I8, I16, I32, I64, F, B = (
    pa.string(),
    pa.int8(),
    pa.int16(),
    pa.int32(),
    pa.int64(),
    pa.float32(),
    pa.bool_(),
)
UTC = pa.timestamp("ms", tz="UTC")

SCHEMAS: dict[str, pa.Schema] = {
    "sessions": pa.schema(
        [
            ("session_id", S),
            ("round", I16),
            ("event", S),
            ("event_slug", S),
            ("location", S),
            ("country", S),
            ("session_name", S),
            ("session_code", S),
            ("start_utc", UTC),
            ("era", S),
            ("missing_feeds", S),
            ("laps_source", S),
        ]
    ),
    "drivers": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("driver", S),
            ("driver_id", S),
            ("full_name", S),
            ("team", S),
            ("team_id", S),
            ("team_colour", S),
            ("grid_position", I16),
            ("position", I16),
            ("classified_position", S),
            ("status", S),
            ("points", F),
            ("laps", I16),
            ("q1_ms", I64),
            ("q2_ms", I64),
            ("q3_ms", I64),
        ]
    ),
    "laps": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("driver", S),
            ("team", S),
            ("lap_number", I16),
            ("lap_time_ms", I64),
            ("sector1_ms", I64),
            ("sector2_ms", I64),
            ("sector3_ms", I64),
            ("speed_i1_kph", F),
            ("speed_i2_kph", F),
            ("speed_fl_kph", F),
            ("speed_st_kph", F),
            ("compound", S),
            ("tyre_life_laps", I16),
            ("fresh_tyre", B),
            ("stint", I16),
            ("lap_start_ms", I64),
            ("lap_end_ms", I64),
            ("lap_start_utc", UTC),
            ("pit_in_ms", I64),
            ("pit_out_ms", I64),
            ("track_status", S),
            ("position", I16),
            ("is_personal_best", B),
            ("deleted", B),
            ("deleted_reason", S),
            ("is_accurate", B),
            ("source", S),
        ]
    ),
    "stints": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("driver", S),
            ("stint", I16),
            ("compound", S),
            ("fresh_tyre", B),
            ("tyre_life_start", I16),
            ("first_lap", I16),
            ("last_lap", I16),
            ("laps", I16),
            ("source", S),
        ]
    ),
    "pit_stops": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("driver", S),
            ("stop", I16),
            ("lap", I16),
            ("pit_in_ms", I64),
            ("pit_out_ms", I64),
            ("pit_lane_ms", I64),
            ("source", S),
        ]
    ),
    "car_samples": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("session_time_ms", I64),
            ("utc", UTC),
            ("speed_kph", F),
            ("rpm", I32),
            ("gear", I8),
            ("throttle_pct", F),
            ("brake", B),
            ("drs", I16),
            ("drs_open", B),
        ]
    ),
    "track_positions": pa.schema(
        [
            ("session_id", S),
            ("driver_number", S),
            ("session_time_ms", I64),
            ("utc", UTC),
            ("status", S),
            ("x", F),
            ("y", F),
            ("z", F),
        ]
    ),
    "weather": pa.schema(
        [
            ("session_id", S),
            ("session_time_ms", I64),
            ("air_temp_c", F),
            ("track_temp_c", F),
            ("humidity_pct", F),
            ("pressure_mbar", F),
            ("rainfall", B),
            ("wind_direction_deg", I16),
            ("wind_speed_ms", F),
        ]
    ),
    "race_control": pa.schema(
        [
            ("session_id", S),
            ("utc", UTC),
            ("lap", I16),
            ("category", S),
            ("message", S),
            ("status", S),
            ("flag", S),
            ("scope", S),
            ("sector", I16),
            ("driver_number", S),
        ]
    ),
}

KEYS = {
    "sessions": ["session_id"],
    "drivers": ["session_id", "driver_number"],
    "laps": ["session_id", "driver_number", "lap_number"],
    "stints": ["session_id", "driver_number", "stint"],
    "pit_stops": ["session_id", "driver_number", "stop"],
    "car_samples": ["session_id", "driver_number", "session_time_ms"],
    "track_positions": ["session_id", "driver_number", "session_time_ms"],
    "weather": ["session_id", "session_time_ms"],
    "race_control": ["session_id", "utc", "message"],
}


def era(season: int) -> str:
    return next(name for start, end, name in ERAS if start <= season <= end)


def session_id(record: dict) -> str:
    return f"{record['season']}-{int(record['round']):02d}-{record['code']}"


def _ms(col: pd.Series) -> pd.Series:
    """Durations to whole milliseconds; missing stays missing."""
    if not pd.api.types.is_timedelta64_dtype(col):
        if col.isna().all():  # an all-empty column can arrive typed as dates
            return pd.Series(pd.NA, index=col.index, dtype="Int64")
        col = pd.to_timedelta(col)
    return col.dt.total_seconds().mul(1000).round().astype("Int64")


def _utc(col: pd.Series) -> pd.Series:
    col = pd.to_datetime(col)
    return col.dt.tz_localize("UTC") if col.dt.tz is None else col.dt.tz_convert("UTC")


def _int(col: pd.Series) -> pd.Series:
    return pd.to_numeric(col, errors="coerce").round().astype("Int64")


def _read(directory: Path, feed: str) -> pd.DataFrame | None:
    path = directory / f"{feed}.parquet"
    return pd.read_parquet(path) if path.exists() else None


# --- one builder per table: raw frames in, curated frame out -----------------------------


def build_sessions(record: dict, laps_source: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "round": record["round"],
                "event": record["event"],
                "event_slug": Path(record["path"]).parent.name.removeprefix("event="),
                "location": record["location"],
                "country": record["country"],
                "session_name": record["session"],
                "session_code": record["code"],
                "start_utc": pd.Timestamp(record["start_utc"], tz="UTC")
                if record.get("start_utc")
                else pd.NaT,
                "era": era(record["season"]),
                "missing_feeds": ",".join(record.get("missing", [])),
                "laps_source": laps_source,
            }
        ]
    )


def build_drivers(results: pd.DataFrame) -> pd.DataFrame:
    colour = results["TeamColor"].fillna("")
    return pd.DataFrame(
        {
            "driver_number": results["DriverNumber"].astype(str),
            "driver": results["Abbreviation"],
            "driver_id": results["DriverId"],
            "full_name": results["FullName"],
            "team": results["TeamName"],
            "team_id": results["TeamId"],
            "team_colour": colour.where(colour.eq("") | colour.str.startswith("#"), "#" + colour),
            "grid_position": _int(results["GridPosition"]),
            "position": _int(results["Position"]),
            "classified_position": results["ClassifiedPosition"],
            "status": results["Status"],
            "points": results["Points"],
            "laps": _int(results["Laps"]),
            "q1_ms": _ms(results["Q1"]),
            "q2_ms": _ms(results["Q2"]),
            "q3_ms": _ms(results["Q3"]),
        }
    )


def build_laps(laps: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": laps["DriverNumber"].astype(str),
            "driver": laps["Driver"],
            "team": laps["Team"],
            "lap_number": _int(laps["LapNumber"]),
            "lap_time_ms": _ms(laps["LapTime"]),
            "sector1_ms": _ms(laps["Sector1Time"]),
            "sector2_ms": _ms(laps["Sector2Time"]),
            "sector3_ms": _ms(laps["Sector3Time"]),
            "speed_i1_kph": laps["SpeedI1"],
            "speed_i2_kph": laps["SpeedI2"],
            "speed_fl_kph": laps["SpeedFL"],
            "speed_st_kph": laps["SpeedST"],
            "compound": laps["Compound"].replace({"nan": None, "UNKNOWN": None}),
            "tyre_life_laps": _int(laps["TyreLife"]),
            "fresh_tyre": laps["FreshTyre"],
            "stint": _int(laps["Stint"]),
            "lap_start_ms": _ms(laps["LapStartTime"]),
            "lap_end_ms": _ms(laps["Time"]),
            "lap_start_utc": _utc(laps["LapStartDate"]),
            "pit_in_ms": _ms(laps["PitInTime"]),
            "pit_out_ms": _ms(laps["PitOutTime"]),
            "track_status": laps["TrackStatus"],
            "position": _int(laps["Position"]),
            "is_personal_best": laps["IsPersonalBest"].astype("boolean"),
            "deleted": laps["Deleted"].astype("boolean"),
            "deleted_reason": laps["DeletedReason"].replace({"": None}),
            "is_accurate": laps["IsAccurate"],
            "source": "f1",
        }
    ).dropna(subset=["lap_number"])


def build_laps_ergast(laps: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": laps["DriverNumber"].astype(str),
            "driver": laps["Driver"],
            "lap_number": _int(laps["LapNumber"]),
            "lap_time_ms": _int(laps["LapTimeMs"]),
            "position": _int(laps["Position"]),
            "source": "ergast",
        }
    )


def build_stints(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per driver stint, from curated F1 laps (compound and tyre age per lap)."""
    laps = laps.dropna(subset=["stint"])
    if laps.empty:
        return pd.DataFrame()
    grouped = laps.sort_values("lap_number").groupby(["driver_number", "stint"], as_index=False)
    stints = grouped.agg(
        driver=("driver", "first"),
        compound=("compound", "first"),
        fresh_tyre=("fresh_tyre", "first"),
        tyre_life_start=("tyre_life_laps", "first"),
        first_lap=("lap_number", "min"),
        last_lap=("lap_number", "max"),
        laps=("lap_number", "count"),
    )
    stints["source"] = "f1"
    return stints


def build_stints_from_stops(laps: pd.DataFrame, stops: pd.DataFrame) -> pd.DataFrame:
    """Stints for races with Ergast laps only: split each driver's laps at their pit stops.
    Compound and tyre age stay unknown."""
    rows = []
    for (number, driver), own in laps.groupby(["driver_number", "driver"]):
        last = int(own["lap_number"].max())
        boundaries = sorted(stops.loc[stops["driver_number"] == number, "lap"].dropna().astype(int))
        start = 1
        for stint, end in enumerate([*boundaries, last], 1):
            if end < start:
                continue
            rows.append(
                {
                    "driver_number": number,
                    "driver": driver,
                    "stint": stint,
                    "first_lap": start,
                    "last_lap": end,
                    "laps": end - start + 1,
                    "source": "ergast",
                }
            )
            start = end + 1
    return pd.DataFrame(rows)


def build_pit_stops(laps: pd.DataFrame) -> pd.DataFrame:
    """Pair each lap's pit-in time with the next lap's pit-out time."""
    rows = []
    for number, own in laps.sort_values("lap_number").groupby("driver_number"):
        own = own.reset_index(drop=True)
        stop = 0
        for i in own.index[own["pit_in_ms"].notna()]:
            if i + 1 >= len(own) or pd.isna(own.at[i + 1, "pit_out_ms"]):
                continue  # retired in the pits, or the session ended
            stop += 1
            pit_in, pit_out = int(own.at[i, "pit_in_ms"]), int(own.at[i + 1, "pit_out_ms"])
            rows.append(
                {
                    "driver_number": number,
                    "driver": own.at[i, "driver"],
                    "stop": stop,
                    "lap": int(own.at[i, "lap_number"]),
                    "pit_in_ms": pit_in,
                    "pit_out_ms": pit_out,
                    "pit_lane_ms": pit_out - pit_in,
                    "source": "f1",
                }
            )
    return pd.DataFrame(rows)


def build_pit_stops_ergast(stops: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": stops["DriverNumber"].astype(str),
            "driver": stops["Driver"],
            "stop": _int(stops["Stop"]),
            "lap": _int(stops["Lap"]),
            "pit_lane_ms": _int(stops["DurationMs"]),
            "source": "ergast",
        }
    )


def build_car_samples(car: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": car["DriverNumber"].astype(str),
            "session_time_ms": _ms(car["SessionTime"]),
            "utc": _utc(car["Date"]),
            "speed_kph": car["Speed"].where(car["Speed"].between(0, MAX_SPEED_KPH)),
            "rpm": _int(car["RPM"]),
            # F1's feed sometimes sends gear 128, a glitch: real gears are 0 (neutral) to 8.
            "gear": _int(car["nGear"]).where(lambda g: g.between(0, 8)),
            # 104 is F1's "no reading", sent while the car is stopped with the engine off.
            "throttle_pct": car["Throttle"].where(car["Throttle"].between(0, 100)),
            "brake": car["Brake"].astype("boolean"),
            "drs": _int(car["DRS"]),
            "drs_open": car["DRS"].isin(DRS_OPEN),
        }
    )


def build_track_positions(pos: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "driver_number": pos["DriverNumber"].astype(str),
            "session_time_ms": _ms(pos["SessionTime"]),
            "utc": _utc(pos["Date"]),
            "status": pos["Status"],
            "x": pos["X"],
            "y": pos["Y"],
            "z": pos["Z"],
        }
    )


def build_weather(weather: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_time_ms": _ms(weather["Time"]),
            "air_temp_c": weather["AirTemp"],
            "track_temp_c": weather["TrackTemp"],
            "humidity_pct": weather["Humidity"],
            "pressure_mbar": weather["Pressure"],
            "rainfall": weather["Rainfall"].astype("boolean"),
            "wind_direction_deg": _int(weather["WindDirection"]),
            "wind_speed_ms": weather["WindSpeed"],
        }
    )


def build_race_control(rc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "utc": _utc(rc["Time"]),
            "lap": _int(rc["Lap"]),
            "category": rc["Category"],
            "message": rc["Message"],
            "status": rc["Status"],
            "flag": rc["Flag"],
            "scope": rc["Scope"],
            "sector": _int(rc["Sector"]),
            "driver_number": rc["RacingNumber"],
        }
    )


# --- writing ------------------------------------------------------------------------------


def to_table(name: str, frame: pd.DataFrame, sid: str) -> pa.Table:
    """Give a curated frame its table's fixed schema: add missing columns, drop
    duplicates on the table's key, and cast every column."""
    schema = SCHEMAS[name]
    frame = frame.assign(session_id=sid)
    for column in schema.names:
        if column not in frame:
            frame[column] = None
    frame = frame[schema.names].drop_duplicates(subset=KEYS[name], keep="last")
    frame = frame.sort_values(KEYS[name], kind="stable")
    return pa.Table.from_pandas(frame, schema=schema, preserve_index=False, safe=False)


def session_tables(directory: Path, record: dict) -> dict[str, pd.DataFrame]:
    """Every curated table for one raw session, as plain frames (before schema casting)."""
    frames: dict[str, pd.DataFrame] = {}
    raw = {feed: _read(directory, feed) for feed in ("laps", "car_data", "position")}
    raw |= {feed: _read(directory, feed) for feed in ("weather", "race_control", "results")}
    ergast_laps = _read(directory, "laps_ergast")
    ergast_stops = _read(directory, "pit_stops_ergast")

    laps_source = ""
    if raw["laps"] is not None:
        frames["laps"] = build_laps(raw["laps"])
        frames["stints"] = build_stints(frames["laps"])
        if record["code"] in ("R", "S"):
            frames["pit_stops"] = build_pit_stops(frames["laps"])
        laps_source = "f1"
    elif ergast_laps is not None:
        frames["laps"] = build_laps_ergast(ergast_laps)
        stops = build_pit_stops_ergast(ergast_stops) if ergast_stops is not None else None
        if stops is not None:
            frames["pit_stops"] = stops
        frames["stints"] = build_stints_from_stops(
            frames["laps"],
            stops if stops is not None else pd.DataFrame(columns=["driver_number", "lap"]),
        )
        laps_source = "ergast"

    frames["sessions"] = build_sessions(record, laps_source)
    builders: list[tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
        ("drivers", "results", build_drivers),
        ("car_samples", "car_data", build_car_samples),
        ("track_positions", "position", build_track_positions),
        ("weather", "weather", build_weather),
        ("race_control", "race_control", build_race_control),
    ]
    for table, feed, build in builders:
        if raw[feed] is not None and len(raw[feed]):
            frames[table] = build(raw[feed])
    return frames


def _fingerprint(record: dict) -> str:
    """Changes when the raw session is re-fetched or supplemented, or the curate code
    changes its output (CURATE_VERSION)."""
    return json.dumps(
        {
            "version": CURATE_VERSION,
            "fetched_at": record.get("fetched_at"),
            "supplements": record.get("supplements", {}),
        },
        sort_keys=True,
    )


def curate_session(marker: Path, out: str | Path, rebuild: bool = False) -> dict[str, int] | None:
    """Write every curated table for one raw session. Returns rows per table, or None
    when the session was already curated from the same raw data."""
    record = json.loads(marker.read_text())
    sid = session_id(record)
    out = Path(out)
    stamp = out / BUILD_DIR / f"{sid}.json"
    if not rebuild and stamp.exists():
        if json.loads(stamp.read_text()).get("fingerprint") == _fingerprint(record):
            return None
    season, kind = record["season"], SESSION_TYPES.get(record["code"], record["code"].lower())
    rows = {}
    for name, frame in session_tables(marker.parent, record).items():
        table = to_table(name, frame, sid)
        path = out / name / f"season={season}" / f"session_type={kind}" / f"{sid}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(path)  # readers never see a half-written file
        rows[name] = table.num_rows
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps({"fingerprint": _fingerprint(record), "rows": rows}, indent=2))
    return rows


def write_seasons(raw: str | Path, out: str | Path) -> pa.Table:
    """The seasons table: one row per season present in the raw zone, with its rules era."""
    seasons = sorted(int(p.name.removeprefix("season=")) for p in Path(raw).glob("season=*"))
    table = pa.table(
        {"season": pa.array(seasons, I16), "era": pa.array([era(s) for s in seasons], S)}
    )
    path = Path(out) / "seasons" / "seasons.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table


def curate_season(
    year: int, raw: str | Path, out: str | Path, rebuild: bool = False
) -> dict[str, Any]:
    """Curate every complete raw session of a season. Sessions still being fetched have
    no _session.json yet, so this is safe to run while a backfill is going."""
    built, unchanged, failed = 0, 0, []
    for marker in sorted(Path(raw, f"season={year}").glob(f"event=*/session=*/{MARKER}")):
        try:
            rows = curate_session(marker, out, rebuild)
        except Exception as exc:
            log.error("%s: %s", marker.parent, exc)
            failed.append(str(marker.parent))
            continue
        if rows is None:
            unchanged += 1
        else:
            built += 1
            log.info("%s: %s", marker.parent.relative_to(raw), rows)
    return {"season": year, "built": built, "unchanged": unchanged, "failed": failed}
