"""Load sessions with FastF1 and cache them as Parquet.

Needs the "source" extra: pip install "f1telemetry[source]".
FastF1 is unofficial and not associated with Formula 1; the data stays in your
own cache and private bucket, never in this repository.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path

from f1telemetry.schema import CarSample, DriverInfo, SessionRef

# Parquet key-value metadata holding the session's driver list as JSON.
DRIVERS_METADATA_KEY = b"f1telemetry.drivers"

COLUMNS = [
    "session_key",
    "driver",
    "session_time_ms",
    "speed_kph",
    "rpm",
    "gear",
    "throttle_pct",
    "brake",
    "drs",
]


def _fastf1_session(ref: SessionRef, cache_dir: str | Path, telemetry: bool):
    import fastf1  # imported here so the core library works without it

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    session = fastf1.get_session(ref.year, ref.event, ref.session)
    session.load(laps=False, telemetry=telemetry, weather=False, messages=False)
    return session


def load_fastf1_drivers(
    ref: SessionRef, cache_dir: str | Path = ".fastf1-cache"
) -> list[DriverInfo]:
    """Return each car number's driver and team for a session, from FastF1's results."""
    session = _fastf1_session(ref, cache_dir, telemetry=False)
    drivers = []
    for row in session.results.itertuples(index=False):
        colour = str(row.TeamColor or "").lstrip("#")
        drivers.append(
            DriverInfo(
                session_key=ref.key,
                driver=str(row.DriverNumber),
                acronym=str(row.Abbreviation or row.DriverNumber),
                full_name=str(row.FullName or ""),
                team=str(row.TeamName or "Unknown"),
                team_colour=f"#{colour}" if colour else "",
            )
        )
    return drivers


def load_fastf1(ref: SessionRef, cache_dir: str | Path = ".fastf1-cache") -> Iterator[CarSample]:
    """Download (or read from FastF1's cache) every driver's car data for a session."""
    session = _fastf1_session(ref, cache_dir, telemetry=True)
    for driver, data in session.car_data.items():
        for row in data.itertuples(index=False):
            yield CarSample(
                session_key=ref.key,
                driver=str(driver),
                session_time_ms=int(row.SessionTime.total_seconds() * 1000),
                speed_kph=float(row.Speed),
                rpm=int(row.RPM),
                gear=int(row.nGear),
                throttle_pct=float(row.Throttle),
                brake=bool(row.Brake),
                drs=int(row.DRS),
            )


def write_parquet(
    samples: Iterable[CarSample], path: str | Path, drivers: Iterable[DriverInfo] = ()
) -> int:
    """Write samples (and the driver list, as file metadata) to one Parquet file.

    Returns how many samples were written.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = {name: [] for name in COLUMNS}
    for s in samples:
        for name in COLUMNS:
            rows[name].append(getattr(s, name))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(rows)
    driver_list = [asdict(d) for d in drivers]
    if driver_list:
        table = table.replace_schema_metadata({DRIVERS_METADATA_KEY: json.dumps(driver_list)})
    pq.write_table(table, str(path), compression="zstd")
    return len(rows["driver"])


def read_parquet(path: str | Path) -> Iterator[CarSample]:
    import pyarrow.parquet as pq

    for row in pq.read_table(str(path)).to_pylist():
        yield CarSample(**row)


def read_drivers(path: str | Path) -> list[DriverInfo]:
    """Return the driver list stored in a Parquet file, or [] for files written without one."""
    import pyarrow.parquet as pq

    metadata = pq.read_schema(str(path)).metadata or {}
    raw = metadata.get(DRIVERS_METADATA_KEY)
    return [DriverInfo(**d) for d in json.loads(raw)] if raw else []
