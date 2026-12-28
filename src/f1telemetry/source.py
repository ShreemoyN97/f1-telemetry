"""Load sessions with FastF1 and cache them as Parquet.

Needs the "source" extra: pip install "f1telemetry[source]".
FastF1 is unofficial and not associated with Formula 1; the data stays in your
own cache and private bucket, never in this repository.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from f1telemetry.models import CarSample, SessionRef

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


def load_fastf1(ref: SessionRef, cache_dir: str | Path = ".fastf1-cache") -> Iterator[CarSample]:
    """Download (or read from FastF1's cache) every driver's car data for a session."""
    import fastf1  # imported here so the core library works without it

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    session = fastf1.get_session(ref.year, ref.event, ref.session)
    session.load(laps=False, telemetry=True, weather=False, messages=False)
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


def write_parquet(samples: Iterator[CarSample], path: str | Path) -> int:
    """Write samples to one Parquet file and return how many were written."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = {name: [] for name in COLUMNS}
    for s in samples:
        for name in COLUMNS:
            rows[name].append(getattr(s, name))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), str(path), compression="zstd")
    return len(rows["driver"])


def read_parquet(path: str | Path) -> Iterator[CarSample]:
    import pyarrow.parquet as pq

    for row in pq.read_table(str(path)).to_pylist():
        yield CarSample(**row)
