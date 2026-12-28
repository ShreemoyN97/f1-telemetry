"""Write samples and window stats to TimescaleDB. Needs the "stream" extra."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple

from f1telemetry.aggregate import WindowStats
from f1telemetry.models import CarSample

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS car_samples (
    session_key     text        NOT NULL,
    driver          text        NOT NULL,
    session_time_ms bigint      NOT NULL,
    speed_kph       real,
    rpm             integer,
    gear            smallint,
    throttle_pct    real,
    brake           boolean,
    drs             smallint
);
SELECT create_hypertable('car_samples', by_range('session_time_ms', 600000),
                         if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS window_stats (
    session_key      text    NOT NULL,
    driver           text    NOT NULL,
    window_start_ms  bigint  NOT NULL,
    samples          integer,
    avg_speed_kph    real,
    max_speed_kph    real,
    avg_throttle_pct real,
    brake_pct        real,
    PRIMARY KEY (session_key, driver, window_start_ms)
);
-- Wall-clock time the window was written, so Grafana can show a replay as it happens.
ALTER TABLE window_stats ADD COLUMN IF NOT EXISTS ingested_at timestamptz NOT NULL DEFAULT now();
"""


class TimescaleWriter:
    def __init__(self, dsn: str):
        import psycopg

        self.conn = psycopg.connect(dsn, autocommit=True)

    def init_schema(self) -> None:
        with self.conn.cursor() as cur:
            cur.execute(SCHEMA)

    def write_samples(self, samples: Sequence[CarSample]) -> None:
        if not samples:
            return
        with self.conn.cursor() as cur:
            with cur.copy(
                "COPY car_samples (session_key, driver, session_time_ms, speed_kph, rpm,"
                " gear, throttle_pct, brake, drs) FROM STDIN"
            ) as copy:
                for s in samples:
                    copy.write_row(astuple(s))

    def write_windows(self, windows: Sequence[WindowStats]) -> None:
        if not windows:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO window_stats (session_key, driver, window_start_ms, samples,"
                " avg_speed_kph, max_speed_kph, avg_throttle_pct, brake_pct)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                [astuple(w) for w in windows],
            )

    def close(self) -> None:
        self.conn.close()
