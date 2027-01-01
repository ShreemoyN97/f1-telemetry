"""Write samples, window stats and drivers to TimescaleDB. Needs the "stream" extra."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple

from f1telemetry.schema import CarSample, DriverInfo
from f1telemetry.streaming.aggregate import WindowStats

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

CREATE TABLE IF NOT EXISTS drivers (
    session_key text NOT NULL,
    driver      text NOT NULL,
    acronym     text NOT NULL,
    full_name   text,
    team        text NOT NULL,
    team_colour text,
    PRIMARY KEY (session_key, driver)
);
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
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
                # A replay of the same session rewrites its windows and stamps them
                # with the current time, so the dashboard shows every replay live.
                " ON CONFLICT (session_key, driver, window_start_ms) DO UPDATE SET"
                " samples = EXCLUDED.samples, avg_speed_kph = EXCLUDED.avg_speed_kph,"
                " max_speed_kph = EXCLUDED.max_speed_kph,"
                " avg_throttle_pct = EXCLUDED.avg_throttle_pct,"
                " brake_pct = EXCLUDED.brake_pct, ingested_at = now()",
                [astuple(w) for w in windows],
            )

    def write_drivers(self, drivers: Sequence[DriverInfo]) -> None:
        if not drivers:
            return
        with self.conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO drivers (session_key, driver, acronym, full_name, team, team_colour)"
                " VALUES (%s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (session_key, driver) DO UPDATE SET acronym = EXCLUDED.acronym,"
                " full_name = EXCLUDED.full_name, team = EXCLUDED.team,"
                " team_colour = EXCLUDED.team_colour",
                [astuple(d) for d in drivers],
            )

    def close(self) -> None:
        self.conn.close()
