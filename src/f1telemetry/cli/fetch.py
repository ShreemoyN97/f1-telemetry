"""Fetch a session and save it as Parquet.

    f1t-fetch 2024:Monza:R data/2024-Monza-R.parquet
    f1t-fetch 2024:Monza:R data/2024-Monza-R.parquet --source fastf1
    f1t-fetch 2024:Monza:R data/2024-Monza-R.parquet --drivers-only

The file also stores the session's drivers and teams. --drivers-only adds them to a
file fetched before that, without downloading the car data again.

OpenF1 (the default) needs no sign-in for sessions since 2023.
"""

from __future__ import annotations

import argparse

from f1telemetry.ingestion.source import read_parquet, write_parquet
from f1telemetry.schema import SessionRef


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="YEAR:EVENT:SESSION, e.g. 2024:Monza:R")
    parser.add_argument("output", help="Parquet file to write")
    parser.add_argument("--source", choices=["openf1", "fastf1"], default="openf1")
    parser.add_argument("--cache-dir", default=".fastf1-cache", help="FastF1 cache folder")
    parser.add_argument(
        "--drivers-only",
        action="store_true",
        help="add drivers and teams to an existing file, keeping its car data",
    )
    args = parser.parse_args(argv)
    ref = SessionRef.parse(args.session)
    if args.source == "openf1":
        from f1telemetry.ingestion.openf1 import load_openf1, load_openf1_drivers

        drivers = load_openf1_drivers(ref)
        samples = [] if args.drivers_only else load_openf1(ref)
    else:
        from f1telemetry.ingestion.source import load_fastf1, load_fastf1_drivers

        drivers = load_fastf1_drivers(ref, args.cache_dir)
        samples = [] if args.drivers_only else load_fastf1(ref, args.cache_dir)
    if args.drivers_only:
        samples = list(read_parquet(args.output))
    count = write_parquet(samples, args.output, drivers)
    if count == 0:
        raise SystemExit(f"no samples found for {args.session}")
    print(f"wrote {count} samples and {len(drivers)} drivers to {args.output}")


if __name__ == "__main__":
    main()
