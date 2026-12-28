"""Fetch a session and save it as Parquet.

    f1t-fetch 2024:Monza:R data/2024-Monza-R.parquet
    f1t-fetch 2024:Monza:R data/2024-Monza-R.parquet --source fastf1

OpenF1 (the default) needs no sign-in for sessions since 2023.
"""

from __future__ import annotations

import argparse

from f1telemetry.models import SessionRef
from f1telemetry.source import write_parquet


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="YEAR:EVENT:SESSION, e.g. 2024:Monza:R")
    parser.add_argument("output", help="Parquet file to write")
    parser.add_argument("--source", choices=["openf1", "fastf1"], default="openf1")
    parser.add_argument("--cache-dir", default=".fastf1-cache", help="FastF1 cache folder")
    args = parser.parse_args(argv)
    ref = SessionRef.parse(args.session)
    if args.source == "openf1":
        from f1telemetry.openf1 import load_openf1

        samples = load_openf1(ref)
    else:
        from f1telemetry.source import load_fastf1

        samples = load_fastf1(ref, args.cache_dir)
    count = write_parquet(samples, args.output)
    if count == 0:
        raise SystemExit(f"no samples found for {args.session}")
    print(f"wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
