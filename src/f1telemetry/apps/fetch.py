"""Fetch a session with FastF1 and save it as Parquet.

f1t-fetch 2024:Monza:R data/2024-monza-R.parquet
"""

from __future__ import annotations

import argparse

from f1telemetry.models import SessionRef
from f1telemetry.source import load_fastf1, write_parquet


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", help="YEAR:EVENT:SESSION, e.g. 2024:Monza:R")
    parser.add_argument("output", help="Parquet file to write")
    parser.add_argument("--cache-dir", default=".fastf1-cache")
    args = parser.parse_args(argv)
    count = write_parquet(load_fastf1(SessionRef.parse(args.session), args.cache_dir), args.output)
    print(f"wrote {count} samples to {args.output}")


if __name__ == "__main__":
    main()
