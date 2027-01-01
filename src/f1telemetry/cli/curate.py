"""Build the curated zone of the data lake from the raw zone.

    f1t-curate 2018
    f1t-curate 2018 2019 --raw data/raw --out data/curated

Only sessions whose raw data changed since the last run are rebuilt (--rebuild forces
all), and sessions still being fetched are left alone, so it can run during a backfill.
"""

from __future__ import annotations

import argparse
import logging

from f1telemetry.processing.curate import curate_season, write_seasons


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("seasons", nargs="+", type=int, help="season years, e.g. 2018")
    parser.add_argument("--raw", default="data/raw", help="raw zone folder (default data/raw)")
    parser.add_argument("--out", default="data/curated", help="curated zone folder")
    parser.add_argument("--rebuild", action="store_true", help="rebuild every session")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    for year in args.seasons:
        report = curate_season(year, args.raw, args.out, args.rebuild)
        print(
            f"{year}: {report['built']} sessions built, {report['unchanged']} unchanged, "
            f"{len(report['failed'])} failed"
        )
        for path in report["failed"]:
            print(f"  failed: {path}")
    write_seasons(args.raw, args.out)


if __name__ == "__main__":
    main()
