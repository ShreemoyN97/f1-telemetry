"""Download whole seasons into the raw zone of the data lake.

    f1t-backfill 2018
    f1t-backfill 2018 --sessions R,Q --root data/raw

Needs an F1 TV sign-in first: python -m fastf1 auth f1tv --authenticate
Re-running skips sessions already complete. --fill-from-ergast fills races that have
no lap data with Ergast lap times and pit stops. FastF1's download cache is cleared after
each session (the Parquet files are the record), unless --keep-cache is given.
"""

from __future__ import annotations

import argparse
import atexit
import logging
import signal
import sys
from collections import Counter
from pathlib import Path

from f1telemetry.ingestion.backfill import (
    REQUEST_TIMES,
    backfill_season,
    fill_from_ergast,
    plan_season,
    restore_request_times,
    save_request_times,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("seasons", nargs="+", type=int, help="season years, e.g. 2018")
    parser.add_argument("--root", default="data/raw", help="raw zone folder (default data/raw)")
    parser.add_argument("--sessions", help="only these session codes, e.g. R,Q")
    parser.add_argument("--cache-dir", default=".fastf1-cache/backfill", help="FastF1 cache")
    parser.add_argument("--keep-cache", action="store_true", help="keep FastF1's download cache")
    parser.add_argument("--pause", type=float, default=3.0, help="seconds between sessions")
    parser.add_argument(
        "--fill-from-ergast",
        action="store_true",
        help="fill races with no lap data from Ergast lap times and pit stops",
    )
    parser.add_argument(
        "--retry-incomplete", action="store_true", help="re-fetch sessions saved with feeds missing"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for name in ("fastf1", "fastf1.core", "fastf1.req", "fastf1._api"):
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger("fastf1").propagate = False  # FastF1 prints its own warnings

    import fastf1

    Path(args.cache_dir).mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=args.cache_dir)
    # Carry FastF1's hourly request count over from the last run, and save it on the way
    # out, including when the run is stopped (SIGTERM, e.g. kill).
    request_times = Path(args.root) / REQUEST_TIMES
    Path(args.root).mkdir(parents=True, exist_ok=True)
    restored = restore_request_times(request_times)
    if restored:
        logging.getLogger("f1t.backfill").info(
            "%d requests from the last run still count towards this hour", restored
        )
    atexit.register(save_request_times, request_times)
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))

    def clear() -> None:
        save_request_times(request_times)
        if not args.keep_cache:
            fastf1.Cache.clear_cache(args.cache_dir, deep=True)

    wanted = set(args.sessions.upper().split(",")) if args.sessions else None

    for year in args.seasons:
        plans = [p for p in plan_season(year) if wanted is None or p.code in wanted]
        records = backfill_season(
            year,
            args.root,
            plans=plans,
            after_session=clear,
            pause_s=args.pause,
            retry_incomplete=args.retry_incomplete,
        )
        if args.fill_from_ergast:
            for r in fill_from_ergast(year, args.root):
                print(f"  {r['event']} {r['code']}: filled {r['supplements']} from Ergast")
        status = Counter(r["status"] for r in records)
        incomplete = [r for r in records if r.get("missing")]
        print(
            f"{year}: {len(records)} sessions, " + ", ".join(f"{n} {s}" for s, n in status.items())
        )
        for r in incomplete:
            print(f"  {r['event']} {r['code']}: missing {', '.join(r['missing'])}")


if __name__ == "__main__":
    main()
