"""f1t-weather: the detailed weather report for every event day (f1telemetry.ingestion.weather).

f1t-weather              writes curated/weather_report; needs curated/track_geo
                         (f1t-trackgeo) for each sector's point
"""

import argparse
import logging
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="f1t-weather", description=__doc__)
    parser.add_argument("--raw", default="data/raw", help="raw zone folder (default data/raw)")
    parser.add_argument("--curated", default="data/curated", help="curated zone folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from f1telemetry.ingestion.weather import build_weather_report

    report = build_weather_report(args.raw, args.curated)
    folder = Path(args.curated) / "weather_report"
    folder.mkdir(parents=True, exist_ok=True)
    report.to_parquet(folder / "part-0.parquet", index=False)
    events = report[["season", "round"]].drop_duplicates()
    print(f"{len(events)} events, {len(report)} rows of 15 minutes")


if __name__ == "__main__":
    main()
