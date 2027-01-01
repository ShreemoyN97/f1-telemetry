"""The parts each team brings to each race, from the FIA's car presentation documents.

    f1t-upgrades download --seasons 2024 2025
    f1t-upgrades build

download saves each race's PDF into the raw zone (data/raw/fia/car_presentation),
skipping ones already there, with a pause of a few seconds between requests. build
reads every saved PDF into the curated table upgrades. See f1telemetry.ingestion.upgrades.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="save the FIA's PDFs into the raw zone")
    d.add_argument("--seasons", type=int, nargs="+", required=True)
    d.add_argument("--raw", default="data/raw")
    b = sub.add_parser("build", help="read the saved PDFs into the curated zone")
    b.add_argument("--raw", default="data/raw")
    b.add_argument("--curated", default="data/curated")
    args = parser.parse_args(argv)

    from f1telemetry.ingestion import upgrades

    if args.command == "download":
        for season in args.seasons:
            print(f"{season}: {len(upgrades.download_season(season, args.raw))} documents")
        return
    table = upgrades.build_upgrades(args.raw, args.curated)
    out = Path(args.curated) / "upgrades"
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "upgrades.parquet", index=False)
    unmatched = table["team"].isna().sum()
    races = len(table[["season", "event"]].drop_duplicates())
    print(f"{out}: {len(table)} parts from {races} races, {unmatched} parts with no team matched")
