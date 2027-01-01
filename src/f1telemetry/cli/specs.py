"""How each team's car is built, from F1DB and each car's Wikipedia page.

    f1t-specs download --seasons 2018 2019 2020 2021 2022 2023 2024 2025 2026
    f1t-specs build

download saves the latest F1DB release and each car's Wikipedia page into the raw zone,
skipping pages already saved, one request every few seconds. build writes the curated
table car_specs. See f1telemetry.ingestion.specs.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("download", "save F1DB and the cars' pages"), ("build", "write car_specs")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--seasons", type=int, nargs="+", default=list(range(2018, 2027)))
        p.add_argument("--raw", default="data/raw")
        p.add_argument("--curated", default="data/curated")
    args = parser.parse_args(argv)

    from f1telemetry.ingestion import specs

    if args.command == "download":
        print(f"F1DB: {specs.download_f1db(args.raw)}")
        print(f"{len(specs.download_pages(args.raw, args.seasons))} car pages")
        return
    table = specs.build_car_specs(args.raw, args.curated, args.seasons)
    out = Path(args.curated) / "car_specs"
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / "car_specs.parquet", index=False)
    print(f"{out}: {len(table)} cars, {table['front_pullrod'].isna().sum()} without suspension")
