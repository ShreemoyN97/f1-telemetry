"""f1t-trackgeo: put every layout's lap on the map (see f1telemetry.processing.trackgeo).

f1t-trackgeo                       writes curated/track_geo and curated/layout_fits
"""

import argparse
import logging
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="f1t-trackgeo", description=__doc__)
    parser.add_argument("--raw", default="data/raw", help="raw zone folder (default data/raw)")
    parser.add_argument("--curated", default="data/curated", help="curated zone folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from f1telemetry.processing.trackgeo import build_track_geo

    points, fits = build_track_geo(args.raw, args.curated)
    for name, frame in (("track_geo", points), ("layout_fits", fits)):
        folder = Path(args.curated) / name
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "part-0.parquet", index=False)
    good = int(fits["good_fit"].sum())
    print(f"{len(fits)} layouts placed, {good} within {15} m; {len(points)} points")


if __name__ == "__main__":
    main()
