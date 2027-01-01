"""Build the circuits and layout-version tables from the curated zone.

    f1t-layouts
    f1t-layouts --seasons 2018 2019 --raw data/raw --curated data/curated

Run f1t-curate first. Each run rebuilds all four tables (circuits, layouts,
layout_outlines, event_layouts) from every season given, since a layout version
depends on every earlier event at its circuit.
"""

from __future__ import annotations

import argparse
import logging

from f1telemetry.processing.layouts import build_layouts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seasons", nargs="+", type=int, help="default: every season in raw")
    parser.add_argument("--raw", default="data/raw", help="raw zone folder (default data/raw)")
    parser.add_argument("--curated", default="data/curated", help="curated zone folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    frames = build_layouts(args.raw, args.curated, args.seasons)
    events, layouts = frames["event_layouts"], frames["layouts"]
    print(
        f"{len(frames['circuits'])} circuits, {len(layouts)} layouts, {len(events)} events "
        f"({events['measured_session_id'].notna().sum()} measured)"
    )
    for row in layouts[layouts["version"] > 1].itertuples():
        print(f"  new layout {row.layout_id}: from {row.first_season}, {row.length_m:.0f} m")
    for row in events[events["layout_id"].isna()].itertuples():
        print(f"  no layout: {row.season} round {row.round} {row.event}")


if __name__ == "__main__":
    main()
