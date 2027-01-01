"""Tag every lap in the curated zone with what happened on it: the context layer.

    f1t-tags
    f1t-tags --curated data/curated

Run f1t-curate first. Writes lap_tags beside laps, one file per session, rebuilt each
run (it takes about a minute). See f1telemetry.processing.tags for what each tag means.
"""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--curated", default="data/curated", help="curated zone folder")
    args = parser.parse_args(argv)

    from f1telemetry.processing.tags import build_lap_tags

    for kind, laps in sorted(build_lap_tags(args.curated).items()):
        print(f"{kind}: {laps} laps tagged")
