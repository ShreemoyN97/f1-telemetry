"""M3, the practice run planner: writes output/planner/<event>.json from the event's
track prior (scripts/track_prior.py).

    python scripts/run_planner.py 2026-04
    python scripts/run_planner.py          # every prior card
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from f1telemetry.models import planner

PRIOR = Path("output/prior")
OUT = Path("output/planner")
NEW_ERA = {2014, 2022, 2026}  # first seasons of new car rules


def main(events: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cards = [PRIOR / f"{e}.json" for e in events] if events else sorted(PRIOR.glob("*.json"))
    for path in cards:
        c = json.loads(path.read_text())
        out = planner.plan(c["inputs"], c["laps"], new_era=int(c["event"][:4]) in NEW_ERA)
        (OUT / path.name).write_text(json.dumps({"event": c["event"], **out}, indent=2))
        print(c["event"], [(x["tyre"], x["regret_s"], x["value_s"]) for x in out["compounds"]])


if __name__ == "__main__":
    main(sys.argv[1:])
