"""M9, the debrief: writes output/feedback/2026-rNN/debrief.md from the round's
diagnosis.

    python scripts/debrief.py 3        # one round
    python scripts/debrief.py          # every diagnosed round
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from f1telemetry.models import debrief

ROOT = Path("output/feedback")


def main(rounds: list[int]) -> None:
    dirs = [ROOT / f"2026-r{r:02d}" for r in rounds] if rounds else sorted(ROOT.glob("2026-r*"))
    for d in dirs:
        diag = d / "diagnosis.json"
        if not diag.exists():
            continue
        text = debrief.markdown(json.loads(diag.read_text()))
        (d / "debrief.md").write_text(text)
        print(d / "debrief.md")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
