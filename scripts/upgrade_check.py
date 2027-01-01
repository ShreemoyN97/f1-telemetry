"""M2, the upgrade check: did each team's declared performance parts make it quicker
against the field, in the race and in qualifying? 2024 to 2026. Results in
output/upgrades/.

    python scripts/upgrade_check.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import upgradecheck, weekend

OUT = Path("output/upgrades")
LAST_2026_ROUND = 23  # the whole season, now that the 2026 test is done


def _gap(a: pd.Series, b: pd.Series, seed: int = 0) -> tuple[float, list[float]]:
    rng = np.random.default_rng(seed)
    a, b = a.dropna().to_numpy(), b.dropna().to_numpy()
    boot = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(2000)]
    return 100 * (a.mean() - b.mean()), list(100 * np.percentile(boot, [5, 95]))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet("data/features/pace_laps.parquet")
    ev = weekend.evidence("data/curated")
    quali = ev[ev["code"] == "Q"][["event", "team", "onelap"]].rename(columns={"onelap": "gap"})
    ch = upgradecheck.changes(upgradecheck.pace(weekend.race_pace(table), quali))
    ch = ch[~((ch["season"] == 2026) & (ch["round"] > LAST_2026_ROUND))]
    parts = upgradecheck.parts_per_weekend(pd.read_parquet("data/curated/upgrades"))
    d = upgradecheck.check(ch, parts)
    d.to_parquet(OUT / "weekends.parquet", index=False)
    s = upgradecheck.summary(d).round(3)
    s.to_csv(OUT / "summary.csv")
    big, none = d[d["parts"] >= 3], d[d["parts"] == 0]
    effect = {
        "race_pct": _gap(big["race_delta_change"], none["race_delta_change"]),
        "quali_pct": _gap(big["quali_gap_change"], none["quali_gap_change"]),
    }
    verdicts = d[d["parts"] > 0]["verdict"].value_counts().to_dict()
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "by_parts": s.to_dict(orient="index"),
                "three_plus_vs_none": effect,
                "verdicts": verdicts,
            },
            indent=2,
            default=float,
        )  # fmt: skip
    )
    print(s.to_string())
    print(effect, verdicts)


if __name__ == "__main__":
    main()
