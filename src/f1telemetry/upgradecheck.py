"""M2, the upgrade check: did a team's new parts make it quicker against the field?

For each team and race, the team's pace against the field is measured two ways:

- race: its median clean racing lap against the field's (weekend.race_pace);
- qualifying: its best qualifying lap against pole (weekend.evidence).

The change at a race is the team's pace there and at the next AFTER races, against its
pace over the BEFORE races before it (negative: quicker). Weekends with declared
performance parts (the FIA's car presentation documents, 2024 on) are set against the
team's weekends without: the spread of those is the noise an upgrade has to beat, since
tracks suit cars differently.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BEFORE = 3
AFTER = 2  # this race and the next
MIN_NOISE_RACES = 6
Z_WORKED = 1.0  # a change this many noise spreads quicker counts as "worked"


def pace(race: pd.DataFrame, quali: pd.DataFrame) -> pd.DataFrame:
    """One row per season, round, event and team: race_delta and quali_gap (fractions)."""
    q = quali[["event", "team", "gap"]].rename(columns={"gap": "quali_gap"})
    r = race[["season", "round", "event", "team", "team_delta"]].rename(
        columns={"team_delta": "race_delta"}
    )
    return r.merge(q, on=["event", "team"], how="outer").dropna(subset=["season"])


def changes(p: pd.DataFrame) -> pd.DataFrame:
    """Per team and race: the change in race_delta and quali_gap at this race against the
    BEFORE races before it, within the season."""
    out = []
    for (_, _), g in p.sort_values(["season", "round"]).groupby(["season", "team"]):
        g = g.copy()
        for c in ("race_delta", "quali_gap"):
            before = g[c].shift().rolling(BEFORE, min_periods=2).mean()
            after = g[c][::-1].rolling(AFTER, min_periods=1).mean()[::-1]
            g[f"{c}_change"] = after - before
        out.append(g)
    return pd.concat(out, ignore_index=True)


def parts_per_weekend(upgrades: pd.DataFrame) -> pd.DataFrame:
    """Per season, round and team: performance parts declared, and the areas they touch."""
    u = upgrades[upgrades["reason_kind"] == "performance"]
    return (
        u.groupby(["season", "round", "team"])
        .agg(parts=("item", "size"), areas=("area", lambda a: ",".join(sorted(set(a)))))
        .reset_index()
    )


def check(ch: pd.DataFrame, parts: pd.DataFrame, first_season: int = 2024) -> pd.DataFrame:
    """Per upgrade weekend: the change in race and qualifying pace, the team's noise
    (spread of its changes on weekends without parts), and the verdict."""
    d = ch[ch["season"] >= first_season].merge(parts, on=["season", "round", "team"], how="left")
    d["parts"] = d["parts"].fillna(0).astype(int)
    quiet = d[d["parts"] == 0]
    noise = quiet.groupby("team")[["race_delta_change", "quali_gap_change"]].agg(
        lambda s: s.std() if s.notna().sum() >= MIN_NOISE_RACES else np.nan
    )
    all_noise = quiet[["race_delta_change", "quali_gap_change"]].std()
    noise = noise.fillna(all_noise).add_suffix("_noise")
    d = d.join(noise, on="team")
    for c in ("race_delta", "quali_gap"):
        d[f"{c}_z"] = d[f"{c}_change"] / d[f"{c}_change_noise"]
    z = d[["race_delta_z", "quali_gap_z"]].mean(axis=1)
    d["verdict"] = np.select(
        [d["parts"] == 0, z <= -Z_WORKED, z >= Z_WORKED],
        ["no parts", "worked", "slower"],
        "unclear",
    )
    return d


def summary(d: pd.DataFrame) -> pd.DataFrame:
    """Mean change on weekends with and without parts, by parts brought."""
    d = d.copy()
    d["brought"] = pd.cut(d["parts"], [-1, 0, 2, 5, 100], labels=["none", "1-2", "3-5", "6+"])
    return d.groupby("brought", observed=True).agg(
        weekends=("team", "size"),
        race_change_pct=("race_delta_change", lambda s: 100 * s.mean()),
        quali_change_pct=("quali_gap_change", lambda s: 100 * s.mean()),
    )
