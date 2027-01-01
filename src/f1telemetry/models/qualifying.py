"""M6, the qualifying predictor: each team's gap to pole, and the order it gives.

Target: the team's best lap in qualifying against the session's best (0 for the pole
team), from weekend.evidence.

Evidence, all known before qualifying starts:

- practice: the team's one-lap gap in the last practice before qualifying, and its
  median over the weekend's practice sessions (teams run light fuel late in practice);
- sprint qualifying, on sprint weekends;
- form: the team's qualifying gap at its last races, recent ones counting more.

A ridge fit on earlier seasons only blends them; the gaps are in percent while fitting.
Drivers get their team's gap plus their own recent gap to the teammate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FORM_RACES = 4
FORM_DECAY = 0.7
RIDGE = 1.0
SCALE = 100.0  # gaps in percent while fitting
INPUTS = ("last_practice", "practice", "sq", "form")
PRACTICE = ("FP1", "FP2", "FP3")


def _form(q: pd.DataFrame) -> pd.Series:
    """Per (event, team): the team's decayed mean qualifying gap over its last
    FORM_RACES races before this one."""
    q = q.sort_values(["season", "round"])
    out = {}
    for team, g in q.groupby("team"):
        gaps = g["gap"].to_numpy(float)
        for i, event in enumerate(g["event"]):
            past = gaps[max(0, i - FORM_RACES) : i][::-1]
            if len(past):
                w = FORM_DECAY ** np.arange(len(past))
                out[(event, team)] = float((past * w).sum() / w.sum())
    return pd.Series(out, name="form")


def table(ev: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per event and team: the qualifying gap and the evidence before it.
    events: event, season, round."""
    q = ev[ev["code"] == "Q"][["event", "team", "onelap"]].rename(columns={"onelap": "gap"})
    q = q.merge(events, on="event")
    prac = ev[ev["code"].isin(PRACTICE)].copy()
    prac["order"] = prac["code"].map({c: i for i, c in enumerate(PRACTICE)})
    last = prac.sort_values("order").groupby(["event", "team"])["onelap"].last()
    med = prac.groupby(["event", "team"])["onelap"].median()
    sq = ev[ev["code"] == "SQ"].set_index(["event", "team"])["onelap"]
    t = q.set_index(["event", "team"])
    t["last_practice"] = last
    t["practice"] = med
    t["sq"] = sq
    t["form"] = _form(q)
    return t.reset_index()


def _design(d: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    cols = [np.ones(len(d))]
    for c in INPUTS:
        v = d[c].astype(float) * SCALE
        fill = float(ref[c].astype(float).median() * SCALE) if ref[c].notna().any() else 0.0
        cols += [v.fillna(fill).to_numpy(), d[c].isna().to_numpy(float)]
    return np.column_stack(cols)


def walk_forward(t: pd.DataFrame, test_seasons, min_seasons: int = 2) -> pd.DataFrame:
    """Per event and team, the predicted gap: fitted on earlier seasons. Baselines: the
    last practice as it is, and form alone."""
    out = []
    for season in sorted(set(test_seasons)):
        train = t[(t["season"] < season) & t["gap"].notna()]
        if train["season"].nunique() < min_seasons:
            continue
        A, y = _design(train, train), train["gap"].to_numpy(float) * SCALE
        pen = RIDGE * np.eye(A.shape[1])
        pen[0, 0] = 0
        b = np.linalg.solve(A.T @ A + pen, A.T @ y)
        test = t[t["season"] == season].copy()
        test["predicted"] = np.clip(_design(test, train) @ b / SCALE, 0, None)
        test["base_practice"] = test["last_practice"].fillna(test["practice"])
        test["base_form"] = test["form"]
        out.append(test)
    return pd.concat(out, ignore_index=True)


def order_scores(p: pd.DataFrame, cols=("predicted", "base_practice", "base_form")) -> pd.DataFrame:
    """Per event: the rank correlation of each prediction's team order with qualifying's,
    and whether it had the pole team first."""
    rows = []
    for event, g in p.groupby("event"):
        g = g.dropna(subset=["gap"])
        if len(g) < 5:
            continue
        r = {"event": event, "season": g["season"].iloc[0]}
        truth = g["gap"].rank()
        pole = g.loc[g["gap"].idxmin(), "team"]
        for c in cols:
            v = g[c]
            if v.notna().sum() < 5:
                r[f"{c}_rho"], r[f"{c}_pole"] = np.nan, np.nan
                continue
            r[f"{c}_rho"] = truth.corr(v.rank(), method="pearson")
            r[f"{c}_pole"] = float(g.loc[v.idxmin(), "team"] == pole)
        rows.append(r)
    return pd.DataFrame(rows)
