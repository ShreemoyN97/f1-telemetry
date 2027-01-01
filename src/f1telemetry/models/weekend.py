"""M4, the weekend pace update: how fast each team really is, after each session.

Before any running the only guide is history: each team's recent form, its race pace
against the field over its last races. Each session then adds evidence: practice long
runs (race-like pace), the best single laps (one-lap pace) and, on sprint weekends, the
sprint. After each session the estimate is a blend of history and the weekend so far,
with weights learned on earlier seasons only, so the weights themselves answer "how much
should history count at FP1, FP2, FP3 and after qualifying?".

Two things are predicted for the race, as the pre-race model's misses split:
- each team's race pace against the field (team_delta: 0.004 is 0.4% slower than the
  field's median race lap), and
- the field's race pace against the reference lap (field_ratio), the "whole race runs
  quicker or slower" part.

Everything is built from the curated laps and the pace table; nothing here trains on
the race being predicted or any later one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace

FORM_RACES = 3  # history: the team's median race delta over its last races
FORM_DECAY = 0.7  # each race further back counts this much less
ONE_LAP_PACE = 1.07  # a session's laps within 107% of its fastest count as push laps
RIDGE = 1.0  # how hard the blend is pulled towards plain history, in delta units
# The sessions in the order they run, by code; a weekend has some of them.
SESSIONS = ("FP1", "FP2", "FP3", "SQ", "SS", "S", "Q")
DELTA_SCALE = 100.0  # deltas in percent while fitting, so RIDGE means the same everywhere
FEATURES = ("form", "longrun", "onelap", "sprint")


# --- what the race showed: the target ----------------------------------------------


def race_pace(table: pd.DataFrame) -> pd.DataFrame:
    """Per race and team: the team's median clean racing lap against the field's
    (team_delta), the field's median against the reference (field_ratio), and how many
    laps that came from."""
    race = table[table["clean_racing"].fillna(False).astype(bool)]
    race = race[["season", "round", "event", "team", "ratio"]].dropna()
    field = race.groupby("event")["ratio"].median().rename("field_ratio")
    team = race.groupby(["season", "round", "event", "team"])["ratio"].agg(["median", "size"])
    team = team.reset_index().merge(field.reset_index(), on="event")
    team["team_delta"] = team["median"] / team["field_ratio"] - 1
    return team.rename(columns={"size": "race_laps"}).drop(columns="median")


def form(races: pd.DataFrame) -> pd.DataFrame:
    """Per race and team, history alone: the team's race delta over its last FORM_RACES
    races before this one, the nearer ones counting more, and the field's race ratio
    over the last races (the field_ratio prior). No race counts for itself."""
    races = races.sort_values(["season", "round"]).copy()
    weights = FORM_DECAY ** np.arange(FORM_RACES)

    def weighted(values: pd.Series) -> pd.Series:
        past = values.shift()
        out = pd.Series(np.nan, index=values.index)
        for i in range(len(values)):
            v = past.iloc[max(0, i - FORM_RACES + 1) : i + 1].to_numpy()[::-1]
            v = v[~np.isnan(v)]
            if len(v):
                out.iloc[i] = np.average(v, weights=weights[: len(v)])
        return out

    races["form"] = races.groupby("team", group_keys=False)["team_delta"].apply(weighted)
    by_race = races.drop_duplicates("event")[["event", "season", "round", "field_ratio"]]
    by_race = by_race.sort_values(["season", "round"])
    by_race["field_prior"] = by_race["field_ratio"].shift().rolling(FORM_RACES, 1).median()
    return races.merge(by_race[["event", "field_prior"]], on="event")


# --- what each session showed: the evidence ----------------------------------------


def session_code(session_id: pd.Series) -> pd.Series:
    return session_id.astype(str).str.rsplit("-", n=1).str[1]


def evidence(curated: str | Path) -> pd.DataFrame:
    """Per session and team: long-run delta and laps, one-lap gap to the session's best,
    and for sprints the sprint long-run delta, with the field's long-run ratio."""
    curated = Path(curated)
    out = []
    for kind in ("practice", "qualifying", "sprint_qualifying", "sprint"):
        laps = pace._read(curated, "laps", session_type=kind)
        if laps.empty:
            continue
        laps = laps[laps["lap_time_ms"].notna()]
        runs = pace.long_runs(laps)
        if not runs.empty:
            lr = runs.groupby(["session_id", "team"]).agg(
                longrun=("delta", "median"), longrun_laps=("delta", "size")
            )
            field = runs.groupby("session_id")["lap_time_ms"].median().rename("field_longrun_ms")
            lr = lr.join(field, on="session_id")
        else:
            lr = pd.DataFrame()
        valid = laps[~laps["deleted"].fillna(False).astype(bool)]
        best = valid.groupby("session_id")["lap_time_ms"].transform("min")
        push = valid[valid["lap_time_ms"] <= ONE_LAP_PACE * best]
        one = push.groupby(["session_id", "team"])["lap_time_ms"].min().rename("best_ms")
        one = one.reset_index()
        one["onelap"] = one["best_ms"] / one.groupby("session_id")["best_ms"].transform("min") - 1
        both = one.set_index(["session_id", "team"])[["onelap"]]
        if len(lr):
            both = both.join(lr, how="outer")
        out.append(both.reset_index())
    ev = pd.concat(out, ignore_index=True)
    ev["code"] = session_code(ev["session_id"])
    ev["event"] = ev["session_id"].str.rsplit("-", n=1).str[0]
    # Sprint long runs are race laps: kept apart from practice long runs.
    sprint = ev["code"] == "S"
    ev["sprint"] = ev["longrun"].where(sprint)
    ev.loc[sprint, ["longrun", "longrun_laps", "field_longrun_ms"]] = np.nan
    return ev


def snapshots(ev: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Per event, team and session of the weekend (in the order they ran): the evidence
    from every session up to and including it. longrun is the lap-weighted mean of the
    long-run deltas so far, onelap the best one-lap gap so far, sprint the sprint's.
    "before" is the snapshot with no running yet."""
    order = sessions.assign(code=session_code(sessions["session_id"]))
    order = order[order["code"].isin(SESSIONS)].sort_values("start_utc")
    order["event"] = order["session_id"].str.rsplit("-", n=1).str[0]
    order["step"] = order.groupby("event").cumcount() + 1
    ev = ev.merge(order[["session_id", "step"]], on="session_id")
    rows = []
    for event, sess in order.groupby("event"):
        mine = ev[ev["event"] == event]
        teams = mine["team"].dropna().unique()
        sprint_weekend = sess["code"].isin(["S", "SQ", "SS"]).any()
        rows += [
            {
                "event": event,
                "team": t,
                "after": "before",
                "step": 0,
                "sprint_weekend": sprint_weekend,
            }
            for t in teams
        ]
        for _, s in sess.iterrows():
            done = mine[mine["step"] <= s["step"]]
            for team, g in done.groupby("team"):
                lr = g.dropna(subset=["longrun"])
                row = {
                    "event": event,
                    "team": team,
                    "after": s["code"],
                    "step": s["step"],
                    "sprint_weekend": sprint_weekend,
                    "onelap": g["onelap"].min(),
                    "sprint": g["sprint"].dropna().mean() if g["sprint"].notna().any() else np.nan,
                }
                if len(lr):
                    row["longrun"] = np.average(lr["longrun"], weights=lr["longrun_laps"])
                    row["longrun_laps"] = lr["longrun_laps"].sum()
                rows.append(row)
    snap = pd.DataFrame(rows)
    # The field's long-run pace so far, for the field_ratio part.
    field = ev.dropna(subset=["field_longrun_ms"]).merge(order[["session_id"]], on="session_id")
    snap = snap.merge(_field_so_far(field, order), on=["event", "step"], how="left")
    # one-lap gaps are against the best team; centre them on the field like long runs
    snap["onelap"] = snap["onelap"] - snap.groupby(["event", "step"])["onelap"].transform("median")
    return snap


def _field_so_far(field: pd.DataFrame, order: pd.DataFrame) -> pd.DataFrame:
    """Per event and step: the field's median long-run lap over the sessions so far."""
    f = field.drop_duplicates("session_id")[["session_id", "event", "field_longrun_ms"]]
    f = f.merge(order[["session_id", "step"]], on="session_id")
    rows = []
    for event, steps in order.groupby("event"):
        mine = f[f["event"] == event]
        for step in [0, *steps["step"]]:
            done = mine[mine["step"] <= step]
            ms = done["field_longrun_ms"].median() if len(done) else np.nan
            rows.append({"event": event, "step": step, "field_longrun_ms": ms})
    return pd.DataFrame(rows)


# --- the blend -------------------------------------------------------------------


def label(snap: pd.DataFrame) -> pd.Series:
    """Which blend a snapshot uses: the session just run, sprint weekends apart."""
    return np.where(snap["sprint_weekend"], "sprint:", "") + snap["after"]


def _design(d: pd.DataFrame) -> np.ndarray:
    """form, then each piece of evidence as its gap to form (0 where missing), in percent:
    a weight on a gap says how far the estimate moves from history towards it."""
    cols = [d["form"].fillna(0)]
    for f in FEATURES[1:]:
        cols.append((d[f] - d["form"].fillna(0)).fillna(0))
    return np.column_stack(cols) * DELTA_SCALE


def fit_blend(train: pd.DataFrame) -> np.ndarray:
    """Ridge weights for one snapshot type: target = w0 * form + sum w_i * (evidence_i -
    form), pulled towards plain history (w0 = 1, the rest 0)."""
    X = _design(train)
    y = train["team_delta"].to_numpy() * DELTA_SCALE
    prior = np.zeros(X.shape[1])
    prior[0] = 1.0
    A = X.T @ X + RIDGE * len(X) / 100 * np.eye(X.shape[1])
    b = X.T @ (y - X @ prior)
    return prior + np.linalg.solve(A, b)


def walk_forward(
    snap: pd.DataFrame, test_seasons, min_seasons: int = 2, fallback: bool = False
) -> tuple:
    """Season by season: fit each snapshot type's blend on every earlier season and
    predict this one's. Returns the predictions and the weights each season used.
    A season with fewer than min_seasons before it is skipped, or with fallback given
    plain history."""
    snap = snap.assign(kind=label(snap))
    preds, weights = [], []
    for season in sorted(set(test_seasons)):
        train = snap[(snap["season"] < season) & snap["team_delta"].notna()]
        few = train["season"].nunique() < min_seasons
        if few and not fallback:
            continue
        test = snap[snap["season"] == season]
        for kind, t in test.groupby("kind"):
            tr = train[train["kind"] == kind]
            if few or len(tr) < 30:  # a snapshot type too rare to fit: plain history
                w = np.r_[1.0, np.zeros(len(FEATURES) - 1)]
            else:
                w = fit_blend(tr)
            weights.append(
                {
                    "season": season,
                    "kind": kind,
                    **dict(zip(FEATURES, w, strict=True)),
                    "n": len(tr),
                }
            )
            preds.append(t.assign(predicted=_design(t) @ w / DELTA_SCALE))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(weights)


# --- the field's race pace --------------------------------------------------------
# log(field race ratio) = a + b log(practice long runs so far / pole) + c log(the field's
# race ratio the last time at this layout) + d (race-day minus practice track temperature)
# + e lap length + f average speed. Fitted on earlier seasons per snapshot type; better
# than practice alone in every period with four or more seasons to learn from.
FIELD_INPUTS = ("ln_now", "ln_last", "temp_gap", "len_km", "speed")


def field_inputs(curated: str | Path, snap: pd.DataFrame) -> pd.DataFrame:
    """snap with the field model's inputs: track history, temperature gap and layout."""
    curated = Path(curated)
    lay = pd.read_parquet(curated / "event_layouts")
    lay = lay[["season", "round", "layout_id", "length_m", "avg_speed_kph"]]
    events = snap.drop_duplicates("event")[["event", "season", "round", "field_ratio"]]
    events = events.merge(lay, on=["season", "round"], how="left").sort_values(["season", "round"])
    events["track_last"] = events.groupby("layout_id")["field_ratio"].shift()
    w = pd.read_parquet(curated / "weather", columns=["session_id", "track_temp_c"])
    w["code"] = session_code(w["session_id"])
    w["event"] = w["session_id"].str.rsplit("-", n=1).str[0]
    temp = w.groupby(["event", "code"])["track_temp_c"].mean().unstack()
    practice = [c for c in ("FP1", "FP2", "FP3") if c in temp]
    gap = (temp.get("R") - temp[practice].mean(axis=1)).rename("temp_gap")
    events = events.merge(gap.reset_index(), on="event", how="left")
    cols = ["event", "track_last", "temp_gap", "length_m", "avg_speed_kph"]
    out = snap.merge(events[cols], on="event", how="left")
    now = out["field_now"].where(out["field_now"] > 0)
    out["ln_now"] = np.log(now)
    out["ln_last"] = np.log(out["track_last"]).fillna(out["ln_now"])
    out["temp_gap"] = out["temp_gap"].fillna(0.0)
    out["len_km"] = out["length_m"] / 1000
    out["speed"] = out["avg_speed_kph"] / 100
    return out


def field_walk_forward(snap: pd.DataFrame, test_seasons, min_seasons: int = 2) -> pd.DataFrame:
    """Per event and snapshot: the field's race ratio, fitted per snapshot type on every
    earlier season. Before min_seasons of history, or with no long runs yet, it is the
    practice long runs as they are, else the last few races' field ratio."""
    ev = snap.drop_duplicates(["event", "step"]).assign(kind=lambda d: label(d))
    out = []
    for season in sorted(set(test_seasons)):
        train = ev[(ev["season"] < season) & ev["ln_now"].notna() & ev["field_ratio"].notna()]
        test = ev[ev["season"] == season].copy()
        test["field_predicted"] = np.exp(test["ln_now"]).fillna(test["field_prior"])
        if train["season"].nunique() >= min_seasons:
            for kind, t in test[test["ln_now"].notna()].groupby("kind"):
                tr = train[train["kind"] == kind]
                if len(tr) < 15:
                    continue
                A = _field_design(tr, tr)
                b, *_ = np.linalg.lstsq(A, np.log(tr["field_ratio"].astype(float)), rcond=None)
                test.loc[t.index, "field_predicted"] = np.exp(_field_design(t, tr) @ b)
        out.append(test[["event", "step", "field_predicted"]])
    return pd.concat(out, ignore_index=True)


def _field_design(d: pd.DataFrame, ref: pd.DataFrame) -> np.ndarray:
    cols = [np.ones(len(d))]
    for c in FIELD_INPUTS:
        cols.append(d[c].astype(float).fillna(ref[c].astype(float).median()).to_numpy())
    return np.column_stack(cols)


# --- what the pre-race model gets ---------------------------------------------------
LAP_FEATURES = ["m4_team_delta", "m4_field_ratio"]


def estimates(curated: str | Path, table: pd.DataFrame) -> pd.DataFrame:
    """M4's estimate after the weekend's last session before the race, per event and
    team, for every season: m4_team_delta and m4_field_ratio. Each season's blend is
    fitted on earlier seasons only (plain history and practice for the first ones)."""
    snap = field_inputs(curated, build(curated, table))
    seasons = sorted(snap["season"].unique())
    team, _ = walk_forward(snap, seasons, fallback=True)
    field = field_walk_forward(snap, seasons)
    last = team.sort_values("step").groupby(["event", "team"]).tail(1)
    last = last.merge(field, on=["event", "step"], how="left")
    out = last[["event", "team", "predicted", "field_predicted"]]
    return out.rename(columns={"predicted": "m4_team_delta", "field_predicted": "m4_field_ratio"})


def add_to_laps(laps: pd.DataFrame, curated: str | Path) -> pd.DataFrame:
    """laps with M4's pre-race estimates (LAP_FEATURES) joined on by event and team."""
    est = estimates(curated, laps)
    laps = laps.drop(columns=[c for c in LAP_FEATURES if c in laps])
    return laps.merge(est, on=["event", "team"], how="left")


def build(curated: str | Path, table: pd.DataFrame) -> pd.DataFrame:
    """Every snapshot of every weekend, with history, the evidence so far and what the
    race showed."""
    curated = Path(curated)
    races = form(race_pace(table))
    sessions = pd.read_parquet(curated / "sessions")
    snap = snapshots(evidence(curated), sessions)
    snap = snap.merge(races, on=["event", "team"], how="inner")
    ref = table.groupby("event")["reference_ms"].median().rename("reference_ms")
    snap = snap.merge(ref.reset_index(), on="event", how="left")
    snap["field_now"] = snap["field_longrun_ms"] / snap["reference_ms"]
    return snap


def history_share(weights: pd.DataFrame) -> pd.DataFrame:
    """How much of the estimate is history at each snapshot: with every piece of
    evidence present, the estimate is (w0 - sum w_i) * form + sum w_i * evidence_i, so
    history's share is 1 - sum of the evidence weights."""
    w = weights.copy()
    w["history_share"] = 1 - w[list(FEATURES[1:])].sum(axis=1)
    return w
