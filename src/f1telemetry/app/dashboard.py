"""Data for the race dashboard: a past race made ready to stream, and each weekend's
model outputs gathered in one place.

`prepare(event)` writes output/dashboard/replay/<event>.json: the drivers, the track
drawn from a clean lap of the cars' own positions, every car's position twice a second
from lights out to the flag, and every lap as it ends: time, position, tyre, the lap
model's prediction and repeating the last lap, the lap's condition, and race control's
flags. The dashboard server streams it as if live (apps/dashboard.py).

`weekend(event)` gathers the track prior (M1), run plan (M3), qualifying (M6), strategy
backtest (M7) and debrief (M9) for the event, where they exist.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace

CURATED = Path("data/curated")
OUT = Path("output/dashboard/replay")
HZ = 2  # positions a second in the stream
# Lap predictions, best first: step 13 by sector, then step 13 by lap (walk-forward). 2026
# rounds 4-6 come from the feedback loop and rounds 7-23 from the one-time holdout run.
PREDICTIONS = (
    "output/aws_models/{period}/hgb13/output/predictions.parquet",
    "output/aws_models/{period}/hgb13_lap/output/predictions.parquet",
    "output/feedback/{event_r}/in13/output/predictions.parquet",
    "output/holdout_2026/in13/output/predictions.parquet",
)


def _period(season: int) -> str:
    if season >= 2026:
        return "2026"
    start = season - (season % 2)
    return f"{start}-{str(start + 1)[2:]}"


def predictions(event: str) -> pd.DataFrame:
    season = int(event[:4])
    for pattern in PREDICTIONS:
        event_r = f"{event[:4]}-r{event[5:]}"
        path = Path(pattern.format(period=_period(season), event_r=event_r))
        if path.exists():
            p = pd.read_parquet(path)
            p = p[p["event"] == event]
            if len(p):
                return p[
                    ["driver", "lap_number", "model_ms", "last_lap_ms", "lap_condition", "clean"]
                ]
    return pd.DataFrame(
        columns=["driver", "lap_number", "model_ms", "last_lap_ms", "lap_condition", "clean"]
    )


def _read(table: str, season: int, session: str) -> pd.DataFrame:
    return pd.read_parquet(
        CURATED / table / f"season={season}" / "session_type=race",
        filters=[("session_id", "==", session)],
    )


def prepare(event: str) -> Path:
    season = int(event[:4])
    session = f"{event}-R"
    sessions = pace._read(CURATED, "sessions", session_type="race")
    name = sessions.loc[sessions["session_id"] == session, "event"].iloc[0]
    laps = _read("laps", season, session)
    drivers = _read("drivers", season, session)
    pos = _read("track_positions", season, session)
    rc = _read("race_control", season, session)
    pos = pos[(pos["x"] != 0) | (pos["y"] != 0)]

    start = int(laps["lap_start_ms"].min())
    end = int(laps["lap_end_ms"].max())
    times = np.arange(start, end + 1, 1000 // HZ)
    cars = {}
    for num, g in pos.groupby("driver_number"):
        g = g.sort_values("session_time_ms")
        t = g["session_time_ms"].to_numpy(float)
        x = np.interp(times, t, g["x"].to_numpy(float), left=np.nan, right=np.nan)
        y = np.interp(times, t, g["y"].to_numpy(float), left=np.nan, right=np.nan)
        # a car that stopped (retired) is left where it stopped: no position after its last
        last = laps.loc[laps["driver_number"] == num, "lap_end_ms"].max()
        gone = times > (last + 60_000 if pd.notna(last) else end)
        x[gone], y[gone] = np.nan, np.nan
        cars[str(num)] = {
            "x": [None if np.isnan(v) else int(v) for v in x],
            "y": [None if np.isnan(v) else int(v) for v in y],
        }

    # the track: the winner's fastest green lap, drawn from its positions
    winner = drivers.sort_values("position").iloc[0]
    wl = laps[(laps["driver_number"] == winner["driver_number"]) & (laps["track_status"] == "1")]
    best = wl.sort_values("lap_time_ms").iloc[0]
    w = pos[(pos["driver_number"] == winner["driver_number"])
            & pos["session_time_ms"].between(best["lap_start_ms"], best["lap_end_ms"])]  # fmt: skip
    outline = w.sort_values("session_time_ms")[["x", "y"]].astype(int).to_numpy().tolist()

    pred = predictions(event)
    lp = laps.merge(pred, on=["driver", "lap_number"], how="left")
    lp = lp.dropna(subset=["lap_end_ms"]).sort_values("lap_end_ms")
    lap_rows = [
        {
            "t": int(r.lap_end_ms - start),
            "num": str(r.driver_number),
            "lap": int(r.lap_number),
            "time_ms": None if pd.isna(r.lap_time_ms) else int(r.lap_time_ms),
            "pred_ms": None if pd.isna(r.model_ms) else int(r.model_ms),
            "last_ms": None if pd.isna(r.last_lap_ms) else int(r.last_lap_ms),
            "pos": None if pd.isna(r.position) else int(r.position),
            "tyre": r.compound if isinstance(r.compound, str) else None,
            "age": None if pd.isna(r.tyre_life_laps) else int(r.tyre_life_laps),
            "pit": bool(pd.notna(r.pit_in_ms)),
            "cond": r.lap_condition if isinstance(r.lap_condition, str) else None,
            "clean": bool(r.clean) if pd.notna(r.clean) else False,
        }
        for r in lp.itertuples()
    ]
    flags = rc[rc["category"].isin(["Flag", "SafetyCar"])].copy()
    flags["t"] = (
        pd.to_datetime(flags["utc"]) - laps["lap_start_utc"].min()
    ).dt.total_seconds() * 1000
    flags = [
        {"t": int(r.t), "msg": r.message}
        for r in flags.itertuples()
        if pd.notna(r.t) and 0 <= r.t <= end - start
    ]
    d = drivers[
        ["driver_number", "driver", "full_name", "team", "team_colour", "grid_position", "position"]
    ]
    out = {
        "event": event,
        "name": f"{season} {name}",
        "hz": HZ,
        "duration_ms": end - start,
        "laps": int(laps["lap_number"].max()),
        "outline": outline,
        "drivers": [
            {
                "num": str(r.driver_number),
                "code": r.driver,
                "name": r.full_name,
                "team": r.team,
                "colour": r.team_colour if isinstance(r.team_colour, str) else "#888888",
                "grid": None if pd.isna(r.grid_position) else int(r.grid_position),
                "finish": None if pd.isna(r.position) else int(r.position),
            }
            for r in d.itertuples()
        ],  # fmt: skip
        "cars": cars,
        "lap_events": lap_rows,
        "flags": flags,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{event}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    return path


def _json(path: str | Path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def weekend(event: str) -> dict:
    """What the models said about this weekend, where they have run."""
    season, rnd = int(event[:4]), int(event[5:])
    out = {"event": event, "prior": _json(f"output/prior/{event}.json"),
           "planner": _json(f"output/planner/{event}.json")}  # fmt: skip
    q = Path("output/qualifying/predictions.parquet")
    if q.exists():
        p = pd.read_parquet(q)
        p = p[p["event"] == event].sort_values("predicted")
        out["qualifying"] = [
            {"team": r.team, "predicted_pct": round(100 * r.predicted, 3),
             "actual_pct": None if pd.isna(r.gap) else round(100 * r.gap, 3)}
            for r in p.itertuples()
        ]  # fmt: skip
    s = Path("output/strategy/backtest.parquet")
    if s.exists():
        b = pd.read_parquet(s)
        b = b[b["event"] == event]
        if len(b):
            r = b.iloc[0]
            out["strategy"] = {
                "best_plan": r["best_plan"], "best_stops": int(r["best_stops"]),
                "front_stops": int(r["front_stops"]),
                "one_stop_lap": None if pd.isna(r["one_stop_lap"]) else int(r["one_stop_lap"]),
                "front_one_stop_median": None if pd.isna(r["front_one_stop_median"])
                else float(r["front_one_stop_median"]),
                "pit_loss_s": round(float(r["pit_loss_s"]), 1),
            }  # fmt: skip
        if len(b):
            out["strategy"] |= {
                "window": None if pd.isna(r["window_lo"])
                else [int(r["window_lo"]), int(r["window_hi"])],
                "two_stop_gap_s": _num(r["two_stop_gap_s"], 1, 1),
                "safety_car_rate": round(float(r["safety_car_rate"]), 2),
                "front_first_stop": None if pd.isna(r["front_first_stop_median"])
                else float(r["front_first_stop_median"]),
                "stops_right": None if pd.isna(r["stops_right"]) else bool(r["stops_right"]),
            }  # fmt: skip
    out |= _team_outputs(event, season, rnd)
    if season == 2026:
        d = Path(f"output/feedback/2026-r{rnd:02d}/debrief.md")
        out["debrief"] = d.read_text() if d.exists() else None
    return out


def _num(x, scale: float = 1, nd: int = 3):
    return None if x is None or pd.isna(x) else round(float(x) * scale, nd)


def _team_outputs(event: str, season: int, rnd: int) -> dict:
    """Per team, for the persona views: M4's pace after each session against the race's,
    the season so far, M2's upgrade verdict, and M5's wear per compound."""
    out: dict = {}
    w = Path("output/weekend/predictions.parquet")
    if w.exists():
        p = pd.read_parquet(w)
        this = p[p["event"] == event].sort_values("step")
        out["pace"] = {
            team: {"sessions": [[r.after, _num(r.predicted, 100)] for r in g.itertuples()],
                   "actual": _num(g["team_delta"].iloc[0], 100)}
            for team, g in this.groupby("team")
        }  # fmt: skip
        so_far = p[(p["season"] == season) & (p["round"] <= rnd)].drop_duplicates(["event", "team"])
        out["season"] = {
            team: [[int(r.round), _num(r.team_delta, 100)]
                   for r in g.sort_values("round").itertuples() if not pd.isna(r.team_delta)]
            for team, g in so_far.groupby("team")
        }  # fmt: skip
    u = Path("output/upgrades/weekends.parquet")
    if u.exists():
        g = pd.read_parquet(u)
        g = g[g["event"] == event]
        out["upgrades"] = {
            r.team: {"parts": int(r.parts), "verdict": r.verdict,
                     "areas": None if pd.isna(r.areas) else r.areas.replace("_", " ").split(","),
                     "change_pct": _num(r.race_delta_change, 100)}
            for r in g.itertuples()
        }  # fmt: skip
    t = Path("output/tyres/predictions.parquet")
    if t.exists():
        g = pd.read_parquet(t)
        g = g[g["event"] == event]
        out["tyres"] = [
            {"tyre": r.tyre, "predicted": round(float(r.predicted), 4),
             "usual": round(float(r.base_mean), 4), "measured": round(float(r.wear), 4)}
            for r in g.itertuples()
        ]  # fmt: skip
    return out


def races() -> list[dict]:
    """Races ready to stream."""
    out = []
    for p in sorted(OUT.glob("*.json")):
        with p.open() as f:
            head = f.read(400)
        name = head.split('"name":"', 1)[1].split('"', 1)[0] if '"name":"' in head else p.stem
        out.append({"event": p.stem, "name": name})
    return out
