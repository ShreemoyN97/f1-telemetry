"""M7, the race strategy simulator: which stop plan is fastest, and when to pit.

A dry race is laid out lap by lap from numbers known before it starts:

    lap time = fuel * lap + offset[compound] + wear[compound] * tyre age   (+ pit loss)

- fuel, wear and offsets from M5 (tyres.py): the predicted wear per compound, the
  typical fuel gain, and each compound's offset the last time at this layout (else its
  usual offset);
- pit loss: the time an in-lap and out-lap cost against two racing laps, the median at
  this layout's earlier races (else every track's);
- the longest stint each compound has run at this layout (else anywhere), so a plan
  cannot ask a soft to last 50 laps;
- the rules: at least two dry compounds in a dry race.

Every one-stop and two-stop plan is timed; the best of each, and the window of stop
laps within WINDOW_S of the best, come back. Safety cars are not simulated: each
track's safety-car rate is reported beside the plan, for the strategist to weigh.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace, tyres

GREEN = "1"
WINDOW_S = 1.0  # stop laps whose race time is within this of the best form the window
MAX_STINT_QUANTILE = 0.95
# Wear grows with tyre age: each lap's wear is wear * (1 + AGE_GROWTH * (age - 1)). Race
# fits see straight-line wear because teams stop before the tyres fall away.
AGE_GROWTH = 0.0
# A safety car makes a stop cheaper: the expected pit loss is cut by this share of the
# loss times the track's safety-car rate.
SC_DISCOUNT = 0.0
MIN_STINT = 5
TYRES = ("SOFT", "MEDIUM", "HARD")


# --- inputs measured on past races ------------------------------------------------


def pit_loss(curated: str | Path) -> pd.DataFrame:
    """Per race: the median time a stop cost (s): in-lap plus out-lap against twice the
    driver's median green lap of the race. Stops under yellow or safety car are left
    out: they cost less."""
    laps = pace._read(Path(curated), "laps", session_type="race")
    laps = laps[laps["lap_time_ms"].notna()].sort_values(["session_id", "driver", "lap_number"])
    green = laps[laps["track_status"] == GREEN]
    median = green.groupby(["session_id", "driver"])["lap_time_ms"].median().rename("median_ms")
    laps = laps.join(median, on=["session_id", "driver"])
    nxt = laps.groupby(["session_id", "driver"]).shift(-1)
    stop = laps["pit_in_ms"].notna() & nxt["pit_out_ms"].notna()
    both_green = (laps["track_status"] == GREEN) & (nxt["track_status"] == GREEN)
    loss = laps["lap_time_ms"] + nxt["lap_time_ms"] - 2 * laps["median_ms"]
    d = laps.assign(loss_s=loss / 1000)[stop & both_green]
    d = d[d["loss_s"].between(5, 60)]
    out = d.groupby("session_id")["loss_s"].agg(["median", "size"]).reset_index()
    out["event"] = out["session_id"].str.rsplit("-", n=1).str[0]
    return out.rename(columns={"median": "pit_loss_s", "size": "stops"})[
        ["event", "pit_loss_s", "stops"]
    ]


def stints(curated: str | Path, table: pd.DataFrame) -> pd.DataFrame:
    """Every dry race stint: event, driver, compound (by its place in the weekend), laps,
    first lap, and the driver's number of stops in the race."""
    s = pace._read(Path(curated), "stints", session_type="race")
    s["event"] = s["session_id"].str.rsplit("-", n=1).str[0]
    names = table[["event", "compound", "compound_rank"]].dropna().drop_duplicates()
    names = names[names["compound_rank"].isin(tyres.COMPOUNDS)]
    s = s.merge(names, on=["event", "compound"], how="inner")
    s["tyre"] = s["compound_rank"].map(tyres.COMPOUNDS)
    s["stops"] = s.groupby(["event", "driver"])["stint"].transform("max") - 1
    return s[["event", "driver", "stint", "tyre", "laps", "first_lap", "stops"]]


def safety_car_rate(curated: str | Path) -> pd.DataFrame:
    """Per race: whether a safety car came out (1) or not (0)."""
    rc = pace._read(Path(curated), "race_control", session_type="race")
    rc["event"] = rc["session_id"].str.rsplit("-", n=1).str[0]
    msg = rc["message"].astype(str).str.upper()
    sc = rc.assign(sc=msg.str.contains("SAFETY CAR DEPLOYED") & ~msg.str.contains("VIRTUAL"))
    return sc.groupby("event")["sc"].max().astype(float).rename("safety_car").reset_index()


# --- the simulator ----------------------------------------------------------------


def race_time(plan: tuple, stops: tuple, laps: int, p: dict) -> float:
    """Race time (s, against a constant base lap) of a plan: compounds in order, the
    laps they stop on. Lap 1 is left out (the start is the same for every plan)."""
    bounds = [1, *stops, laps]
    total = 0.0
    for tyre, (a, b) in zip(plan, itertools.pairwise(bounds), strict=True):
        n = b - a
        if n < MIN_STINT or n > p["max_stint"][tyre]:
            return np.inf
        age = np.arange(1, n + 1)
        lap = np.arange(a + 1, b + 1)
        worn = p["wear"][tyre] * age * (1 + AGE_GROWTH * (age - 1))
        total += (p["fuel"] * lap + p["offset"][tyre] + worn).sum()
    loss = p["pit_loss"] * (1 - SC_DISCOUNT * p.get("safety_car_rate", 0.0))
    return total + loss * len(stops)


def best_plans(laps: int, p: dict) -> pd.DataFrame:
    """The fastest one-stop and two-stop plan for every compound order that uses at
    least two compounds, with its race time, stop laps and stop window."""
    rows = []
    for n_stops in (1, 2):
        for plan in itertools.product(TYRES, repeat=n_stops + 1):
            if len(set(plan)) < 2:
                continue
            best, best_stops, times = np.inf, None, {}
            for stops in itertools.combinations(
                range(MIN_STINT + 1, laps - MIN_STINT + 1), n_stops
            ):
                t = race_time(plan, stops, laps, p)
                times[stops] = t
                if t < best:
                    best, best_stops = t, stops
            if best_stops is None:
                continue
            window = [s for s, t in times.items() if t <= best + WINDOW_S]
            rows.append(
                {"stops": n_stops, "plan": "-".join(plan), "time_s": best,
                 "stop_laps": best_stops,
                 "window": tuple((min(w[i] for w in window), max(w[i] for w in window))
                                 for i in range(n_stops))}
            )  # fmt: skip
    out = pd.DataFrame(rows).sort_values("time_s").reset_index(drop=True)
    out["gap_s"] = out["time_s"] - out["time_s"].iloc[0]
    return out


# --- inputs for a race, from what was known before it -----------------------------


def inputs(
    event: str,
    layout: str,
    wear: dict,
    history: dict,
    safety_car_rate: float = 0.0,
) -> dict:
    """The simulator's numbers for one race, from M5's predicted wear and the history
    of earlier races (as built by prior_tables)."""
    offsets = history["offset"].get(layout) or history["offset_all"]
    return {
        "fuel": tyres.FUEL_TYPICAL,
        "wear": {t: wear.get(t, history["wear_all"][t]) for t in TYRES},
        "offset": {t: offsets.get(t, history["offset_all"][t]) for t in TYRES},
        "pit_loss": history["pit_loss"].get(layout, history["pit_loss_all"]),
        "safety_car_rate": safety_car_rate,
        "max_stint": {
            t: history["max_stint"].get((layout, t), history["max_stint_all"][t]) for t in TYRES
        },
    }


def prior_tables(
    before: pd.DataFrame, ev: pd.DataFrame, pits: pd.DataFrame, st: pd.DataFrame
) -> dict:
    """What earlier races say, per layout and overall: compound offsets, pit loss and
    the longest stints. before: the events (with layout_id) that count as history."""
    known = set(before["event"])
    e = ev[ev["event"].isin(known)]
    offset = {
        lay: g.groupby("tyre")["offset"].median().to_dict()
        for lay, g in e.sort_values(["season", "round"]).groupby("layout_id")
    }
    offset_all = e.groupby("tyre")["offset"].median().reindex(list(TYRES)).fillna(0).to_dict()
    wear_all = e.groupby("tyre")["wear"].median().reindex(list(TYRES)).fillna(0.05).to_dict()
    p = pits[pits["event"].isin(known)].merge(before[["event", "layout_id"]], on="event")
    s = st[st["event"].isin(known)].merge(before[["event", "layout_id"]], on="event")
    q = lambda g: float(g.quantile(MAX_STINT_QUANTILE))  # noqa: E731
    return {
        "offset": offset,
        "offset_all": offset_all,
        "wear_all": wear_all,
        "pit_loss": p.groupby("layout_id")["pit_loss_s"].median().to_dict(),
        "pit_loss_all": float(p["pit_loss_s"].median()) if len(p) else 22.0,
        "max_stint": s.groupby(["layout_id", "tyre"])["laps"].apply(q).to_dict(),
        "max_stint_all": s.groupby("tyre")["laps"]
        .apply(q)
        .reindex(list(TYRES))
        .fillna(30)
        .to_dict(),
    }
