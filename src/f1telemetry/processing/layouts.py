"""Circuits and layout versions, measured from the curated zone.

History is keyed on the layout version, not the circuit, because a changed layout makes
old lap times incomparable. Ergast names each race's circuit but not its layout (it
lists the 2020 Sakhir GP on Bahrain's outer loop as plain "bahrain"), so layouts are
measured from the data:

1. For each event, take the fastest accurate laps of its qualifying session (falling
   back to other sessions), and measure the lap length by integrating speed over the
   lap, and the track's shape from the position trace.
2. Compare the event with every layout already seen at that circuit. It matches one if
   its lap length is within LENGTH_TOLERANCE_M and its shape within SHAPE_TOLERANCE_M;
   otherwise it starts a new layout version. Matching against every earlier version
   means a track that goes back to an old layout gets the old version again.

Lap lengths follow the racing line, so they come out about 0.5% under the official
figures, but they agree year to year within about 20 m. Same-layout shapes agree within
about 7 m once aligned (median under 1 m); a removed chicane moves the line by 35 m or
more. Position traces have gaps, so a trace is split at each gap rather than joined by a
straight line, and shapes are compared on all reference laps together.

Writes four unpartitioned tables under the curated zone: circuits, layouts,
layout_outlines (a point every 10 m along the most complete reference lap, for track
maps) and event_layouts (season and round
to circuit and layout, with each event's own measurements).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from f1telemetry.processing.curate import SESSION_TYPES, session_id

log = logging.getLogger("f1t.layouts")

LENGTH_TOLERANCE_M = 50.0
# Same-layout events differ by up to about 7 m (drivers take different lines through wide
# corners); cutting a chicane moves the line by 35 m or more.
SHAPE_TOLERANCE_M = 20.0
REFERENCE_LAPS = 5  # fastest laps, one per driver, measured per event
OUTLINE_STEP_M = 10.0
# Consecutive position samples further apart than this mean samples are missing: the
# trace is split there instead of drawing a straight line across the gap.
GAP_M = 60.0
# Sessions tried in order for an event's measurement: qualifying laps are the cleanest.
MEASURE_ORDER = ("Q", "SQ", "R", "S", "FP3", "FP2", "FP1")

# Circuit types by Ergast circuitId, maintained by hand: Ergast does not say. Street
# circuits run on public roads between walls; semi-street ones are temporary tracks in a
# park or around a stadium, with more run-off. Every other circuit is "permanent".
STREET_CIRCUITS = {"baku", "jeddah", "madring", "marina_bay", "monaco", "vegas"}
SEMI_STREET_CIRCUITS = {"albert_park", "miami", "sochi", "villeneuve"}


def circuit_type(circuit_id: str) -> str:
    if circuit_id in STREET_CIRCUITS:
        return "street"
    return "semi_street" if circuit_id in SEMI_STREET_CIRCUITS else "permanent"


ERGAST_RACES = "_ergast_races.json"


# --- Ergast circuits ----------------------------------------------------------------------


def ergast_races(season: int, raw: str | Path, get: Callable[..., dict] | None = None) -> list:
    """Each race of a season with its circuit, from Ergast. Saved in the raw zone the first
    time, so later rebuilds need no network."""
    path = Path(raw) / f"season={season}" / ERGAST_RACES
    if path.exists():
        return json.loads(path.read_text())
    from f1telemetry.ingestion import ergast

    data = (get or ergast._get)(f"{season}.json", limit=100)
    races = [
        {"round": int(r["round"]), "race": r["raceName"], **r["Circuit"]}
        for r in data["RaceTable"]["Races"]
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(races, indent=2))
    return races


def circuits_frame(races: list[dict]) -> pd.DataFrame:
    rows = {}
    for r in races:
        loc = r["Location"]
        rows[r["circuitId"]] = {
            "circuit_id": r["circuitId"],
            "name": r["circuitName"],
            "locality": loc.get("locality"),
            "country": loc.get("country"),
            "lat": float(loc["lat"]),
            "lon": float(loc["long"]),
            "circuit_type": circuit_type(r["circuitId"]),
        }
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["circuit_id"]))


# --- measuring one event ------------------------------------------------------------------


@dataclass
class Measurement:
    session_id: str
    length_m: float
    lap_time_ms: int
    full_throttle_pct: float
    braking_zones: int
    top_speed_kph: float
    # Points every metre along the reference laps' traces, all laps together, for
    # comparing shapes; a gap in one lap's position data is covered by the others.
    outline: np.ndarray = field(repr=False)
    # The most complete single lap, as continuous pieces, for drawing the track.
    track_map: list[np.ndarray] = field(repr=False, default_factory=list)

    @property
    def avg_speed_kph(self) -> float:
        return self.length_m / (self.lap_time_ms / 1000) * 3.6


def densify(points: np.ndarray, step: float = 1.0) -> np.ndarray:
    """Resample a path at an even spacing, so sparse samples on straights do not look
    like gaps in the track."""
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    at = np.arange(0, along[-1], step)
    return np.c_[np.interp(at, along, points[:, 0]), np.interp(at, along, points[:, 1])]


def trace_pieces(points: np.ndarray, gap_m: float = GAP_M) -> list[np.ndarray]:
    """Split a position trace where samples are missing and densify each piece."""
    steps = np.hypot(*np.diff(points, axis=0).T)
    cuts = np.flatnonzero(steps > gap_m) + 1
    return [densify(p) for p in np.split(points, cuts) if len(p) >= 2]


def lap_length_m(times_ms: np.ndarray, speeds_kph: np.ndarray, start_ms: int, end_ms: int):
    """Distance covered in a lap: speed integrated over time, extended to the lap's ends."""
    t, v = times_ms / 1000, speeds_kph / 3.6
    inside = np.trapezoid(v, t)
    return inside + v[0] * (t[0] - start_ms / 1000) + v[-1] * (end_ms / 1000 - t[-1])


def braking_zones(times_ms: np.ndarray, brake: np.ndarray, merge_ms: int = 1000) -> int:
    """Count separate braking events in a lap; brake releases shorter than merge_ms are
    treated as one zone."""
    starts = np.flatnonzero(brake[1:] & ~brake[:-1]) + 1
    if brake[0]:
        starts = np.r_[0, starts]
    ends = np.flatnonzero(~brake[1:] & brake[:-1]) + 1
    zones, last_end = 0, None
    for s in starts:
        if last_end is None or times_ms[s] - last_end > merge_ms:
            zones += 1
        later = ends[ends > s]
        last_end = times_ms[later[0]] if len(later) else times_ms[-1]
    return zones


def _read(curated: Path, table: str, season: int, code: str, sid: str) -> pd.DataFrame | None:
    kind = SESSION_TYPES.get(code, code.lower())
    path = curated / table / f"season={season}" / f"session_type={kind}" / f"{sid}.parquet"
    return pd.read_parquet(path) if path.exists() else None


def measure_session(curated: Path, season: int, rnd: int, code: str) -> Measurement | None:
    sid = session_id({"season": season, "round": rnd, "code": code})
    laps = _read(curated, "laps", season, code, sid)
    car = _read(curated, "car_samples", season, code, sid)
    pos = _read(curated, "track_positions", season, code, sid)
    if laps is None or car is None or pos is None or "f1" not in set(laps["source"]):
        return None
    good = laps[
        laps["lap_time_ms"].notna()
        & laps["is_accurate"].fillna(False).astype(bool)
        & ~laps["deleted"].fillna(False).astype(bool)
        & laps["lap_start_ms"].notna()
    ]
    best = good.sort_values("lap_time_ms").drop_duplicates("driver_number").head(REFERENCE_LAPS)
    lengths, throttle, zones, top, traces = [], [], [], [], []
    for lap in best.itertuples():
        window = (car["driver_number"] == lap.driver_number) & car["session_time_ms"].between(
            lap.lap_start_ms, lap.lap_end_ms
        )
        c = car[window & car["speed_kph"].notna()].sort_values("session_time_ms")
        if len(c) < 50:
            continue
        t = c["session_time_ms"].to_numpy(dtype="float64")
        lengths.append(
            lap_length_m(t, c["speed_kph"].to_numpy("float64"), lap.lap_start_ms, lap.lap_end_ms)
        )
        throttle.append(float((c["throttle_pct"].fillna(0) >= 98).mean() * 100))
        zones.append(braking_zones(t, c["brake"].fillna(False).to_numpy(bool)))
        top.append(float(c["speed_kph"].max()))
        p = pos[
            (pos["driver_number"] == lap.driver_number)
            & pos["session_time_ms"].between(lap.lap_start_ms, lap.lap_end_ms)
            & (pos["status"] == "OnTrack")
            & ~((pos["x"] == 0) & (pos["y"] == 0))
        ].sort_values("session_time_ms")
        if len(p) >= 50:
            pieces = trace_pieces(p[["x", "y"]].to_numpy("float64") / 10)  # decimetres to m
            if pieces:
                traces.append(pieces)
    if not lengths or not traces:
        return None
    most_complete = max(traces, key=lambda pieces: sum(len(piece) for piece in pieces))
    return Measurement(
        session_id=sid,
        length_m=float(np.median(lengths)),
        lap_time_ms=int(best["lap_time_ms"].min()),
        full_throttle_pct=float(np.median(throttle)),
        braking_zones=int(np.median(zones)),
        top_speed_kph=float(np.median(top)),
        outline=np.concatenate([piece for pieces in traces for piece in pieces]),
        track_map=most_complete,
    )


def measure_event(curated: Path, season: int, rnd: int, codes: set[str]) -> Measurement | None:
    for code in MEASURE_ORDER:
        if code in codes and (m := measure_session(curated, season, rnd, code)):
            return m
    return None


# --- comparing layouts --------------------------------------------------------------------


def shape_difference_m(a: np.ndarray, b: np.ndarray, iterations: int = 10) -> float:
    """How far apart two track outlines are, in metres (99th percentile of the distance
    from each point to the other outline), after shifting b onto a."""
    from scipy.spatial import cKDTree

    tree = cKDTree(a)
    b = b + (a.mean(0) - b.mean(0))
    for _ in range(iterations):
        _, nearest = tree.query(b)
        b = b + (a[nearest] - b).mean(0)
    there = tree.query(b)[0]
    back = cKDTree(b).query(a)[0]
    return float(np.percentile(np.r_[there, back], 99))


@dataclass
class Layout:
    layout_id: str
    circuit_id: str
    version: int
    reference: Measurement
    seasons: set[int] = field(default_factory=set)
    events: list[Measurement] = field(default_factory=list)


def assign_layout(layouts: list[Layout], circuit_id: str, m: Measurement):
    """Find the circuit's layout this measurement matches, or start a new version.
    Returns the layout and the shape difference to it (0 for a new layout)."""
    own = [lay for lay in layouts if lay.circuit_id == circuit_id]
    for lay in own:
        if abs(lay.reference.length_m - m.length_m) > LENGTH_TOLERANCE_M:
            continue
        shape = shape_difference_m(lay.reference.outline, m.outline)
        if shape <= SHAPE_TOLERANCE_M:
            return lay, shape
    version = len(own) + 1
    layout = Layout(f"{circuit_id}-{version}", circuit_id, version, m)
    layouts.append(layout)
    return layout, 0.0


# --- building the tables ------------------------------------------------------------------


def build_layouts(raw: str | Path, curated: str | Path, seasons: list[int] | None = None):
    """Measure every event in the curated zone and write circuits, layouts,
    layout_outlines and event_layouts. Returns the four frames."""
    raw, curated = Path(raw), Path(curated)
    if seasons is None:
        seasons = sorted(int(p.name.removeprefix("season=")) for p in raw.glob("season=*"))

    all_races, events = [], []
    for season in seasons:
        races = {r["round"]: r for r in ergast_races(season, raw)}
        all_races += races.values()
        sessions: dict[int, dict] = {}
        for marker in (raw / f"season={season}").glob("event=*/session=*/_session.json"):
            rec = json.loads(marker.read_text())
            event = sessions.setdefault(rec["round"], {"event": rec["event"], "codes": set()})
            event["codes"].add(rec["code"])
        for rnd in sorted(sessions):
            circuit = races.get(rnd, {}).get("circuitId")
            events.append((season, rnd, sessions[rnd]["event"], circuit, sessions[rnd]["codes"]))

    layouts: list[Layout] = []
    rows = []
    for season, rnd, event, circuit, codes in events:
        m = measure_event(curated, season, rnd, codes) if circuit else None
        row = {"season": season, "round": rnd, "event": event, "circuit_id": circuit}
        if m is None:
            log.warning("%s round %s %s: not measured", season, rnd, event)
            rows.append(row)
            continue
        layout, shape = assign_layout(layouts, circuit, m)
        layout.seasons.add(season)
        layout.events.append(m)
        rows.append(
            {
                **row,
                "layout_id": layout.layout_id,
                "measured_session_id": m.session_id,
                "length_m": m.length_m,
                "shape_difference_m": shape,
                "best_lap_ms": m.lap_time_ms,
                # This event's own figures, so a model can use only what was known by
                # then (pace.py takes medians over a layout's events up to each race).
                "full_throttle_pct": m.full_throttle_pct,
                "braking_zones": m.braking_zones,
                "top_speed_kph": m.top_speed_kph,
                "avg_speed_kph": m.avg_speed_kph,
            }
        )
    # Unmeasured events get their circuit's layout when the circuit has only one.
    only = {}
    for lay in layouts:
        only[lay.circuit_id] = None if lay.circuit_id in only else lay.layout_id
    for row in rows:
        if "layout_id" not in row and only.get(row["circuit_id"]):
            row["layout_id"] = only[row["circuit_id"]]
            row["layout_inferred"] = True

    event_layouts = pd.DataFrame(rows)
    for column in ("layout_id", "measured_session_id"):
        if column not in event_layouts:
            event_layouts[column] = None
    event_layouts["layout_inferred"] = (
        event_layouts.get("layout_inferred", pd.Series(dtype="boolean"))
        .astype("boolean")
        .fillna(False)
    )

    layouts_frame = pd.DataFrame(
        [
            {
                "layout_id": lay.layout_id,
                "circuit_id": lay.circuit_id,
                "version": lay.version,
                "first_season": min(lay.seasons),
                "last_season": max(lay.seasons),
                "seasons": ",".join(str(s) for s in sorted(lay.seasons)),
                "events": len(lay.events),
                # Medians over every event on this layout; the reference event is the first.
                # For describing the track only: models use pace.track_as_of instead.
                "length_m": float(np.median([m.length_m for m in lay.events])),
                "full_throttle_pct": float(np.median([m.full_throttle_pct for m in lay.events])),
                "braking_zones": int(np.median([m.braking_zones for m in lay.events])),
                "top_speed_kph": float(np.median([m.top_speed_kph for m in lay.events])),
                "avg_speed_kph": float(np.median([m.avg_speed_kph for m in lay.events])),
                "reference_session_id": lay.reference.session_id,
            }
            for lay in layouts
        ]
    )
    outlines = pd.DataFrame(
        [
            {
                "layout_id": lay.layout_id,
                "piece": piece_no,  # a new piece where the position data has a gap
                "point": i,
                "x_m": float(x),
                "y_m": float(y),
            }
            for lay in layouts
            for piece_no, piece in enumerate(lay.reference.track_map)
            for i, (x, y) in enumerate(piece[:: int(OUTLINE_STEP_M)])
        ]
    )
    circuits = circuits_frame(all_races)

    frames = {
        "circuits": circuits,
        "layouts": layouts_frame,
        "layout_outlines": outlines,
        "event_layouts": event_layouts,
    }
    for name, frame in frames.items():
        path = curated / name / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path)
    return frames
