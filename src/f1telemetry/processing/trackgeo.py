"""Each layout's track on the globe: latitude, longitude, heading and sector of every
point of the lap.

F1's position feed gives each car's x and y in decimetres, in a frame of its own for
each circuit: not facing north, and placed nowhere in particular. OpenStreetMap maps the
circuits themselves (`highway=raceway`). Fitting the one onto the other (a rotation, a
possible mirror and a shift, no stretching) puts F1's lap on the map, so the wind, which
the trackside station and the weather models give from true north, can be resolved
along each part of the track.

For each layout, from the fastest accurate lap of its reference session:
    track_geo     every point of the lap (about one each 10 m): lap distance, lat, lon,
                  heading (degrees clockwise from north, the way the cars go) and sector
    layout_fits   how well the fit holds: the median and 90th-percentile gap in metres
                  between the fitted lap and the mapped track

OpenStreetMap data (c) OpenStreetMap contributors, ODbL. Fetched answers are kept in
the raw zone (raw/geo/osm/<circuit>.json) and never committed.
"""

import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.ingestion.openf1 import USER_AGENT, _ssl_context

log = logging.getLogger(__name__)

OVERPASS = "https://overpass-api.de/api/interpreter"
SEARCH_M = 3000  # mapped raceways within this distance of the circuit's point
ROAD_SEARCH_M = 1500  # and roads, for a street circuit only partly mapped as raceway
STEP_M = 2.0  # mapped track densified to a point every STEP_M
POINT_M = 10.0  # one track_geo point every POINT_M along the lap
EARTH_M = 6_371_000.0
GOOD_FIT_M = 15.0  # a median gap above this marks the fit as doubtful
CENTRE_STEP_M = 100.0  # starting positions for the fit, across the mapped area
START_KEEP = 40  # the best starting positions refined
ANGLE_STEP = 3  # degrees between starting angles
# F1's frames match the map without mirroring wherever the fit is unambiguous (Monza,
# Bahrain, Silverstone); allowing a mirror only lets a dense street map fit wrongly.
MIRRORS = (1.0,)


# --- fetching --------------------------------------------------------------------------


PIT_NAMES = ("pit", "stands", "box")  # pit lanes, in English, French and Italian
ROADS = "motorway|trunk|primary|secondary|tertiary|unclassified|residential|service"


def fetch_raceways(
    raw: str | Path,
    circuit_id: str,
    lat: float,
    lon: float,
    roads: bool = False,
    circuit: bool = False,
) -> list[dict]:
    """The mapped raceways near a circuit (with roads: its public roads too, for street
    circuits whose racing line is only partly mapped), from the raw zone or Overpass."""
    name = f"{circuit_id}{'_roads' if roads else ''}{'_circuit' if circuit else ''}.json"
    path = Path(raw) / "geo" / "osm" / name
    if path.exists():
        return json.loads(path.read_text())
    kind = f'["highway"~"^({ROADS})$"]' if roads else '["highway"="raceway"]'
    around = SEARCH_M if not roads else ROAD_SEARCH_M
    query = f"[out:json][timeout:120];way(around:{around},{lat},{lon}){kind};out geom tags;"
    if circuit:  # the circuit as mapped on public roads: its relation and motor-sport ways
        near = f"(around:{SEARCH_M},{lat},{lon})"
        query = (
            f'[out:json][timeout:120];relation{near}["type"="circuit"]->.r;'
            f'(way(r.r);way{near}["sport"="motor"];way{near}["highway"="raceway"];);'
            "out geom tags;"
        )
    request = urllib.request.Request(
        OVERPASS,
        data=urllib.parse.urlencode({"data": query}).encode(),
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
        ways = json.load(response)["elements"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ways))
    time.sleep(2)  # Overpass is a shared service: one query at a time, gently
    return ways


# --- coordinates -----------------------------------------------------------------------


def to_local(lat, lon, lat0: float, lon0: float) -> np.ndarray:
    """Metres east and north of (lat0, lon0); exact enough over a few kilometres."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    east = np.radians(lon - lon0) * EARTH_M * np.cos(np.radians(lat0))
    north = np.radians(lat - lat0) * EARTH_M
    return np.column_stack([east, north])


def to_latlon(xy: np.ndarray, lat0: float, lon0: float) -> tuple[np.ndarray, np.ndarray]:
    lat = lat0 + np.degrees(xy[:, 1] / EARTH_M)
    lon = lon0 + np.degrees(xy[:, 0] / (EARTH_M * np.cos(np.radians(lat0))))
    return lat, lon


def mapped_track(ways: list[dict], lat0: float, lon0: float) -> np.ndarray:
    """Every mapped way but pit lanes, as points every STEP_M in local metres."""
    pieces = []
    for way in ways:
        name = (way.get("tags", {}).get("name") or "").lower()
        if any(w in name for w in PIT_NAMES) or len(way.get("geometry", [])) < 2:
            continue
        g = way["geometry"]
        xy = to_local([p["lat"] for p in g], [p["lon"] for p in g], lat0, lon0)
        for a, b in zip(xy[:-1], xy[1:], strict=False):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / STEP_M)))
            pieces.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.concatenate(pieces) if pieces else np.empty((0, 2))


def target_track(raw, circuit_id: str, lat: float, lon: float, lap_m: float):
    """What to fit the lap onto, and from what: the mapped raceways; else, when they
    come to less than the lap (a street circuit), the circuit as mapped on the roads
    (its circuit relation and motor-sport ways); else every road nearby."""
    track = mapped_track(fetch_raceways(raw, circuit_id, lat, lon), lat, lon)
    if len(track) * STEP_M >= lap_m:
        return track, "raceway"
    mapped = mapped_track(fetch_raceways(raw, circuit_id, lat, lon, circuit=True), lat, lon)
    if len(mapped) * STEP_M >= lap_m:
        return mapped, "circuit route"
    roads = mapped_track(fetch_raceways(raw, circuit_id, lat, lon, roads=True), lat, lon)
    return (np.concatenate([track, roads]) if len(track) else roads), "raceway and roads"


# --- fitting ---------------------------------------------------------------------------


def _rigid(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and shift that best move src onto dst (paired points)."""
    sc, dc = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - sc).T @ (dst - dc))
    r = (u @ vt).T
    if np.linalg.det(r) < 0:  # a reflection: keep it a rotation
        vt[-1] *= -1
        r = (u @ vt).T
    return r, dc - sc @ r.T


def _refine(src, tree, track_xy, r_total, t_total, iterations):
    for _ in range(iterations):
        gaps, nearest = tree.query(src)
        keep = gaps <= np.percentile(gaps, 90)  # ignore the worst-matched points
        r, t = _rigid(src[keep], track_xy[nearest[keep]])
        src = src @ r.T + t
        r_total, t_total = r @ r_total, t_total @ r.T + t
    return src, r_total, t_total


def fit(lap_xy: np.ndarray, track_xy: np.ndarray, iterations: int = 40) -> dict:
    """Place lap_xy (F1's frame, metres) onto track_xy (local metres east and north).

    The mapped area often holds more than this layout (other circuits, old loops,
    karting tracks), so starts are tried every ANGLE_STEP degrees, mirrored or not, centred on a
    grid across the mapped area; the best few are refined by iterative closest points.
    Returns the transform and the gaps that remain."""
    from scipy.spatial import cKDTree

    tree = cKDTree(track_xy)
    lo, hi = track_xy.min(0), track_xy.max(0)
    centres = np.stack(
        np.meshgrid(
            np.arange(lo[0], hi[0] + 1, CENTRE_STEP_M), np.arange(lo[1], hi[1] + 1, CENTRE_STEP_M)
        ),
        axis=-1,
    ).reshape(-1, 2)
    sample = lap_xy[:: max(1, len(lap_xy) // 120)]
    starts = []
    for mirror in MIRRORS:
        src0 = sample * [mirror, 1.0]
        mean0 = src0.mean(0)
        for angle in np.radians(np.arange(0, 360, ANGLE_STEP)):
            c, s_ = np.cos(angle), np.sin(angle)
            rot = np.array([[c, -s_], [s_, c]])
            turned = (src0 - mean0) @ rot.T
            gaps, _ = tree.query((turned[None, :, :] + centres[:, None, :]).reshape(-1, 2))
            scores = np.median(gaps.reshape(len(centres), len(turned)), axis=1)
            for k in np.argsort(scores)[:5]:
                starts.append((float(scores[k]), mirror, rot, centres[k] - mean0 @ rot.T))
    starts.sort(key=lambda x: x[0])
    best = None
    for _, mirror, rot, shift in starts[:START_KEEP]:
        src0 = lap_xy * [mirror, 1.0]
        src, r_total, t_total = _refine(
            src0 @ rot.T + shift, tree, track_xy, rot, shift, iterations
        )
        gaps, _ = tree.query(src)
        score = float(np.median(gaps))
        if best is None or score < best["median_gap_m"]:
            best = {
                "mirror": mirror,
                "rotation": r_total,
                "shift": t_total,
                "median_gap_m": score,
                "p90_gap_m": float(np.percentile(gaps, 90)),
            }
    return best


def apply(fitted: dict, lap_xy: np.ndarray) -> np.ndarray:
    return (lap_xy * [fitted["mirror"], 1.0]) @ fitted["rotation"].T + fitted["shift"]


def headings(xy: np.ndarray) -> np.ndarray:
    """Degrees clockwise from north, from each point towards the next (the last repeats)."""
    d = np.diff(xy, axis=0)
    h = (np.degrees(np.arctan2(d[:, 0], d[:, 1])) + 360) % 360
    return np.r_[h, h[-1:]]


# --- the reference lap -----------------------------------------------------------------


def reference_lap(curated: Path, session_id: str) -> tuple[pd.DataFrame, list[float]] | None:
    """The session's fastest accurate lap as time and x, y in metres, and the times at
    which its sectors 1 and 2 ended."""
    season, code = int(session_id[:4]), session_id.rsplit("-", 1)[1]
    session_type = {"Q": "qualifying", "SQ": "sprint_qualifying", "R": "race"}.get(code)
    if session_type is None:
        return None
    part = f"season={season}/session_type={session_type}/{session_id}.parquet"
    laps_path, pos_path = curated / "laps" / part, curated / "track_positions" / part
    if not laps_path.exists() or not pos_path.exists():
        return None
    laps = pd.read_parquet(laps_path)
    good = laps[
        laps["lap_time_ms"].notna()
        & laps["sector1_ms"].notna()
        & laps["sector2_ms"].notna()
        & laps["is_accurate"].fillna(False).astype(bool)
        & ~laps["deleted"].fillna(False).astype(bool)
    ].sort_values("lap_time_ms")
    pos = pd.read_parquet(pos_path)
    for lap in good.head(5).itertuples():
        p = pos[
            (pos["driver_number"] == lap.driver_number)
            & pos["session_time_ms"].between(lap.lap_start_ms, lap.lap_end_ms)
            & (pos["status"] == "OnTrack")
            & ~((pos["x"] == 0) & (pos["y"] == 0))
        ].sort_values("session_time_ms")
        if len(p) < 100:
            continue
        trace = pd.DataFrame(
            {
                "t": p["session_time_ms"].to_numpy(float),
                "x": p["x"].to_numpy(float) / 10,  # decimetres to metres
                "y": p["y"].to_numpy(float) / 10,
            }
        )
        ends = [
            lap.lap_start_ms + lap.sector1_ms,
            lap.lap_start_ms + lap.sector1_ms + lap.sector2_ms,
        ]
        return trace, ends
    return None


def _resample(trace: pd.DataFrame, ends: list[float]) -> pd.DataFrame:
    """The lap every POINT_M, with lap distance and sector."""
    xy = trace[["x", "y"]].to_numpy()
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    at = np.arange(0, dist[-1], POINT_M)
    out = pd.DataFrame(
        {
            "distance_m": at,
            "x": np.interp(at, dist, xy[:, 0]),
            "y": np.interp(at, dist, xy[:, 1]),
            "t": np.interp(at, dist, trace["t"].to_numpy()),
        }
    )
    out["sector"] = 1 + (out["t"] >= ends[0]).astype(int) + (out["t"] >= ends[1]).astype(int)
    return out


def prepare(raw: str | Path, curated: str | Path) -> list[dict]:
    """What each layout's fit needs, gathered on the laptop: its reference lap and the
    mapped track around it. Light work (reading files, asking OpenStreetMap); the fit
    itself is the heavy part, which fit_layouts does, on Fargate if wanted."""
    raw, curated = Path(raw), Path(curated)
    layouts = pd.read_parquet(curated / "layouts")
    circuits = pd.read_parquet(curated / "circuits").set_index("circuit_id")
    jobs = []
    for lay in layouts.itertuples():
        if lay.circuit_id not in circuits.index:
            continue
        c = circuits.loc[lay.circuit_id]
        found = reference_lap(curated, lay.reference_session_id)
        if found is None:
            log.warning("%s: no reference lap", lay.layout_id)
            continue
        lap = _resample(*found)
        track, fitted_on = target_track(
            raw, lay.circuit_id, c["lat"], c["lon"], lap["distance_m"].iloc[-1]
        )
        if len(track) < 100:
            log.warning("%s: not mapped in OpenStreetMap", lay.layout_id)
            continue
        jobs.append(
            {
                "layout_id": lay.layout_id,
                "circuit_id": lay.circuit_id,
                "reference_session_id": lay.reference_session_id,
                "lat0": float(c["lat"]),
                "lon0": float(c["lon"]),
                "lap": lap,
                "track": track,
                "fitted_on": fitted_on,
            }
        )
        log.info("%s: prepared (%s)", lay.layout_id, fitted_on)
    return jobs


def fit_layouts(jobs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """track_geo and layout_fits for the prepared layouts (see the module's notes)."""
    points, fits = [], []
    for job in jobs:
        lap = job["lap"]
        fitted = fit(lap[["x", "y"]].to_numpy(), job["track"])
        xy = apply(fitted, lap[["x", "y"]].to_numpy())
        lat, lon = to_latlon(xy, job["lat0"], job["lon0"])
        points.append(
            pd.DataFrame(
                {
                    "layout_id": job["layout_id"],
                    "point": np.arange(len(lap)),
                    "distance_m": lap["distance_m"].to_numpy(),
                    "sector": lap["sector"].to_numpy(),
                    "lat": lat,
                    "lon": lon,
                    "heading_deg": headings(xy),
                }
            )
        )
        fits.append(
            {
                "layout_id": job["layout_id"],
                "circuit_id": job["circuit_id"],
                "reference_session_id": job["reference_session_id"],
                "median_gap_m": fitted["median_gap_m"],
                "p90_gap_m": fitted["p90_gap_m"],
                "fitted_on": job["fitted_on"],  # on roads, a near fit is easier to get wrong
                "good_fit": fitted["median_gap_m"] <= GOOD_FIT_M,
            }
        )
        log.info("%s: median gap %.1f m", job["layout_id"], fitted["median_gap_m"])
    if not points:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(points, ignore_index=True), pd.DataFrame(fits)


def build_track_geo(raw: str | Path, curated: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """track_geo and layout_fits for every layout, all on this machine."""
    return fit_layouts(prepare(raw, curated))
