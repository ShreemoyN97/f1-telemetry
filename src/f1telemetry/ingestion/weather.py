"""A detailed weather report for every event day, beyond the one trackside station.

Sources, each kept in the raw zone and never committed:
    F1's trackside station   about one reading a minute at one point (curated weather):
                             air and track temperature, humidity, pressure, rain yes or
                             no, wind speed and direction
    Open-Meteo               15-minute weather from forecast models, re-run for past
                             days (historical forecast API), at each sector's midpoint:
                             temperature, humidity, rain in mm, cloud, sunshine (short-
                             wave radiation), wind and gusts. Weather data by
                             Open-Meteo.com (CC BY 4.0).

Model grids are 1 to 3 km in Europe and North America and about 10 km elsewhere, so the
sectors of most circuits fall in one grid cell; `grid_cell` records which, and where
they differ the report differs too. What changes around the lap even in one cell is the
wind against the car, so the lap features resolve it along each sector's track
(trackgeo.track_geo):

    weather_report   one row per event, sector and 15 minutes from the start of the
                     weekend's first session to the end of its last
    lap features     (add_lap_weather) for each lap, at its start: rain in mm and
                     cloud from the report; and from the trackside wind, the headwind
                     along the lap and along each sector, and the crosswind, in m/s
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

API = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FIFTEEN = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "rain",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
]
HOURLY = ["cloud_cover"]  # not given every 15 minutes: carried to each quarter-hour
PAUSE_S = 0.5  # Open-Meteo allows 600 calls a minute; this stays far below

SECTOR_CROSSWIND = ["crosswind_s1_ms", "crosswind_s2_ms", "crosswind_s3_ms"]  # for sectors.py
# Rain that has fallen lately, for how wet the track is (pace.py's _wet layer): a track
# stays wet after the rain stops.
RECENT_RAIN = ["rain_30min_mm", "rain_60min_mm"]
EXTRA = SECTOR_CROSSWIND + RECENT_RAIN
LAP_FEATURES = [
    "rain_mm",  # model rain in the 15 minutes around the lap, at the circuit
    "cloud_pct",
    "sun_wm2",  # shortwave radiation: what heats the track
    "headwind_ms",  # the trackside wind against the car, averaged along the lap
    "crosswind_ms",  # the wind across the car, averaged along the lap
    "headwind_s1_ms",
    "headwind_s2_ms",
    "headwind_s3_ms",
]


def sector_points(track_geo: pd.DataFrame) -> pd.DataFrame:
    """Each layout's sector midpoints: layout_id, sector, lat, lon."""
    mid = track_geo.groupby(["layout_id", "sector"])["point"].transform("median")
    middle = track_geo[track_geo["point"] == mid.round()]
    return middle.drop_duplicates(["layout_id", "sector"])[["layout_id", "sector", "lat", "lon"]]


def fetch_event(raw: str | Path, key: str, points: pd.DataFrame, start: str, end: str) -> list:
    """Open-Meteo's answer for one event's points and days, from the raw zone or the API."""
    path = Path(raw) / "geo" / "weather" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    query = {
        "latitude": ",".join(f"{v:.5f}" for v in points["lat"]),
        "longitude": ",".join(f"{v:.5f}" for v in points["lon"]),
        "start_date": start,
        "end_date": end,
        "minutely_15": ",".join(FIFTEEN),
        "hourly": ",".join(HOURLY),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
    }
    request = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(query)}", headers={"User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(request, timeout=120, context=_ssl_context()) as response:
        answer = json.load(response)
    answer = answer if isinstance(answer, list) else [answer]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(answer))
    time.sleep(PAUSE_S)
    return answer


def _frame(answer: dict) -> pd.DataFrame:
    q = pd.DataFrame(answer["minutely_15"])
    q["time_utc"] = pd.to_datetime(q.pop("time"), utc=True)
    h = pd.DataFrame(answer["hourly"])
    h["time_utc"] = pd.to_datetime(h.pop("time"), utc=True)
    q = pd.merge_asof(q.sort_values("time_utc"), h.sort_values("time_utc"), on="time_utc")
    q["grid_cell"] = f"{answer['latitude']:.4f},{answer['longitude']:.4f}"
    return q


def build_weather_report(raw: str | Path, curated: str | Path) -> pd.DataFrame:
    """weather_report for every event with a placed layout (see the module's notes)."""
    raw, curated = Path(raw), Path(curated)
    sessions = pd.read_parquet(curated / "sessions")
    sessions["start_utc"] = pd.to_datetime(sessions["start_utc"], utc=True)
    events = pd.read_parquet(curated / "event_layouts")[["season", "round", "layout_id"]]
    points = sector_points(pd.read_parquet(curated / "track_geo"))
    days = sessions.groupby(["season", "round"])["start_utc"].agg(["min", "max"]).reset_index()
    days = days.merge(events, on=["season", "round"])
    parts = []
    for ev in days.itertuples():
        pts = points[points["layout_id"] == ev.layout_id].sort_values("sector")
        if pts.empty:
            continue
        key = f"{ev.season}-{ev.round:02d}"
        start = ev.min.strftime("%Y-%m-%d")
        end = (ev.max + pd.Timedelta(hours=3)).strftime("%Y-%m-%d")
        try:
            answer = fetch_event(raw, key, pts, start, end)
        except OSError as error:
            log.warning("%s: no weather: %s", key, error)
            continue
        for sector, a in zip(pts["sector"], answer, strict=True):
            f = _frame(a)
            window = f["time_utc"].between(
                ev.min - pd.Timedelta(hours=1), ev.max + pd.Timedelta(hours=3)
            )
            parts.append(f[window].assign(season=ev.season, round=ev.round, sector=sector))
        log.info("%s: %s", key, ev.layout_id)
    report = pd.concat(parts, ignore_index=True)
    first = ["season", "round", "sector", "time_utc", "grid_cell"]
    return report[first + [c for c in report.columns if c not in first]]


def wind_along(heading_deg, wind_from_deg, speed_ms) -> tuple[np.ndarray, np.ndarray]:
    """Headwind (+ against the car) and crosswind (size only) for a car heading this way,
    with the wind blowing from wind_from_deg, as weather reports give it."""
    angle = np.radians(np.asarray(wind_from_deg, float) - np.asarray(heading_deg, float))
    return speed_ms * np.cos(angle), np.abs(speed_ms * np.sin(angle))


def wind_by_reading(station: pd.DataFrame, geo: pd.DataFrame) -> pd.DataFrame:
    """For each trackside reading of one session, the headwind along the lap and each
    sector and the crosswind, from the layout's headings (geo: one layout's track_geo)."""
    heading = geo["heading_deg"].to_numpy()
    sector = geo["sector"].to_numpy()
    speed = station["wind_speed_ms"].to_numpy(float)[:, None]
    head, cross = wind_along(
        heading[None, :], station["wind_direction_deg"].to_numpy(float)[:, None], speed
    )
    out = station[["session_id", "session_time_ms"]].copy()
    out["headwind_ms"] = head.mean(axis=1)
    out["crosswind_ms"] = cross.mean(axis=1)
    for s in (1, 2, 3):
        out[f"headwind_s{s}_ms"] = head[:, sector == s].mean(axis=1)
        out[f"crosswind_s{s}_ms"] = cross[:, sector == s].mean(axis=1)
    return out


def add_lap_weather(laps: pd.DataFrame, curated: str | Path) -> pd.DataFrame:
    """The lap table with LAP_FEATURES, each as it stood when the lap started."""
    curated = Path(curated)
    laps = laps.drop(columns=[c for c in LAP_FEATURES + EXTRA if c in laps])
    report_path, geo_path = curated / "weather_report", curated / "track_geo"
    if not report_path.exists() or not geo_path.exists():
        return laps.assign(**{c: np.nan for c in LAP_FEATURES + EXTRA})
    geo = pd.read_parquet(geo_path)
    events = pd.read_parquet(curated / "event_layouts")[["season", "round", "layout_id"]]
    events = events.astype({"season": "int64", "round": "int64"})
    station = pd.read_parquet(
        curated / "weather",
        columns=["session_id", "session_time_ms", "wind_speed_ms", "wind_direction_deg"],
        filters=[("session_type", "==", "race")],
    ).dropna()
    station["season"] = station["session_id"].str[:4].astype(int)
    station["round"] = station["session_id"].str[5:7].astype(int)
    station = station.merge(events, on=["season", "round"])
    winds = [
        wind_by_reading(s, geo[geo["layout_id"] == layout])
        for layout, s in station.groupby("layout_id")
        if (geo["layout_id"] == layout).any()
    ]
    out = laps.assign(
        _row=np.arange(len(laps)),
        season=laps["season"].astype("int64"),
        round=laps["round"].astype("int64"),
        lap_start_ms=laps["lap_start_ms"].astype("float64"),
    )
    if winds:
        wind = pd.concat(winds).sort_values("session_time_ms")
        wind["session_time_ms"] = wind["session_time_ms"].astype("float64")
        out = pd.merge_asof(
            out.dropna(subset=["lap_start_ms"]).sort_values("lap_start_ms"),
            wind.rename(columns={"session_time_ms": "_wind_ms"}),
            left_on="lap_start_ms",
            right_on="_wind_ms",
            by="session_id",
            direction="backward",
        ).drop(columns="_wind_ms")
    report = pd.read_parquet(report_path)
    circuit = report.groupby(["season", "round", "time_utc"], as_index=False).agg(
        rain_mm=("precipitation", "mean"),
        cloud_pct=("cloud_cover", "mean"),
        sun_wm2=("shortwave_radiation", "mean"),
    )
    circuit["time_utc"] = pd.to_datetime(circuit["time_utc"], utc=True).astype(
        "datetime64[ns, UTC]"
    )
    circuit = circuit.astype({"season": "int64", "round": "int64"})
    circuit = circuit.sort_values(["season", "round", "time_utc"])
    # Each quarter-hour's rain fell in the 15 minutes up to it: add up the last 2 and 4.
    by_event = circuit.groupby(["season", "round"])["rain_mm"]
    circuit["rain_30min_mm"] = by_event.transform(lambda s: s.rolling(2, min_periods=1).sum())
    circuit["rain_60min_mm"] = by_event.transform(lambda s: s.rolling(4, min_periods=1).sum())
    out["lap_start_utc"] = pd.to_datetime(out["lap_start_utc"], utc=True).astype(
        "datetime64[ns, UTC]"
    )
    out = pd.merge_asof(
        out.dropna(subset=["lap_start_utc", "lap_start_ms"]).sort_values("lap_start_utc"),
        circuit.sort_values("time_utc"),
        left_on="lap_start_utc",
        right_on="time_utc",
        by=["season", "round"],
        direction="nearest",
        tolerance=pd.Timedelta(minutes=15),
    ).drop(columns="time_utc")
    out = laps.assign(
        _row=np.arange(len(laps)),
        season=laps["season"].astype("int64"),
        round=laps["round"].astype("int64"),
        lap_start_ms=laps["lap_start_ms"].astype("float64"),
    ).merge(
        out[["_row", *[c for c in LAP_FEATURES + EXTRA if c in out]]],
        on="_row",
        how="left",
    )
    out.index = laps.index
    for col in LAP_FEATURES + EXTRA:
        if col not in out:
            out[col] = np.nan
    return out.drop(columns="_row")
