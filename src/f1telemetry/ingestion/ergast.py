"""Race lap times and pit stops from the Ergast API, served by Jolpica (https://api.jolpi.ca).

Used to fill races where F1's timing service has no lap data. Ergast has lap times,
positions and pit stops for every race, but no sectors, speed traps or tyre compounds.
Uses only the standard library. Jolpica allows 4 requests a second and 500 an hour.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable

from f1telemetry.ingestion.openf1 import USER_AGENT, _ssl_context

BASE_URL = "https://api.jolpi.ca/ergast/f1"
PAGE = 100
MIN_INTERVAL_S = 0.5

_last_call = 0.0


def _get(path: str, **params: object) -> dict:
    global _last_call
    wait = _last_call + MIN_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    url = f"{BASE_URL}/{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
        _last_call = time.monotonic()
        return json.load(response)["MRData"]


def _pages(path: str, key: str, get: Callable[..., dict] = _get) -> list[dict]:
    """Collect every item under Races[0][key] across Ergast's pages."""
    items: list[dict] = []
    offset, total = 0, None
    while total is None or offset < total:
        data = get(path, limit=PAGE, offset=offset)
        total = int(data["total"])
        races = data["RaceTable"]["Races"]
        if not races:
            break
        items.extend(races[0].get(key, []))
        offset += PAGE
    return items


def lap_time_ms(text: str) -> int | None:
    """Parse "1:25.123" or "85.123" into milliseconds."""
    if not text:
        return None
    minutes, _, seconds = text.rpartition(":")
    return round((int(minutes or 0) * 60 + float(seconds)) * 1000)


def race_drivers(season: int, rnd: int, get: Callable[..., dict] = _get) -> dict[str, dict]:
    """Map Ergast driverId to car number and three-letter code for one race."""
    drivers = {}
    for r in _pages(f"{season}/{rnd}/results.json", "Results", get):
        d = r["Driver"]
        drivers[d["driverId"]] = {"DriverNumber": r["number"], "Driver": d.get("code", "")}
    return drivers


def race_laps(season: int, rnd: int, get: Callable[..., dict] = _get) -> list[dict]:
    """One row per driver per lap: lap number, position and lap time."""
    drivers = race_drivers(season, rnd, get)
    rows = []
    for lap in _pages(f"{season}/{rnd}/laps.json", "Laps", get):
        for t in lap["Timings"]:
            who = drivers.get(t["driverId"], {"DriverNumber": "", "Driver": ""})
            rows.append(
                {
                    "DriverId": t["driverId"],
                    **who,
                    "LapNumber": int(lap["number"]),
                    "Position": int(t["position"]),
                    "LapTimeMs": lap_time_ms(t.get("time", "")),
                    "Source": "ergast",
                }
            )
    return rows


def race_pit_stops(season: int, rnd: int, get: Callable[..., dict] = _get) -> list[dict]:
    """One row per pit stop: lap, stop number and pit-lane duration."""
    drivers = race_drivers(season, rnd, get)
    rows = []
    for p in _pages(f"{season}/{rnd}/pitstops.json", "PitStops", get):
        who = drivers.get(p["driverId"], {"DriverNumber": "", "Driver": ""})
        duration = p.get("duration", "")
        rows.append(
            {
                "DriverId": p["driverId"],
                **who,
                "Lap": int(p["lap"]),
                "Stop": int(p["stop"]),
                "LocalTime": p.get("time", ""),
                "DurationMs": lap_time_ms(duration) if duration else None,
                "Source": "ergast",
            }
        )
    return rows
