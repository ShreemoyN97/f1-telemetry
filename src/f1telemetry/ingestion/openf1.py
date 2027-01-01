"""Load historical sessions from the OpenF1 API (https://openf1.org).

OpenF1's free tier serves every session since 2023 with no sign-in, at up to
3 requests a second and 30 a minute, for personal and non-commercial use.
Uses only the standard library, so it works without any extras.
"""

from __future__ import annotations

import json
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from datetime import datetime

from f1telemetry.schema import CarSample, DriverInfo, SessionRef

BASE_URL = "https://api.openf1.org/v1"
USER_AGENT = "f1telemetry (personal project)"
MIN_INTERVAL_S = 2.1  # stays under the free tier's 30 requests a minute

SESSION_NAMES = {
    "FP1": "Practice 1",
    "FP2": "Practice 2",
    "FP3": "Practice 3",
    "Q": "Qualifying",
    "S": "Sprint",
    "SQ": "Sprint Qualifying",
    "R": "Race",
}

_last_call = 0.0


def _ssl_context() -> ssl.SSLContext:
    # Some Python installs (e.g. python.org builds on macOS) ship without root
    # certificates; use certifi's bundle when it is installed.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _get(path: str, **params: object) -> list[dict]:
    global _last_call
    wait = _last_call + MIN_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    url = f"{BASE_URL}/{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60, context=_ssl_context()) as response:
                _last_call = time.monotonic()
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))
    return []


def find_session(ref: SessionRef) -> dict:
    """Find the OpenF1 session matching e.g. 2024:Monza:R."""
    name = SESSION_NAMES.get(ref.session.upper(), ref.session)
    wanted = ref.event.lower()
    for session in _get("sessions", year=ref.year, session_name=name):
        places = (
            session.get("location", ""),
            session.get("circuit_short_name", ""),
            session.get("country_name", ""),
        )
        if any(wanted in (p or "").lower() for p in places):
            return session
    raise LookupError(f"no OpenF1 session for {ref.year} {ref.event} {name}")


def _ms_since(start: datetime, stamp: str) -> int:
    return int((datetime.fromisoformat(stamp) - start).total_seconds() * 1000)


def load_openf1_drivers(ref: SessionRef) -> list[DriverInfo]:
    """Return each car number's driver and team for a session."""
    key = find_session(ref)["session_key"]
    drivers: dict[str, DriverInfo] = {}
    for row in _get("drivers", session_key=key):
        number = str(row["driver_number"])
        colour = (row.get("team_colour") or "").lstrip("#")
        drivers[number] = DriverInfo(
            session_key=ref.key,
            driver=number,
            acronym=row.get("name_acronym") or number,
            full_name=row.get("full_name") or "",
            team=row.get("team_name") or "Unknown",
            team_colour=f"#{colour}" if colour else "",
        )
    return sorted(drivers.values(), key=lambda d: int(d.driver))


def load_openf1(ref: SessionRef) -> Iterator[CarSample]:
    """Yield every driver's car data for a session, timed from the session start."""
    session = find_session(ref)
    key = session["session_key"]
    start = datetime.fromisoformat(session["date_start"])
    drivers = sorted({d["driver_number"] for d in _get("drivers", session_key=key)})
    for number in drivers:
        for row in _get("car_data", session_key=key, driver_number=number):
            t_ms = _ms_since(start, row["date"])
            # Skip samples from before the session starts (e.g. laps to the grid).
            if row.get("speed") is None or t_ms < 0:
                continue
            yield CarSample(
                session_key=ref.key,
                driver=str(number),
                session_time_ms=t_ms,
                speed_kph=float(row["speed"]),
                rpm=int(row.get("rpm") or 0),
                gear=int(row.get("n_gear") or 0),
                throttle_pct=float(row.get("throttle") or 0),
                brake=bool(row.get("brake")),
                drs=int(row.get("drs") or 0),
            )
