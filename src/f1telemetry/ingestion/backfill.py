"""Download whole seasons with FastF1 into the raw zone of the data lake.

Needs the "source" extra and an F1 TV sign-in for F1's timing service:
    python -m fastf1 auth f1tv --authenticate

Each session is written as one Parquet file per feed, exactly as FastF1 returns it:
    <root>/season=2018/event=australian-grand-prix/session=R/laps.parquet
plus a _session.json describing it. A session with _session.json is complete and is
skipped on the next run, so an interrupted backfill resumes where it stopped.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger("f1t.backfill")

SESSION_CODES = {
    "Practice": "FP1",  # Ergast's name for the only practice of a one-practice weekend (Imola 2020)
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Qualifying": "Q",
    "Sprint Qualifying": "SQ",
    "Sprint Shootout": "SQ",
    "Sprint": "S",
    "Race": "R",
}
FEEDS = ("laps", "car_data", "position", "weather", "race_control", "results")
MARKER = "_session.json"


@dataclass(frozen=True, slots=True)
class SessionPlan:
    season: int
    round: int
    event: str
    location: str
    country: str
    session: str  # FastF1's session name, e.g. "Practice 1"
    code: str  # short code, e.g. "FP1"
    start_utc: str  # ISO 8601, or "" when the schedule has none

    @property
    def event_slug(self) -> str:
        return slug(self.event)

    def directory(self, root: str | Path) -> Path:
        return (
            Path(root)
            / f"season={self.season}"
            / f"event={self.event_slug}"
            / f"session={self.code}"
        )


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def plan_season(year: int, schedule: Any = None) -> list[SessionPlan]:
    """List every session of a season's events, in calendar order. Testing is left out."""
    if schedule is None:
        schedule = _fullest_schedule(year)
    plans = []
    for _, event in schedule.iterrows():
        for n in range(1, 6):
            name = event.get(f"Session{n}")
            if not isinstance(name, str) or not name or name == "None":
                continue
            start = event.get(f"Session{n}DateUtc")
            plans.append(
                SessionPlan(
                    season=year,
                    round=int(event["RoundNumber"]),
                    event=str(event["EventName"]),
                    location=str(event["Location"]),
                    country=str(event["Country"]),
                    session=name,
                    code=SESSION_CODES.get(name, slug(name).upper()),
                    start_utc=start.isoformat() if hasattr(start, "isoformat") else "",
                )
            )
    return plans


def _fullest_schedule(year: int) -> Any:
    """F1's timing backend sometimes lists only part of a season (2024 starts at round 10),
    so compare it with the Ergast backend and use whichever lists more events."""
    import fastf1

    candidates = []
    for backend in (None, "ergast"):
        try:
            kwargs = {"backend": backend} if backend else {}
            candidates.append(fastf1.get_event_schedule(year, include_testing=False, **kwargs))
        except Exception as exc:
            log.warning("%s schedule from %s backend failed: %s", year, backend or "default", exc)
    if not candidates:
        raise LookupError(f"no schedule for {year}")
    best = max(candidates, key=len)
    if len(best) != len(candidates[0]):
        log.warning(
            "%s: default schedule lists %d events, using %d", year, len(candidates[0]), len(best)
        )
    return best


def session_frames(session: Any) -> dict[str, Any]:
    """Pull each feed out of a loaded FastF1 session as a plain DataFrame.

    A feed FastF1 could not load is left out rather than failing the whole session.
    """
    import pandas as pd

    def per_driver(data: dict) -> Any:
        parts = [df.assign(DriverNumber=str(num)) for num, df in data.items() if len(df)]
        return pd.concat(parts, ignore_index=True) if parts else None

    getters: dict[str, Callable[[], Any]] = {
        "laps": lambda: pd.DataFrame(session.laps),
        "car_data": lambda: per_driver(session.car_data),
        "position": lambda: per_driver(session.pos_data),
        "weather": lambda: pd.DataFrame(session.weather_data),
        "race_control": lambda: pd.DataFrame(session.race_control_messages),
        "results": lambda: pd.DataFrame(session.results),
    }
    frames = {}
    for feed, get in getters.items():
        try:
            df = get()
        except Exception as exc:  # FastF1 raises its own errors for feeds it has no data for
            log.warning("%s: no %s (%s)", getattr(session, "name", "session"), feed, exc)
            continue
        if df is not None and len(df):
            frames[feed] = df
    return frames


# FastF1 allows 500 downloads in any rolling hour, and refuses the next one. The
# backfill waits until enough of the counted downloads are an hour old, then resumes.
RATE_LIMIT_WAIT_S = 300  # used when FastF1's counter cannot be read
RATE_LIMIT_FREE_CALLS = 25  # downloads to free before resuming: about one session
RATE_LIMIT_MARGIN_S = 2.0
RATE_LIMIT_MAX_WAIT_S = 90 * 60  # gives up on a session after waiting this long in all
# FastF1 sends its requests with no timeout, so a connection that stops answering
# blocks forever. Seconds to connect, and seconds of silence while reading.
REQUEST_TIMEOUT_S = (30, 180)
NETWORK_RETRIES = 3
NETWORK_RETRY_WAIT_S = 60


def _with_default_timeout(session_class: type, timeout: tuple[float, float]) -> None:
    """Give every request sent through session_class a timeout unless it has one."""
    send = session_class.send
    if getattr(send, "_f1t_timeout", None) == timeout:
        return
    original = getattr(send, "_f1t_original", send)

    def send_with_timeout(self, request, **kwargs):
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = timeout
        return original(self, request, **kwargs)

    send_with_timeout._f1t_timeout = timeout
    send_with_timeout._f1t_original = original
    session_class.send = send_with_timeout


def _session_names(plan: SessionPlan) -> list[str]:
    """Names to ask FastF1 for, most likely first.

    The short code works whichever schedule named the session, but FastF1 takes "SQ"
    only from 2024: 2023's Sprint Shootout is "SS".
    """
    names = [plan.code] if plan.code in SESSION_CODES.values() else []
    if plan.code == "SQ":
        names.append("SS")
    if plan.session != "Practice":  # not a name FastF1 knows
        names.append(plan.session)
    return list(dict.fromkeys(names))


def _get_session(fastf1: Any, plan: SessionPlan) -> Any:
    names = _session_names(plan)
    for name in names:
        try:
            return fastf1.get_session(plan.season, plan.round, name)
        except ValueError:
            if name == names[-1]:
                raise
    raise AssertionError("unreachable")


REQUEST_TIMES = "_fastf1_requests.json"  # in the raw zone: FastF1's counter between runs


def _fastf1_counters() -> list[Any]:
    """FastF1's hourly request counters, or [] if this FastF1 does not have them."""
    try:
        from fastf1.req import _SessionWithRateLimiting

        groups = _SessionWithRateLimiting._RATE_LIMITS.values()
    except (ImportError, AttributeError):
        return []
    return [
        lim
        for group in groups
        for lim in group
        if hasattr(lim, "_timestamps") and hasattr(lim, "_info") and hasattr(lim, "_interval")
    ]


def save_request_times(path: str | Path, counters: Iterable[Any] | None = None) -> None:
    """Write the last hour of FastF1's request times, so the next run counts them too.

    FastF1 keeps its count in memory only: without this, a restarted backfill could send
    a fresh 500 requests within the same hour as the last run's.
    """
    counters = _fastf1_counters() if counters is None else counters
    now = time.time()
    times = {lim._info: [t for t in lim._timestamps if t > now - lim._interval] for lim in counters}
    Path(path).write_text(json.dumps(times))


def restore_request_times(path: str | Path, counters: Iterable[Any] | None = None) -> int:
    """Load request times an earlier run saved; returns how many still count."""
    path = Path(path)
    if not path.exists():
        return 0
    saved = json.loads(path.read_text())
    counters = _fastf1_counters() if counters is None else counters
    now, restored = time.time(), 0
    for lim in counters:
        recent = sorted(t for t in saved.get(lim._info, []) if t > now - lim._interval)
        merged = sorted([*recent, *lim._timestamps])
        lim._timestamps.clear()
        lim._timestamps.extend(merged)  # the deque keeps the newest when it overflows
        restored = max(restored, len(recent))
    return restored


def _rate_limit_wait_s(limiters: Iterable[Any] | None = None, now: float | None = None) -> float:
    """Seconds until FastF1's hourly limit lets RATE_LIMIT_FREE_CALLS more downloads through.

    Reads the times FastF1 keeps of its last 500 downloads: a download is refused while
    all of them are under an hour old, so once the oldest few pass the hour, as many new
    ones are allowed. FastF1 counts refused attempts too, which is why the backfill
    sleeps once for the whole wait instead of trying again every few minutes. Falls back
    to RATE_LIMIT_WAIT_S if the counter cannot be read, e.g. after a FastF1 change.
    """
    if limiters is None:
        limiters = _fastf1_counters()
    now = time.time() if now is None else now
    waits = []
    try:
        for lim in limiters:
            stamps = getattr(lim, "_timestamps", None)
            interval = getattr(lim, "_interval", None)
            if stamps is None or interval is None or len(stamps) < stamps.maxlen:
                continue
            # The next download pushes out the oldest time; the one after it must be
            # an hour old. Freeing more slots at once skips a pause per download.
            freed = stamps[min(RATE_LIMIT_FREE_CALLS, len(stamps) - 1)]
            waits.append(freed + interval - now)
    except (TypeError, IndexError):
        return RATE_LIMIT_WAIT_S
    if not waits:
        return RATE_LIMIT_WAIT_S
    return min(max(max(waits), 0.0) + RATE_LIMIT_MARGIN_S, RATE_LIMIT_MAX_WAIT_S)


def _load_with_fastf1(plan: SessionPlan, sleep: Callable[[float], None] = time.sleep) -> Any:
    import fastf1
    import requests
    from fastf1.exceptions import RateLimitExceededError
    from fastf1.req import _SessionWithRateLimiting

    _with_default_timeout(_SessionWithRateLimiting, REQUEST_TIMEOUT_S)
    waited_s = 0.0
    network_failures = 0
    while True:
        try:
            session = _get_session(fastf1, plan)
            session.load(laps=True, telemetry=True, weather=True, messages=True)
            return session
        # Downloads already made stay in FastF1's cache, so each retry resumes.
        except RateLimitExceededError:
            if waited_s >= RATE_LIMIT_MAX_WAIT_S:
                raise
            wait_s = _rate_limit_wait_s()
            resume = datetime.now().astimezone() + timedelta(seconds=wait_s)
            log.info(
                "download limit reached; waiting %.0f s, until %s", wait_s, f"{resume:%H:%M:%S}"
            )
            sleep(wait_s)
            waited_s += wait_s
        except (requests.Timeout, requests.ConnectionError) as exc:
            network_failures += 1
            if network_failures > NETWORK_RETRIES:
                raise
            log.warning("network error (%s); retrying in %d s", exc, NETWORK_RETRY_WAIT_S)
            sleep(NETWORK_RETRY_WAIT_S)


def fetch_session(
    plan: SessionPlan,
    root: str | Path,
    load: Callable[[SessionPlan], Any] = _load_with_fastf1,
) -> dict:
    """Fetch one session into the raw zone and return its coverage record."""
    out = plan.directory(root)
    record: dict[str, Any] = {**asdict(plan), "path": str(out)}
    try:
        frames = session_frames(load(plan))
    except Exception as exc:
        log.error("%s %s %s failed: %s", plan.season, plan.event, plan.code, exc)
        return {**record, "status": "failed", "error": str(exc)}
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for feed, df in frames.items():
        df.to_parquet(out / f"{feed}.parquet", index=False)
        rows[feed] = len(df)
    record.update(
        status="ok" if rows else "empty",
        rows=rows,
        missing=[f for f in FEEDS if f not in rows],
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    if rows:
        # Written last: its presence means every feed file above is complete.
        (out / MARKER).write_text(json.dumps(record, indent=2))
    return record


def backfill_season(
    year: int,
    root: str | Path,
    plans: Iterable[SessionPlan] | None = None,
    load: Callable[[SessionPlan], Any] = _load_with_fastf1,
    after_session: Callable[[], None] = lambda: None,
    pause_s: float = 0.0,
    retry_incomplete: bool = False,
) -> list[dict]:
    """Fetch every session of a season that is not already complete.

    retry_incomplete also re-fetches sessions saved with feeds missing.
    after_session runs after each saved session (e.g. to clear FastF1's cache), not after
    a failure, so a later retry can reuse what was already downloaded.
    Writes <root>/season=YYYY/_coverage.json listing every session's status, rows per
    feed and missing feeds, and returns this run's records. Sessions left out of plans
    keep their earlier entries in the file.
    """
    plans = list(plans) if plans is not None else plan_season(year)
    records = []
    for i, plan in enumerate(plans, 1):
        marker = plan.directory(root) / MARKER
        if marker.exists():
            saved = json.loads(marker.read_text())
            if not (retry_incomplete and saved.get("missing")):
                records.append({**saved, "skipped": True})
                continue
        log.info("[%d/%d] %s %s", i, len(plans), plan.event, plan.session)
        record = fetch_session(plan, root, load)
        records.append(record)
        if record["status"] != "failed":
            after_session()
        if pause_s and i < len(plans):
            time.sleep(pause_s)
    report = Path(root) / f"season={year}" / "_coverage.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(_merge_coverage(report, records), indent=2))
    return records


def _merge_coverage(report: Path, records: list[dict]) -> list[dict]:
    """Earlier entries for sessions not in this run, plus this run's, in calendar order."""
    fresh = {(r["round"], r["code"]) for r in records}
    earlier = json.loads(report.read_text()) if report.exists() else []
    kept = [r for r in earlier if (r["round"], r["code"]) not in fresh]
    return sorted(kept + records, key=lambda r: (r["round"], r.get("start_utc") or ""))


def fill_from_ergast(
    year: int,
    root: str | Path,
    laps: Callable[[int, int], list[dict]] | None = None,
    pit_stops: Callable[[int, int], list[dict]] | None = None,
) -> list[dict]:
    """Fill saved races that have no lap data with Ergast lap times and pit stops.

    Writes laps_ergast.parquet and pit_stops_ergast.parquet beside F1's own files, so
    the source of every row stays clear, and records them in _session.json under
    "supplements". Returns the updated records.
    """
    import pandas as pd

    from f1telemetry.ingestion import ergast

    laps = laps or ergast.race_laps
    pit_stops = pit_stops or ergast.race_pit_stops
    filled = []
    for marker in sorted(Path(root, f"season={year}").glob("event=*/session=R/" + MARKER)):
        record = json.loads(marker.read_text())
        if "laps" not in record.get("missing", []) or "laps_ergast" in record.get(
            "supplements", {}
        ):
            continue
        lap_rows = laps(year, record["round"])
        pit_rows = pit_stops(year, record["round"])
        if not lap_rows:
            log.warning("%s %s: Ergast has no laps either", year, record["event"])
            continue
        pd.DataFrame(lap_rows).to_parquet(marker.parent / "laps_ergast.parquet", index=False)
        supplements = {"laps_ergast": len(lap_rows)}
        if pit_rows:
            pd.DataFrame(pit_rows).to_parquet(
                marker.parent / "pit_stops_ergast.parquet", index=False
            )
            supplements["pit_stops_ergast"] = len(pit_rows)
        record["supplements"] = {**record.get("supplements", {}), **supplements}
        marker.write_text(json.dumps(record, indent=2))
        log.info("%s %s: filled %s from Ergast", year, record["event"], supplements)
        filled.append(record)
    return filled
