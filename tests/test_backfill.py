import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from f1telemetry.ingestion.backfill import (  # noqa: E402
    MARKER,
    SessionPlan,
    backfill_season,
    plan_season,
    slug,
)

SCHEDULE = pd.DataFrame(
    [
        {
            "RoundNumber": 1,
            "EventName": "Australian Grand Prix",
            "Location": "Melbourne",
            "Country": "Australia",
            "Session1": "Practice",
            "Session1DateUtc": pd.Timestamp("2018-03-23 01:00"),
            "Session2": "Qualifying",
            "Session2DateUtc": pd.Timestamp("2018-03-24 06:00"),
            "Session3": "Race",
            "Session3DateUtc": pd.Timestamp("2018-03-25 05:10"),
            "Session4": "None",
            "Session4DateUtc": pd.NaT,
            "Session5": "",
            "Session5DateUtc": pd.NaT,
        }
    ]
)


class FakeSession:
    name = "fake"

    def __init__(self, with_weather=True):
        self.laps = pd.DataFrame({"Driver": ["VET"], "LapNumber": [1]})
        car = pd.DataFrame({"Speed": [300.0, 301.0]})
        self.car_data = {"5": car, "44": car}
        self.pos_data = {"5": pd.DataFrame({"X": [1.0]})}
        self.race_control_messages = pd.DataFrame({"Message": ["GREEN LIGHT"]})
        self.results = pd.DataFrame({"Abbreviation": ["VET"]})
        self._with_weather = with_weather

    @property
    def weather_data(self):
        if not self._with_weather:
            raise RuntimeError("weather not loaded")
        return pd.DataFrame({"AirTemp": [22.0]})


def test_slug_and_plan_season():
    assert slug("Australian Grand Prix") == "australian-grand-prix"
    plans = plan_season(2018, schedule=SCHEDULE)
    assert [p.code for p in plans] == ["FP1", "Q", "R"]
    assert plans[2].start_utc == "2018-03-25T05:10:00"
    assert str(plans[2].directory("raw")).endswith(
        "season=2018/event=australian-grand-prix/session=R"
    )


def test_backfill_writes_feeds_and_resumes(tmp_path):
    plans = plan_season(2018, schedule=SCHEDULE)
    calls = []

    def load(plan: SessionPlan):
        calls.append(plan.code)
        return FakeSession(with_weather=plan.code != "FP1")

    records = backfill_season(2018, tmp_path, plans=plans, load=load)
    assert calls == ["FP1", "Q", "R"]
    race = plans[2].directory(tmp_path)
    assert pd.read_parquet(race / "car_data.parquet")["DriverNumber"].tolist() == [
        "5",
        "5",
        "44",
        "44",
    ]
    assert records[0]["missing"] == ["weather"]
    assert records[2]["rows"]["car_data"] == 4
    assert json.loads((race / MARKER).read_text())["status"] == "ok"

    # A second run skips every completed session.
    again = backfill_season(2018, tmp_path, plans=plans, load=load)
    assert calls == ["FP1", "Q", "R"]
    assert all(r["skipped"] for r in again)
    coverage = json.loads((tmp_path / "season=2018" / "_coverage.json").read_text())
    assert len(coverage) == 3

    # A run limited to some sessions keeps the others' entries.
    backfill_season(2018, tmp_path, plans=plans[2:], load=load)
    coverage = json.loads((tmp_path / "season=2018" / "_coverage.json").read_text())
    assert [r["code"] for r in coverage] == ["FP1", "Q", "R"]


def test_failed_session_is_recorded_and_retried(tmp_path):
    plan = plan_season(2018, schedule=SCHEDULE)[2]

    def broken(_plan):
        raise ConnectionError("401 Unauthorized")

    [record] = backfill_season(2018, tmp_path, plans=[plan], load=broken)
    assert record["status"] == "failed"
    assert "401" in record["error"]
    assert not (plan.directory(tmp_path) / MARKER).exists()


def test_retry_incomplete_and_cache_kept_after_failure(tmp_path):
    plans = plan_season(2018, schedule=SCHEDULE)
    cleared = []
    backfill_season(
        2018,
        tmp_path,
        plans=plans,
        load=lambda p: FakeSession(with_weather=p.code != "FP1"),
        after_session=lambda: cleared.append(1),
    )
    assert len(cleared) == 3

    calls = []

    def load(plan):
        calls.append(plan.code)
        return FakeSession()

    records = backfill_season(2018, tmp_path, plans=plans, load=load, retry_incomplete=True)
    assert calls == ["FP1"]  # only the session saved without weather
    assert records[0]["missing"] == []

    def broken(_plan):
        raise ConnectionError("offline")

    other = SessionPlan(2018, 2, "Bahrain Grand Prix", "Sakhir", "Bahrain", "Race", "R", "")
    backfill_season(
        2018, tmp_path, plans=[other], load=broken, after_session=lambda: cleared.append(1)
    )
    assert len(cleared) == 3  # cache not cleared after a failure


def test_fill_from_ergast_only_fills_races_without_laps(tmp_path):
    from f1telemetry.ingestion.backfill import fill_from_ergast

    plans = plan_season(2018, schedule=SCHEDULE)

    class NoLaps(FakeSession):
        @property
        def laps(self):
            raise RuntimeError("no laps")

        @laps.setter
        def laps(self, value):
            pass

    backfill_season(2018, tmp_path, plans=plans, load=lambda p: NoLaps())
    calls = []

    def laps(year, rnd):
        calls.append((year, rnd))
        return [{"Driver": "VET", "LapNumber": 1, "LapTimeMs": 85000}]

    filled = fill_from_ergast(2018, tmp_path, laps=laps, pit_stops=lambda y, r: [])
    assert calls == [(2018, 1)]  # the race only, not practice or qualifying
    assert filled[0]["supplements"] == {"laps_ergast": 1}
    race = plans[2].directory(tmp_path)
    assert pd.read_parquet(race / "laps_ergast.parquet")["LapTimeMs"].tolist() == [85000]
    assert fill_from_ergast(2018, tmp_path, laps=laps, pit_stops=lambda y, r: []) == []


def test_requests_get_a_timeout_unless_they_set_one():
    from f1telemetry.ingestion.backfill import _with_default_timeout

    class FakeSession:
        def send(self, request, **kwargs):
            return kwargs.get("timeout")

    _with_default_timeout(FakeSession, (30, 180))
    _with_default_timeout(FakeSession, (30, 180))  # a second call does not wrap twice
    assert FakeSession().send("req", timeout=None) == (30, 180)
    assert FakeSession().send("req") == (30, 180)
    assert FakeSession().send("req", timeout=5) == 5


def test_a_stalled_download_is_retried(monkeypatch):
    import fastf1
    import requests

    from f1telemetry.ingestion import backfill

    calls = []

    class FakeSession:
        def load(self, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise requests.ReadTimeout("no answer")

    monkeypatch.setattr(fastf1, "get_session", lambda *args: FakeSession())
    plan = backfill.SessionPlan(2022, 14, "Belgian Grand Prix", "Spa", "Belgium", "Race", "R", "")
    waits = []
    assert isinstance(backfill._load_with_fastf1(plan, sleep=waits.append), FakeSession)
    assert waits == [backfill.NETWORK_RETRY_WAIT_S] * 2

    calls.clear()
    monkeypatch.setattr(backfill, "NETWORK_RETRIES", 1)
    try:
        backfill._load_with_fastf1(plan, sleep=waits.append)
    except requests.ReadTimeout:
        pass
    else:
        raise AssertionError("expected the timeout to be raised after the retries")


def test_sprint_shootout_falls_back_to_its_2023_code(monkeypatch):
    import fastf1

    from f1telemetry.ingestion import backfill

    asked = []

    def get_session(season, round_, name):
        asked.append(name)
        if name == "SQ":
            raise ValueError("Session type 'SQ' does not exist for this event")
        return name

    monkeypatch.setattr(fastf1, "get_session", get_session)
    plan = backfill.SessionPlan(
        2023, 4, "Azerbaijan Grand Prix", "Baku", "Azerbaijan", "Sprint Shootout", "SQ", ""
    )
    assert backfill._get_session(fastf1, plan) == "SS"
    assert asked == ["SQ", "SS"]
    imola = backfill.SessionPlan(
        2020, 13, "Emilia Romagna", "Imola", "Italy", "Practice", "FP1", ""
    )
    assert backfill._session_names(imola) == ["FP1"]


def test_rate_limit_wait_is_read_from_fastf1s_counter():
    import collections

    from f1telemetry.ingestion import backfill

    class Limiter:
        def __init__(self, stamps, calls=500, interval=3600.0):
            self._timestamps = collections.deque(stamps, maxlen=calls)
            self._interval = interval

    now = 10_000.0
    # 500 downloads, one a second, the oldest 3000 s ago: the 26th oldest (index 25)
    # turns an hour old in 625 s, which lets 25 more through.
    full = Limiter([now - 3000 + i for i in range(500)])
    expected = 625 + backfill.RATE_LIMIT_MARGIN_S
    assert backfill._rate_limit_wait_s([full], now) == expected
    # A limiter that is not full does not hold the backfill up.
    assert backfill._rate_limit_wait_s([full, Limiter([now] * 10)], now) == expected
    # Nothing readable: fall back to the fixed wait.
    assert backfill._rate_limit_wait_s([object()], now) == backfill.RATE_LIMIT_WAIT_S
    # Times already past the hour: resume straight away.
    old = Limiter([now - 7200 + i for i in range(500)])
    assert backfill._rate_limit_wait_s([old], now) == backfill.RATE_LIMIT_MARGIN_S


def test_fastf1s_limiter_still_has_the_fields_the_wait_reads():
    from fastf1.req import _SessionWithRateLimiting

    from f1telemetry.ingestion import backfill

    limiters = [lim for group in _SessionWithRateLimiting._RATE_LIMITS.values() for lim in group]
    counters = [lim for lim in limiters if hasattr(lim, "_timestamps")]
    assert counters and all(hasattr(lim, "_interval") for lim in counters)
    assert backfill._rate_limit_wait_s() == backfill.RATE_LIMIT_WAIT_S  # nothing full yet


def test_request_times_carry_over_to_the_next_run(tmp_path):
    import collections
    import time

    from f1telemetry.ingestion import backfill

    class Counter:
        def __init__(self, stamps=()):
            self._timestamps = collections.deque(stamps, maxlen=500)
            self._interval = 3600.0
            self._info = "any API: 500 calls/h"

    now = time.time()
    last_run = Counter([now - 7200, now - 600, now - 60])  # the first is over an hour old
    path = tmp_path / backfill.REQUEST_TIMES
    backfill.save_request_times(path, [last_run])

    this_run = Counter([now - 30])
    assert backfill.restore_request_times(path, [this_run]) == 2
    assert list(this_run._timestamps) == [now - 600, now - 60, now - 30]
    assert backfill.restore_request_times(tmp_path / "none.json", [Counter()]) == 0
