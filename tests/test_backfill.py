import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from f1telemetry.backfill import (  # noqa: E402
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
    from f1telemetry.backfill import fill_from_ergast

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
    from f1telemetry.backfill import _with_default_timeout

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

    from f1telemetry import backfill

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

    from f1telemetry import backfill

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
