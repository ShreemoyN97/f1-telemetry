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
            "Session1": "Practice 1",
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
