import pytest

from f1telemetry import CarSample, DriverInfo, SessionRef, WindowAggregator, replay


def sample(t_ms: int, driver: str = "16", speed: float = 300.0, brake: bool = False) -> CarSample:
    return CarSample("2024-monza-R", driver, t_ms, speed, 11000, 7, 100.0, brake, 0)


def test_session_ref_parse_and_key():
    ref = SessionRef.parse("2024:Abu Dhabi:R")
    assert ref == SessionRef(2024, "Abu Dhabi", "R")
    assert ref.key == "2024-abu-dhabi-R"
    with pytest.raises(ValueError):
        SessionRef.parse("2024-Monza")


def test_json_round_trip():
    s = sample(1234, brake=True)
    assert CarSample.from_json(s.to_json()) == s
    d = DriverInfo("2024-monza-R", "16", "LEC", "Charles Leclerc", "Ferrari", "#E8002D")
    assert DriverInfo.from_json(d.to_json()) == d


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += seconds


def test_replay_orders_and_paces():
    clock = FakeClock()
    out = list(
        replay([sample(2000), sample(0), sample(500)], speed=1, clock=clock, sleep=clock.sleep)
    )
    assert [s.session_time_ms for s in out] == [0, 500, 2000]
    assert clock.sleeps == [0.5, 1.5]


def test_replay_speed_up_and_no_pacing():
    clock = FakeClock()
    list(replay([sample(0), sample(1000)], speed=4, clock=clock, sleep=clock.sleep))
    assert clock.sleeps == [0.25]
    clock = FakeClock()
    list(replay([sample(0), sample(1000)], speed=0, clock=clock, sleep=clock.sleep))
    assert clock.sleeps == []


def test_window_aggregator_closes_windows_per_driver():
    agg = WindowAggregator(window_ms=1000)
    assert agg.add(sample(0, speed=300)) == []
    assert agg.add(sample(500, speed=310, brake=True)) == []
    assert agg.add(sample(100, driver="44")) == []
    closed = agg.add(sample(1200, speed=200))
    assert len(closed) == 1
    w = closed[0]
    assert (w.driver, w.window_start_ms, w.samples) == ("16", 0, 2)
    assert w.avg_speed_kph == 305.0
    assert w.max_speed_kph == 310.0
    assert w.brake_pct == 50.0
    rest = agg.flush()
    assert [(r.driver, r.window_start_ms) for r in rest] == [("44", 0), ("16", 1000)]
