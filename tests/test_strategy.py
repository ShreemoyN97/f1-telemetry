import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")

from f1telemetry.models import strategy  # noqa: E402


def _inputs(wear_soft=0.05, pit_loss=22.0):
    return {
        "fuel": -0.06,
        "wear": {"SOFT": wear_soft, "MEDIUM": 0.05, "HARD": 0.03},
        "offset": {"SOFT": -0.6, "MEDIUM": -0.3, "HARD": 0.0},
        "pit_loss": pit_loss,
        "max_stint": {"SOFT": 25, "MEDIUM": 35, "HARD": 45},
    }


def test_a_plan_must_fit_each_compounds_longest_stint():
    p = _inputs()
    assert strategy.race_time(("SOFT", "HARD"), (40,), 60, p) == np.inf  # 39-lap soft
    assert np.isfinite(strategy.race_time(("SOFT", "HARD"), (20,), 60, p))


def test_heavy_wear_and_a_cheap_stop_favour_two_stops():
    one = strategy.best_plans(60, _inputs())
    assert one.iloc[0]["stops"] == 1
    two = strategy.best_plans(
        60,
        _inputs(wear_soft=0.3, pit_loss=8.0) | {"wear": {"SOFT": 0.3, "MEDIUM": 0.25, "HARD": 0.2}},
    )
    assert two.iloc[0]["stops"] == 2


def test_the_window_holds_the_best_stop_lap():
    plans = strategy.best_plans(60, _inputs())
    best = plans.iloc[0]
    lo, hi = best["window"][0]
    assert lo <= best["stop_laps"][0] <= hi
