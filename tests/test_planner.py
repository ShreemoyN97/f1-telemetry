import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")

from f1telemetry.models import planner  # noqa: E402


def test_the_hard_never_asks_for_a_long_run():
    p = {
        "fuel": -0.06,
        "wear": {"SOFT": 0.06, "MEDIUM": 0.05, "HARD": 0.035},
        "offset": {"SOFT": -0.5, "MEDIUM": -0.25, "HARD": 0.0},
        "pit_loss": 21.0,
        "max_stint": {"SOFT": 25, "MEDIUM": 35, "HARD": 45},
    }
    out = planner.plan(p, 57)
    hard = next(c for c in out["compounds"] if c["tyre"] == "HARD")
    assert hard["value_s"] == 0
    assert all(c["regret_s"] >= -1e-9 for c in out["compounds"])
    assert out["programme"][0].startswith("Qualifying simulations")
