import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from f1telemetry.models import tyres  # noqa: E402


def _race(fuel=-0.06, wear=None, seed=0):
    """A race of 10 drivers, one stop each: medium then hard, the stop lap varying."""
    wear = wear or {1: 0.08, 0: 0.03}
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(10):
        stop = 18 + i
        for lap in range(2, 51):
            rank = 1 if lap <= stop else 0
            age = lap - 1 if rank == 1 else lap - stop
            t = 90 + 0.1 * i + fuel * lap + wear[rank] * age + (0.4 if rank == 0 else 0)
            rows.append(
                {"season": 2025, "round": 1, "event": "2025-01", "driver": f"D{i}",
                 "stint": 1 if rank == 1 else 2, "lap_number": lap, "tyre_life_laps": age,
                 "compound_rank": rank, "lap_time_ms": (t + rng.normal(0, 0.05)) * 1000,
                 "clean_racing": True}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_race_wear_tells_fuel_from_wear():
    wear, races = tyres.race_wear(_race())
    w = wear.set_index("tyre")["wear"]
    assert w["MEDIUM"] == pytest.approx(0.08, abs=0.005)
    assert w["HARD"] == pytest.approx(0.03, abs=0.005)
    assert races["fuel"].iloc[0] == pytest.approx(-0.06, abs=0.005)


def test_walk_forward_learns_from_earlier_seasons_only():
    rows = []
    for season in (2020, 2021, 2022):
        for r in range(20):
            p = 0.02 + 0.01 * r
            rows.append(
                {"season": season, "round": r, "event": f"{season}-{r}", "tyre": "MEDIUM",
                 "wear": p if season < 2022 else 0.39,
                 "practice": p + tyres.FUEL_TYPICAL, "last": np.nan}
            )  # fmt: skip
    p = tyres.walk_forward(pd.DataFrame(rows), [2022])
    # 2022's own wear (0.39 everywhere) never reaches its predictions
    assert p["predicted"].max() < 0.3
    assert p["w_practice"].iloc[0] > 0.5  # practice tracks the wear it was fitted on
