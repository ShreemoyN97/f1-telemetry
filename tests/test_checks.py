import pytest

pd = pytest.importorskip("pandas")

from f1telemetry.processing import checks  # noqa: E402


def lap(n, **values):
    row = {
        "session_id": "2023-01-R",
        "season": 2023,
        "driver_number": 1,
        "driver": "VER",
        "team": "Red Bull Racing",
        "lap_number": n,
        "lap_time_ms": 95_000,
        "sector1_ms": 30_000,
        "sector2_ms": 40_000,
        "sector3_ms": 25_000,
        "lap_start_ms": n * 95_000,
        "track_status": "1",
        "clean": True,
        "ratio": 1.05,
    }
    return {**row, **values}


def test_a_tidy_race_passes_the_lap_checks():
    laps = pd.DataFrame([lap(1, clean=False), lap(2), lap(3)])
    for name in [
        "duplicate laps",
        "sectors don't add up to the lap",
        "laps out of order",
        "lap 1 counted as clean",
        "first lap after a neutralisation counted as clean",
        "clean laps over 20% off pole",
    ]:
        assert checks.CHECKS[name](laps).empty, name


def test_each_lap_check_finds_its_problem():
    laps = pd.DataFrame(
        [
            lap(1),  # lap 1 counted as clean
            lap(2, sector3_ms=26_000),  # sectors a second over the lap time
            lap(3, track_status="4", clean=False),  # safety car
            lap(4, lap_start_ms=1),  # restart, and starts before lap 3
            lap(5, ratio=1.4),
            lap(5, ratio=1.4),
        ]
    )
    assert checks.clean_start_laps(laps)["lap_number"].tolist() == [1]
    assert checks.sectors_dont_add_up(laps)["lap_number"].tolist() == [2]
    assert checks.clean_restart_laps(laps)["lap_number"].tolist() == [4]
    assert checks.laps_out_of_order(laps)["lap_number"].tolist() == [4]
    assert checks.duplicate_laps(laps)["lap_number"].tolist() == [5, 5]
    assert len(checks.slow_clean_laps(laps)) == 2


def test_team_and_driver_checks():
    laps = pd.DataFrame(
        [
            lap(n, driver=d, driver_number=i)
            for i, d in enumerate(["VER", "PER", "RIC"])
            for n in (1, 2)
        ]
    )
    assert set(checks.teams_with_extra_drivers(laps)["driver"]) == {"VER", "PER", "RIC"}
    assert len(checks.drivers_with_few_laps(laps)) == 6
    assert len(checks.seasons_without_ten_teams(laps)) == 6


def test_the_report_counts_every_check():
    report = checks.run_checks(pd.DataFrame([lap(1), lap(2)]))
    assert list(report["check"]) == list(checks.CHECKS)
    assert report.loc[report["check"] == "lap 1 counted as clean", "laps"].item() == 1
