import pytest

pd = pytest.importorskip("pandas")

from f1telemetry.processing.tags import tag_session  # noqa: E402

START = pd.Timestamp("2021-12-12 13:00", tz="UTC")


def race(rows):
    """rows: (driver, lap, lap start in s, lap time in s, track status, position)."""
    laps = []
    for driver, lap, start_s, time_s, status, position in rows:
        laps.append(
            {
                "session_id": "2021-22-R",
                "driver_number": driver,
                "driver": f"D{driver}",
                "lap_number": lap,
                "lap_start_ms": int(start_s * 1000),
                "lap_start_utc": START + pd.Timedelta(seconds=start_s),
                "lap_time_ms": int(time_s * 1000),
                "track_status": status,
                "position": position,
                "pit_in_ms": None,
                "pit_out_ms": None,
                "compound": "HARD",
                "deleted": False,
                "stint": 1,
            }
        )
    return pd.DataFrame(laps)


def test_race_laps_get_flags_gaps_and_restarts():
    laps = race(
        [
            ("44", 1, 0.0, 90, "1", 1),
            ("33", 1, 0.2, 90, "1", 2),
            ("44", 2, 90.0, 120, "4", 1),  # safety car
            ("33", 2, 90.5, 120, "4", 2),
            ("44", 3, 210.0, 85, "1", 1),  # restart
            ("33", 3, 210.4, 85, "1", 2),
            ("44", 4, 295.0, 85, "1", 2),
            ("33", 4, 298.0, 85, "1", 1),  # passed, then 3 s clear
        ]
    )
    rc = pd.DataFrame(
        {
            "flag": ["BLUE"],
            "driver_number": ["33"],
            "utc": [START + pd.Timedelta(seconds=250)],
        }
    )
    tags = tag_session(laps, rc, "race").set_index(["driver_number", "lap_number"])
    assert tags.loc[("44", 1), "start_lap"] and not tags.loc[("44", 2), "start_lap"]
    assert tags.loc[("33", 2), "safety_car"] and not tags.loc[("33", 2), "green"]
    assert tags.loc[("33", 3), "restart_lap"] and not tags.loc[("33", 4), "restart_lap"]
    assert tags.loc[("33", 3), "gap_ahead_s"] == pytest.approx(0.4)
    assert tags.loc[("33", 3), "traffic"] and tags.loc[("33", 3), "fighting"]
    assert tags.loc[("33", 4), "clear_air"]
    assert tags.loc[("33", 4), "positions_gained"] == 1
    assert tags.loc[("33", 3), "blue_flag"] and not tags.loc[("44", 3), "blue_flag"]
    assert tags.loc[("44", 4), "clear_racing"]
    assert not tags.loc[("33", 3), "clear_racing"]  # restart, traffic and a blue flag
    # One condition per lap, the most disruptive: the restart outranks the traffic.
    assert tags.loc[("33", 2), "lap_condition"] == "safety_car"
    assert tags.loc[("33", 3), "lap_condition"] == "restart"
    assert tags.loc[("44", 4), "lap_condition"] == "clear_air"
    assert tags.loc[("44", 1), "lap_condition"] == "start"


def test_qualifying_laps_get_a_kind():
    laps = race(
        [
            ("1", 1, 0, 120, "1", 1),
            ("1", 2, 120, 80.0, "1", 1),
            ("1", 3, 200, 110, "1", 1),
            ("1", 4, 310, 80.5, "1", 1),
            ("1", 5, 390, 100, "1", 1),
        ]
    )
    laps.loc[0, "pit_out_ms"] = 1
    laps.loc[4, "pit_in_ms"] = 1
    tags = tag_session(laps.assign(session_id="2021-22-Q"), None, "qualifying")
    assert tags["lap_kind"].tolist() == ["out", "hot", "cool_down", "hot", "in"]
    assert not tags["clear_racing"].any() and tags["positions_gained"].isna().all()
