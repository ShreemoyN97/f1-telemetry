from f1telemetry.ingestion import ergast

RESULTS = {
    "total": "1",
    "RaceTable": {
        "Races": [
            {"Results": [{"number": "7", "Driver": {"driverId": "raikkonen", "code": "RAI"}}]}
        ]
    },
}


def fake_get(path, limit, offset):
    if path.endswith("results.json"):
        return RESULTS
    if path.endswith("laps.json"):
        laps = [
            {
                "number": str(n),
                "Timings": [{"driverId": "raikkonen", "position": "1", "time": "1:25.123"}],
            }
            for n in range(1, 151)
        ]
        return {"total": "150", "RaceTable": {"Races": [{"Laps": laps[offset : offset + limit]}]}}
    if path.endswith("pitstops.json"):
        return {
            "total": "1",
            "RaceTable": {
                "Races": [
                    {
                        "PitStops": [
                            {
                                "driverId": "raikkonen",
                                "lap": "20",
                                "stop": "1",
                                "time": "14:02:01",
                                "duration": "22.456",
                            }
                        ]
                    }
                ]
            },
        }
    raise AssertionError(path)


def test_lap_time_ms():
    assert ergast.lap_time_ms("1:25.123") == 85123
    assert ergast.lap_time_ms("22.456") == 22456
    assert ergast.lap_time_ms("") is None


def test_race_laps_pages_and_maps_drivers():
    rows = ergast.race_laps(2018, 14, get=fake_get)
    assert len(rows) == 150  # two pages of 100
    assert rows[0] == {
        "DriverId": "raikkonen",
        "DriverNumber": "7",
        "Driver": "RAI",
        "LapNumber": 1,
        "Position": 1,
        "LapTimeMs": 85123,
        "Source": "ergast",
    }


def test_race_pit_stops():
    [stop] = ergast.race_pit_stops(2018, 14, get=fake_get)
    assert (stop["Driver"], stop["Lap"], stop["Stop"], stop["DurationMs"]) == ("RAI", 20, 1, 22456)
