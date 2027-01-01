import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
import pyarrow.dataset as ds  # noqa: E402

from f1telemetry.ingestion.backfill import MARKER  # noqa: E402
from f1telemetry.processing.curate import SCHEMAS, curate_season, era, write_seasons  # noqa: E402

td = pd.to_timedelta


def raw_race(root, laps=True, ergast=False):
    d = root / "season=2018" / "event=british-grand-prix" / "session=R"
    d.mkdir(parents=True)
    if laps:
        pd.DataFrame(
            {
                "Time": td([95, 186, 290, 380], unit="s"),
                "Driver": ["VET", "VET", "VET", "VET"],
                "DriverNumber": ["5"] * 4,
                "LapTime": td([95, 91, 104, 90], unit="s"),
                "LapNumber": [1.0, 2.0, 3.0, 4.0],
                "Stint": [1.0, 1.0, 1.0, 2.0],
                "PitOutTime": [pd.NaT, pd.NaT, pd.NaT, td(292, unit="s")],
                "PitInTime": [pd.NaT, pd.NaT, td(268, unit="s"), pd.NaT],
                **{f"Sector{i}Time": td([30] * 4, unit="s") for i in (1, 2, 3)},
                **{f"Speed{k}": [300.0] * 4 for k in ("I1", "I2", "FL", "ST")},
                "IsPersonalBest": [False, True, False, True],
                "Compound": ["SOFT", "SOFT", "SOFT", "MEDIUM"],
                "TyreLife": [1.0, 2.0, 3.0, 1.0],
                "FreshTyre": [True] * 4,
                "Team": ["Ferrari"] * 4,
                "LapStartTime": td([0, 95, 186, 290], unit="s"),
                "LapStartDate": pd.to_datetime(["2018-07-08 13:10"] * 4),
                "TrackStatus": ["1"] * 4,
                "Position": [1.0, 1.0, 2.0, 1.0],
                "Deleted": [False] * 4,
                "DeletedReason": [""] * 4,
                "IsAccurate": [False, True, False, True],
            }
        ).to_parquet(d / "laps.parquet")
    car = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2018-07-08 13:10:00.00", "2018-07-08 13:10:00.25"] * 2, format="ISO8601"
            ),
            "RPM": [11000.0, 11500.0] * 2,
            "Speed": [280.0, 6536.0] * 2,
            "nGear": [7, 128] * 2,
            "Throttle": [100.0, 104.0] * 2,
            "Brake": [False, False] * 2,
            "DRS": [0, 12] * 2,
            "SessionTime": td([1.0, 1.25] * 2, unit="s"),
            "DriverNumber": ["5"] * 4,  # the same two samples twice
        }
    )
    car.to_parquet(d / "car_data.parquet")
    pd.DataFrame(
        {
            "DriverNumber": ["5"],
            "Abbreviation": ["VET"],
            "DriverId": ["vettel"],
            "FullName": ["Sebastian Vettel"],
            "TeamName": ["Ferrari"],
            "TeamId": ["ferrari"],
            "TeamColor": ["DC0000"],
            "GridPosition": [2.0],
            "Position": [1.0],
            "ClassifiedPosition": ["1"],
            "Status": ["Finished"],
            "Points": [25.0],
            "Laps": [4.0],
            **{q: [pd.NaT] for q in ("Q1", "Q2", "Q3")},
        }
    ).to_parquet(d / "results.parquet")
    record = {
        "season": 2018,
        "round": 10,
        "event": "British Grand Prix",
        "location": "Silverstone",
        "country": "Great Britain",
        "session": "Race",
        "code": "R",
        "start_utc": "2018-07-08T13:10:00",
        "path": str(d),
        "missing": [] if laps else ["laps"],
        "fetched_at": "2026-12-28T19:00:00+00:00",
    }
    if ergast:
        pd.DataFrame(
            {
                "DriverNumber": ["5"] * 3,
                "Driver": ["VET"] * 3,
                "LapNumber": [1, 2, 3],
                "Position": [1, 1, 2],
                "LapTimeMs": [95000, 91000, 104000],
            }
        ).to_parquet(d / "laps_ergast.parquet")
        pd.DataFrame(
            {
                "DriverNumber": ["5"],
                "Driver": ["VET"],
                "Lap": [2],
                "Stop": [1],
                "DurationMs": [23500],
            }
        ).to_parquet(d / "pit_stops_ergast.parquet")
        record["supplements"] = {"laps_ergast": 3, "pit_stops_ergast": 1}
    (d / MARKER).write_text(json.dumps(record))
    return d


def read(out, name):
    return ds.dataset(out / name, format="parquet", partitioning="hive").to_table()


def test_curates_a_race_with_fixed_schemas(tmp_path):
    raw_race(tmp_path / "raw")
    out = tmp_path / "curated"
    report = curate_season(2018, tmp_path / "raw", out)
    assert report == {"season": 2018, "built": 1, "unchanged": 0, "failed": []}

    laps = read(out, "laps")
    assert laps.schema.field("lap_time_ms").type == SCHEMAS["laps"].field("lap_time_ms").type
    laps = laps.to_pandas()
    assert laps["lap_time_ms"].tolist() == [95000, 91000, 104000, 90000]
    assert set(laps["session_id"]) == {"2018-10-R"}
    assert laps["session_type"].iloc[0] == "race" and laps["season"].iloc[0] == 2018

    stints = read(out, "stints").to_pandas()
    assert stints[["compound", "first_lap", "last_lap"]].values.tolist() == [
        ["SOFT", 1, 3],
        ["MEDIUM", 4, 4],
    ]
    [stop] = read(out, "pit_stops").to_pylist()
    assert (stop["lap"], stop["pit_lane_ms"], stop["source"]) == (3, 24000, "f1")

    car = read(out, "car_samples").to_pandas()
    assert car["session_time_ms"].tolist() == [1000, 1250]  # duplicates dropped
    glitch = car.iloc[1]  # gear 128, 6536 km/h and throttle 104 are not real readings
    assert (
        pd.isna(glitch["gear"]) and pd.isna(glitch["speed_kph"]) and pd.isna(glitch["throttle_pct"])
    )
    assert car["gear"].iloc[0] == 7 and car["drs_open"].tolist() == [False, True]
    [driver] = read(out, "drivers").to_pylist()
    assert (driver["team_colour"], driver["position"]) == ("#DC0000", 1)


def test_unchanged_sessions_are_skipped_and_refetches_rebuilt(tmp_path):
    d = raw_race(tmp_path / "raw")
    out = tmp_path / "curated"
    curate_season(2018, tmp_path / "raw", out)
    assert curate_season(2018, tmp_path / "raw", out)["unchanged"] == 1
    record = json.loads((d / MARKER).read_text())
    (d / MARKER).write_text(json.dumps({**record, "fetched_at": "2026-12-29T00:00:00+00:00"}))
    assert curate_season(2018, tmp_path / "raw", out)["built"] == 1


def test_race_without_f1_laps_uses_ergast(tmp_path):
    raw_race(tmp_path / "raw", laps=False, ergast=True)
    out = tmp_path / "curated"
    curate_season(2018, tmp_path / "raw", out)
    laps = read(out, "laps").to_pandas()
    assert set(laps["source"]) == {"ergast"} and laps["sector1_ms"].isna().all()
    stints = read(out, "stints").to_pandas()
    assert stints[["first_lap", "last_lap"]].values.tolist() == [[1, 2], [3, 3]]
    assert read(out, "pit_stops").to_pylist()[0]["pit_lane_ms"] == 23500
    assert read(out, "sessions").to_pylist()[0]["laps_source"] == "ergast"


def test_seasons_and_eras(tmp_path):
    for year in (2018, 2022, 2026):
        (tmp_path / "raw" / f"season={year}").mkdir(parents=True)
    table = write_seasons(tmp_path / "raw", tmp_path / "curated")
    assert table.to_pydict() == {
        "season": [2018, 2022, 2026],
        "era": ["2018-2021", "2022-2025", "2026-"],
    }
    assert era(2021) == "2018-2021"
