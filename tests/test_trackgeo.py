import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from f1telemetry.ingestion.weather import wind_along  # noqa: E402
from f1telemetry.processing import trackgeo as tg  # noqa: E402


def _oval():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    # A lopsided lap, so no turn of it looks like another.
    return np.column_stack([600 * np.cos(t) + 150 * np.cos(2 * t), 250 * np.sin(t)])


def test_fit_finds_the_turn_and_shift():
    lap = _oval()
    angle = np.radians(70)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    mapped = lap @ rot.T + [1200.0, -300.0]
    noise = np.random.default_rng(0).normal(0, 0.5, mapped.shape)
    fitted = tg.fit(lap, mapped + noise)
    assert fitted["median_gap_m"] < 2
    assert np.allclose(tg.apply(fitted, lap), mapped, atol=3)


def test_local_metres_round_trip():
    xy = tg.to_local([45.62, 45.61], [9.28, 9.29], 45.6156, 9.2811)
    lat, lon = tg.to_latlon(xy, 45.6156, 9.2811)
    assert np.allclose(lat, [45.62, 45.61]) and np.allclose(lon, [9.28, 9.29])


def test_headings_and_wind():
    north_then_east = np.array([[0, 0], [0, 10], [10, 10]], float)
    assert tg.headings(north_then_east)[:2].tolist() == pytest.approx([0, 90])
    head, cross = wind_along([0, 90, 180], 0, 5.0)  # a 5 m/s wind from the north
    assert head.tolist() == pytest.approx([5, 0, -5], abs=1e-9)
    assert cross.tolist() == pytest.approx([0, 5, 0], abs=1e-9)


def test_lap_weather_comes_from_readings_before_the_lap(tmp_path):
    pd = pytest.importorskip("pandas")
    from f1telemetry.ingestion.weather import add_lap_weather

    def put(name, frame):
        (tmp_path / name).mkdir()
        frame.to_parquet(tmp_path / name / "part.parquet", index=False)

    # A track running north, then south: two sectors, one each way.
    put(
        "track_geo",
        pd.DataFrame(
            {
                "layout_id": "x-1",
                "point": range(4),
                "sector": [1, 1, 2, 2],
                "heading_deg": [0.0, 0.0, 180.0, 180.0],
            }
        ),
    )
    put("event_layouts", pd.DataFrame({"season": [2025], "round": [1], "layout_id": ["x-1"]}))
    put(
        "weather",
        pd.DataFrame(
            {
                "session_id": "2025-01-R",
                "session_time_ms": [0, 60_000],
                "wind_speed_ms": [2.0, 6.0],
                "wind_direction_deg": [0.0, 0.0],
                "session_type": "race",
            }
        ),
    )
    put(
        "weather_report",
        pd.DataFrame(
            {
                "season": 2025,
                "round": 1,
                "sector": 1,
                "time_utc": pd.to_datetime(["2025-03-16 05:00", "2025-03-16 05:15"], utc=True),
                "precipitation": [0.0, 0.4],
                "cloud_cover": [10.0, 90.0],
                "shortwave_radiation": [500.0, 50.0],
            }
        ),
    )
    laps = pd.DataFrame(
        {
            "session_id": "2025-01-R",
            "season": np.array([2025, 2025], dtype="int32"),
            "round": np.array([1, 1], dtype="int32"),
            "lap_start_ms": [30_000, 90_000],
            "lap_start_utc": pd.to_datetime(
                ["2025-03-16 05:00:30", "2025-03-16 05:16:00"], utc=True
            ),
        }
    )
    out = add_lap_weather(laps, tmp_path)
    # Wind from the north: against the car in sector 1, behind it in sector 2.
    assert out["headwind_s1_ms"].tolist() == pytest.approx([2.0, 6.0])
    assert out["headwind_s2_ms"].tolist() == pytest.approx([-2.0, -6.0])
    assert out["headwind_ms"].tolist() == pytest.approx([0.0, 0.0])
    assert out["rain_mm"].tolist() == pytest.approx([0.0, 0.4])
