import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

from f1telemetry.ingestion.backfill import MARKER  # noqa: E402
from f1telemetry.processing.layouts import (  # noqa: E402
    ERGAST_RACES,
    Measurement,
    assign_layout,
    braking_zones,
    build_layouts,
    ergast_races,
    lap_length_m,
    shape_difference_m,
    trace_pieces,
)


def oval(straight_m, radius_m=100.0, step_m=1.0):
    """A stadium-shaped track: two straights joined by half circles."""
    pts = []
    for s in np.arange(0, straight_m, step_m):
        pts.append((s, -radius_m))
    for a in np.arange(-np.pi / 2, np.pi / 2, step_m / radius_m):
        pts.append((straight_m + radius_m * np.cos(a), radius_m * np.sin(a)))
    for s in np.arange(straight_m, 0, -step_m):
        pts.append((s, radius_m))
    for a in np.arange(np.pi / 2, 3 * np.pi / 2, step_m / radius_m):
        pts.append((radius_m * np.cos(a), radius_m * np.sin(a)))
    return np.array(pts)


def measurement(outline, length):
    return Measurement("x", length, 90000, 60.0, 4, 320.0, outline, [outline])


def test_lap_length_and_braking_zones():
    t = np.arange(0, 10001, 250, dtype=float)  # 10 s at 4 Hz
    assert lap_length_m(t, np.full(len(t), 360.0), 0, 10000) == pytest.approx(1000)
    brake = np.zeros(len(t), bool)
    brake[4:8] = brake[9:11] = True  # released for 250 ms: still one zone
    brake[30:34] = True
    assert braking_zones(t, brake) == 2


def test_trace_is_split_at_gaps():
    pts = np.array([[0, 0], [20, 0], [40, 0], [200, 0], [220, 0]], float)
    pieces = trace_pieces(pts)
    assert len(pieces) == 2 and len(pieces[0]) == 40  # no line drawn across the gap


def test_shape_difference_ignores_shifts_but_sees_a_changed_corner():
    track = oval(500)
    assert shape_difference_m(track, track + [250.0, -80.0]) < 1
    changed = track.copy()
    corner = changed[:, 0] > 500
    changed[corner, 0] = 500 + (changed[corner, 0] - 500) * 1.5  # a longer hairpin
    assert shape_difference_m(track, changed) > 20


def test_assign_layout_versions_and_going_back():
    layouts = []
    a, b = measurement(oval(500), 1628), measurement(oval(800), 2228)
    first, _ = assign_layout(layouts, "bahrain", a)
    second, _ = assign_layout(layouts, "bahrain", b)
    back, shape = assign_layout(layouts, "bahrain", measurement(oval(500) + 5, 1630))
    assert (first.layout_id, second.layout_id, back.layout_id) == (
        "bahrain-1",
        "bahrain-2",
        "bahrain-1",
    )
    assert shape < 1
    other, _ = assign_layout(layouts, "sakhir_other", a)
    assert other.layout_id == "sakhir_other-1"


def test_ergast_races_are_saved_in_the_raw_zone(tmp_path):
    calls = []

    def get(path, limit):
        calls.append(path)
        circuit = {"circuitId": "monza", "circuitName": "Monza", "Location": {}}
        return {
            "RaceTable": {"Races": [{"round": "1", "raceName": "Italian GP", "Circuit": circuit}]}
        }

    assert ergast_races(2018, tmp_path, get)[0]["circuitId"] == "monza"
    assert ergast_races(2018, tmp_path, get)[0]["round"] == 1
    assert calls == ["2018.json"]


def write_event(raw, curated, season, rnd, track, speed_kph=200.0):
    """A qualifying session with three drivers lapping a track at constant speed."""
    sid = f"{season}-{rnd:02d}-Q"
    d = raw / f"season={season}" / f"event=round-{rnd}" / "session=Q"
    d.mkdir(parents=True)
    (d / MARKER).write_text(
        json.dumps({"season": season, "round": rnd, "event": f"Round {rnd}", "code": "Q"})
    )
    v = speed_kph / 3.6
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(track, axis=0).T))]
    lap_ms = int(along[-1] / v * 1000)
    t = np.arange(0, lap_ms, 250)
    laps, car, pos = [], [], []
    for n in ("1", "2", "3"):
        laps.append(
            {
                "driver_number": n,
                "lap_time_ms": lap_ms,
                "is_accurate": True,
                "deleted": False,
                "lap_start_ms": 0,
                "lap_end_ms": lap_ms,
                "source": "f1",
            }
        )
        car += [
            {
                "driver_number": n,
                "session_time_ms": int(x),
                "speed_kph": speed_kph,
                "throttle_pct": 100.0,
                "brake": False,
            }
            for x in t
        ]
        dist = t / 1000 * v
        xs, ys = np.interp(dist, along, track[:, 0]), np.interp(dist, along, track[:, 1])
        pos += [
            {
                "driver_number": n,
                "session_time_ms": int(x),
                "status": "OnTrack",
                "x": xx * 10,
                "y": yy * 10,
            }
            for x, xx, yy in zip(t, xs, ys, strict=True)
        ]
    for table, rows in (("laps", laps), ("car_samples", car), ("track_positions", pos)):
        out = curated / table / f"season={season}" / "session_type=qualifying"
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(out / f"{sid}.parquet")


def test_build_layouts_end_to_end(tmp_path):
    raw, curated = tmp_path / "raw", tmp_path / "curated"
    write_event(raw, curated, 2018, 1, oval(500))
    write_event(raw, curated, 2019, 1, oval(500))
    write_event(raw, curated, 2019, 2, oval(900))  # same circuit, a longer layout
    for season, rounds in ((2018, [1]), (2019, [1, 2])):
        races = [
            {
                "round": r,
                "race": "GP",
                "circuitId": "bahrain",
                "circuitName": "Bahrain",
                "Location": {"lat": "26.0", "long": "50.5", "country": "Bahrain"},
            }
            for r in rounds
        ]
        (raw / f"season={season}" / ERGAST_RACES).write_text(json.dumps(races))

    frames = build_layouts(raw, curated)
    events = frames["event_layouts"]
    assert events["layout_id"].tolist() == ["bahrain-1", "bahrain-1", "bahrain-2"]
    layouts = frames["layouts"].set_index("layout_id")
    assert layouts.loc["bahrain-1", "seasons"] == "2018,2019"
    assert layouts.loc["bahrain-1", "length_m"] == pytest.approx(1628, abs=5)
    assert layouts.loc["bahrain-2", "full_throttle_pct"] == 100
    assert frames["circuits"]["circuit_type"].tolist() == ["permanent"]

    assert (curated / "layout_outlines" / "layout_outlines.parquet").exists()


def test_circuit_types():
    from f1telemetry.processing.layouts import circuit_type

    assert [circuit_type(c) for c in ("monaco", "vegas", "villeneuve", "silverstone")] == [
        "street",
        "street",
        "semi_street",
        "permanent",
    ]
