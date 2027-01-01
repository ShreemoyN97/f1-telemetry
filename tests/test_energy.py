import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from f1telemetry.processing import energy  # noqa: E402


def _lap_samples(lap_start, clipping):
    """One lap of 40 samples at full throttle in 8th gear, 250 ms apart; the second
    half loses speed when clipping."""
    t = lap_start + np.arange(40) * 250
    speed = np.r_[np.linspace(250, 300, 20), np.linspace(300, 290 if clipping else 310, 20)]
    return pd.DataFrame(
        {
            "driver_number": "1",
            "session_time_ms": t,
            "speed_kph": speed,
            "throttle_pct": 100.0,
            "gear": 8,
        }
    )


def test_clip_share_counts_full_throttle_samples_losing_speed():
    laps = pd.DataFrame(
        {
            "session_id": "2026-01-R",
            "driver_number": "1",
            "driver": "AAA",
            "lap_number": [1, 2],
            "lap_start_ms": [0, 20_000],
            "lap_end_ms": [20_000, 40_000],
        }
    )
    samples = pd.concat([_lap_samples(0, False), _lap_samples(20_000, True)])
    clip = energy.lap_clipping(laps, samples).set_index("lap_number")["clip_share"]
    assert clip[1] == 0.0
    assert clip[2] == pytest.approx(19 / 40, abs=0.03)
