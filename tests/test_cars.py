import pytest

pd = pytest.importorskip("pandas")

from f1telemetry.processing.cars import KINDS, add_shape  # noqa: E402


def test_a_fast_and_a_slow_car_with_the_same_strengths_share_a_shape():
    profile = pd.DataFrame(
        {
            "team_top_speed_delta": [1.0, -1.0, 1.0],
            **{f"team_{k}_delta": [1.0, -1.0, -1.0] for k in KINDS},
            **{f"track_{k}_share": [0.5, 0.5, 0.5] if k == "slow" else [0.25] * 3 for k in KINDS},
        },
        index=["fast", "slow", "straight_line"],
    )
    shape = add_shape(profile)
    # Quicker or slower everywhere by the same margin: no shape at all.
    assert shape.loc[["fast", "slow"], "team_top_speed_shape"].abs().max() == pytest.approx(0)
    # Quick on the straights only: top speed stands out, the corners fall below.
    assert shape.loc["straight_line", "team_top_speed_shape"] == pytest.approx(1.299, abs=1e-3)
    assert shape.loc["straight_line", "team_slow_shape"] == pytest.approx(-0.433, abs=1e-3)
    assert shape.loc["straight_line", "team_shape_fit"] == pytest.approx(-0.433, abs=1e-3)
