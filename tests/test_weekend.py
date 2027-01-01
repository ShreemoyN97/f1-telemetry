import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from f1telemetry.models import weekend  # noqa: E402


def test_form_uses_only_earlier_races():
    races = pd.DataFrame(
        {"season": 2025, "round": [1, 2, 3, 4], "event": ["a", "b", "c", "d"],
         "team": "T", "team_delta": [0.01, 0.02, 0.03, 0.99], "field_ratio": 1.07}
    )  # fmt: skip
    f = weekend.form(races).set_index("event")
    assert np.isnan(f.loc["a", "form"])  # nothing before the first race
    assert f.loc["b", "form"] == pytest.approx(0.01)
    # round 4's own 0.99 never counts for round 4
    want = np.average([0.03, 0.02, 0.01], weights=weekend.FORM_DECAY ** np.arange(3))
    assert f.loc["d", "form"] == pytest.approx(want)


def test_blend_learns_from_earlier_seasons_only():
    rng = np.random.default_rng(0)
    rows = []
    for season in (2020, 2021, 2022):
        for _i in range(200):
            truth = rng.normal(0, 0.01)
            rows.append(
                {"season": season, "after": "FP3", "sprint_weekend": False,
                 "form": truth + rng.normal(0, 0.01), "longrun": np.nan,
                 "onelap": truth + rng.normal(0, 0.003), "sprint": np.nan,
                 "team_delta": truth if season < 2022 else 9.0}
            )  # fmt: skip
    preds, weights = weekend.walk_forward(pd.DataFrame(rows), [2022])
    w = weights.iloc[0]
    assert w["onelap"] > 0.5  # the sharper evidence wins over history
    # 2022's absurd targets were never seen: predictions stay near the evidence
    assert preds["predicted"].abs().max() < 0.1
