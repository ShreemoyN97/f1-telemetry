import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from f1telemetry.models import qualifying  # noqa: E402


def _table():
    rows = []
    rng = np.random.default_rng(1)
    for season in (2020, 2021, 2022):
        for r in range(1, 11):
            for i, team in enumerate("ABCDE"):
                base = 0.004 * i
                rows.append(
                    {"season": season, "round": r, "event": f"{season}-{r:02d}", "team": team,
                     "gap": base + (0.05 if season == 2022 else 0),
                     "last_practice": base + rng.normal(0, 0.001), "practice": base,
                     "sq": np.nan, "form": base}
                )  # fmt: skip
    return pd.DataFrame(rows)


def test_form_uses_only_earlier_races():
    q = pd.DataFrame(
        {"event": ["e1", "e2", "e3"], "team": "A", "season": 2020, "round": [1, 2, 3],
         "gap": [0.01, 0.02, 0.99]}
    )  # fmt: skip
    f = qualifying._form(q)
    assert ("e1", "A") not in f
    assert f[("e2", "A")] == pytest.approx(0.01)
    assert f[("e3", "A")] < 0.02


def test_walk_forward_keeps_the_order_and_never_sees_its_own_season():
    p = qualifying.walk_forward(_table(), [2022])
    # 2022's gaps all carry +0.05 that earlier seasons never had
    assert p["predicted"].max() < 0.04
    o = qualifying.order_scores(p)
    assert o["predicted_rho"].mean() > 0.9
