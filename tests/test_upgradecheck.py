import pytest

pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from f1telemetry.models import upgradecheck  # noqa: E402


def test_a_step_forward_after_parts_is_called_worked():
    rng = np.random.default_rng(0)
    rows = []
    for team in "ABCD":
        for r in range(1, 21):
            step = -0.01 if (team == "A" and r >= 10) else 0.0
            rows.append(
                {"season": 2024, "round": r, "event": f"2024-{r:02d}", "team": team,
                 "race_delta": step + rng.normal(0, 0.001),
                 "quali_gap": 0.01 + step + rng.normal(0, 0.001)}
            )  # fmt: skip
    ch = upgradecheck.changes(pd.DataFrame(rows))
    parts = pd.DataFrame(
        {"season": [2024], "round": [10], "team": ["A"], "parts": [4], "areas": ["floor"]}
    )
    d = upgradecheck.check(ch, parts)
    row = d[(d["team"] == "A") & (d["round"] == 10)].iloc[0]
    assert row["verdict"] == "worked"
    assert (d[d["parts"] == 0]["verdict"] == "no parts").all()
