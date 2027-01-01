import pytest

np = pytest.importorskip("numpy")  # the model extra; CI's dev extra skips these tests
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from f1telemetry.models import teams as tm  # noqa: E402


def _teams():
    rows = []
    for season in (2023, 2024):
        for rnd in range(1, 6):
            for i, team in enumerate(["ferrari", "mclaren", "williams"]):
                rows.append(
                    {
                        "season": season,
                        "round": rnd,
                        "team": team,
                        "team_gap_pct": i - 1 + 0.1 * rnd,
                        "reference_ms": 90_000.0,
                        "event": f"{season}-{rnd:02d}",
                        "team_quali_gap": i * 0.3,
                    }
                )
    return pd.DataFrame(rows)


def test_form_uses_only_earlier_races():
    t = tm.add_form(_teams())
    w = t[t["team"] == "williams"].set_index(["season", "round"])
    assert np.isnan(w.loc[(2023, 1), "form_last"])  # nothing before the first race
    assert w.loc[(2024, 3), "form_last"] == pytest.approx(w.loc[(2024, 2), "team_gap_pct"])
    assert w.loc[(2024, 3), "form_season"] == pytest.approx(
        w.loc[[(2024, 1), (2024, 2)], "team_gap_pct"].mean()
    )
    assert w.loc[(2024, 1), "form_prev_season"] == pytest.approx(w.loc[2023, "team_gap_pct"].mean())


def test_ridge_parts_add_up_to_the_prediction():
    t = tm.add_form(_teams())
    cols = ["team_quali_gap", "form_season", "form_prev_season"]
    model = tm.Ridge(alpha=1.0).fit(t[cols], t["team_gap_pct"])
    parts = model.contributions(t[cols])
    assert np.allclose(parts.sum(axis=1), model.predict(t[cols]))
    assert parts["car"].eq(0).all()  # no car columns given


def test_walk_forward_trains_only_on_earlier_races():
    t = tm.add_form(_teams())
    p = tm.walk_forward(t, ["team_quali_gap", "form_season"], [2024], tm.Ridge, min_train_races=3)
    assert set(p["season"]) == {2024} and len(p) == 15
    assert tm.score(p)["rows"] == 15


def test_team_layer_reaches_every_lap_of_the_team():
    from f1telemetry.models.pace import FEATURE_SETS

    t = _teams()
    laps = t.loc[t.index.repeat(12)].assign(
        team=lambda d: d["team"].map(
            {"ferrari": "Ferrari", "mclaren": "McLaren", "williams": "Williams"}
        ),
        ratio=lambda d: 1 + d["team_gap_pct"] / 100,
        clean_racing=True,
    )
    out = tm.add_to_laps(laps)
    assert len(out) == len(laps)
    later = out[(out["season"] == 2024) & (out["team"] == "Williams")]
    assert later["team_form_prev_season"].notna().all()
    assert set(tm.LAP_FEATURES) <= set(FEATURE_SETS["pre_race_anchored_cars_team"])


def _race(session="2024-01-R", season=2024, rnd=1, quick="AAA"):
    rows = []
    for driver, offset in (("AAA", 0), ("BBB", 500)):
        for lap in range(1, 9):
            start = 1_000 + (lap - 1) * 90_000 + offset
            ratio = 1.0 + (0.0 if driver == quick else 0.01) + lap * 0.001
            rows.append(
                {
                    "session_id": session,
                    "season": season,
                    "round": rnd,
                    "team": "Ferrari",
                    "driver": driver,
                    "lap_number": lap,
                    "lap_start_ms": start,
                    "lap_end_ms": start + 90_000,
                    "ratio": ratio,
                    "clean": lap > 1,
                    "clean_racing": lap > 1,
                    "tyre_life_laps": lap,
                    "compound_rank": 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_teammate_laps_come_only_from_laps_already_finished():
    live = tm.mate_live(_race()).set_index(["driver", "lap_number"])
    # AAA's lap 3 starts at 181,000 ms; BBB's lap 2 ends at 181,500, so isn't done yet.
    assert np.isnan(live.loc[("AAA", 2), "mate_last_ratio"])
    assert np.isnan(live.loc[("AAA", 3), "mate_last_ratio"])
    assert live.loc[("AAA", 4), "mate_last_ratio"] == pytest.approx(1.012)  # BBB's lap 2


def test_teammate_rating_uses_earlier_races_only():
    laps = pd.concat([_race("2024-01-R", rnd=1), _race("2024-02-R", rnd=2, quick="BBB")])
    rating = tm.mate_rating(laps).set_index(["session_id", "driver"])
    assert np.isnan(rating.loc[("2024-01-R", "AAA"), "driver_mate_gap_season"])
    # At race 2, AAA's rating is race 1 only, where AAA was about 1% quicker.
    assert rating.loc[("2024-02-R", "AAA"), "driver_mate_gap_season"] == pytest.approx(
        -0.99, abs=0.02
    )


def test_only_in_race_sets_get_the_teammates_live_laps():
    from f1telemetry.models.pace import FEATURE_SETS

    assert not set(tm.MATE_LIVE) & set(FEATURE_SETS["pre_race_anchored_cars_mate"])
    assert set(tm.MATE_LIVE) <= set(FEATURE_SETS["in_race_context_mate"])
