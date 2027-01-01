import pytest

pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from f1telemetry.ingestion import puparts  # noqa: E402
from f1telemetry.processing import energymap  # noqa: E402


def _lap_samples():
    """One car, one 40 s lap at four samples a second: a straight that ends clipping,
    a lift, a braking zone, then part throttle out of the corner."""
    rows = []
    t = 1000
    for i in range(160):
        if i < 60:
            speed, throttle, brake, gear = 200 + i * 2, 100.0, False, 8
        elif i < 80:
            speed, throttle, brake, gear = 320 - (i - 60), 100.0, False, 8  # clipping
        elif i < 90:
            speed, throttle, brake, gear = 300 - (i - 80) * 2, 0.0, False, 8  # coast
        elif i < 110:
            speed, throttle, brake, gear = 280 - (i - 90) * 8, 0.0, True, 4
        else:
            speed, throttle, brake, gear = 120, 40.0, False, 3
        rows.append((1, t, float(speed), throttle, brake, gear))
        t += 250
    return pd.DataFrame(
        rows,
        columns=["driver_number", "session_time_ms", "speed_kph", "throttle_pct", "brake", "gear"],
    )


def _lap():
    return pd.DataFrame(
        {
            "driver_number": [1],
            "driver": ["AAA"],
            "lap_number": [5],
            "lap_start_ms": [1000],
            "lap_end_ms": [1000 + 160 * 250],
            "sector1_ms": [15000],
            "sector2_ms": [10000],
        }
    )


def test_states_and_sectors():
    labelled = energymap.label_session(_lap_samples(), _lap())
    states = labelled.set_index(labelled["session_time_ms"])["state"]
    assert (states.loc[1000 + 65 * 250 : 1000 + 78 * 250] == "clip").mean() > 0.8
    assert (states.loc[1000 + 82 * 250 : 1000 + 88 * 250] == "coast").all()
    assert (states.loc[1000 + 92 * 250 : 1000 + 108 * 250] == "brake").all()
    assert set(labelled["sector"]) == {1, 2, 3}
    totals = energymap.lap_energy(labelled).iloc[0]
    assert totals["clip_m"] > 0 and totals["coast_m"] > 0 and totals["brake_m"] > 0
    whole = totals[[f"{s}_m" for s in energymap.STATES]].sum()
    assert whole == pytest.approx(labelled["step_m"].sum(), rel=1e-6)


def test_feed_dropouts_are_not_braking():
    samples = _lap_samples()
    samples.loc[0:40, ["throttle_pct", "brake"]] = [float("nan"), True]
    labelled = energymap.label_session(samples, _lap())
    assert (labelled.iloc[:40]["state"] == "unknown").all()
    assert energymap.lap_energy(labelled).iloc[0]["brake_m"] < 300


def test_trend_uses_only_finished_laps():
    n = 12
    laps = pd.DataFrame(
        {
            "session_id": "2026-01-R",
            "driver": "AAA",
            "lap_number": range(2, 2 + n),
            "stint": 1,
        }
    )
    energy = laps[["session_id", "driver", "lap_number"]].assign(
        coast_m=[100.0] * 6 + [200.0] * (n - 6), clip_m=0.0, deploy_m=0.0, kind="R", team="T"
    )
    for k in (1, 2, 3):
        for s in ("clip", "coast", "brake"):
            energy[f"s{k}_{s}_m"] = 0.0
    table = laps.merge(energy, on=["session_id", "driver", "lap_number"])
    out = energymap.add_to_laps(laps, curated=None, energy=table)
    assert out["driver_last_coast_m"].iloc[1] == 100.0  # the previous lap
    assert out["driver_coast_trend"].iloc[:7].isna().all()  # too few finished laps
    assert out["driver_coast_trend"].iloc[-1] == pytest.approx(100.0)


def test_battery_age_counts_from_the_fia_tally():
    new = pd.DataFrame(
        {
            "season": 2026,
            "round": [4, 4, 9],
            "driver_number": [63, 63, 63],
            "element": ["ES", "CE", "ES"],
            "previously_used": [1, 1, 2],
        }
    )
    weekends = pd.DataFrame({"season": 2026, "round": [1, 3, 4, 6, 9], "driver_number": 63})
    ages = puparts.element_ages(new, weekends).set_index("round")
    assert ages.loc[1, "es_new"] == 1.0 and ages.loc[3, "races_since_es"] == 2.0
    assert ages.loc[4, "es_used"] == 2.0 and ages.loc[4, "pu_elements_new"] == 2.0
    assert ages.loc[6, "races_since_es"] == 2.0 and ages.loc[6, "es_new"] == 0.0
    assert ages.loc[9, "es_used"] == 3.0


def test_parse_new_elements():
    text = """TECHNICAL DELEGATE'S REPORT
The following driver is using a new energy store unit (ES) for the remainder:
Number Car Driver Previously used ES
63 Mercedes George Russell 1
The following driver is using a new control electronics unit (PU-CE) for the remainder:
Number Car Driver Previously used PU-CE
63 Mercedes George Russell 1
"""
    rows = puparts.parse_new(text)
    assert [r["element"] for r in rows] == ["ES", "CE"]
    assert rows[0]["driver_number"] == 63 and rows[0]["previously_used"] == 1


def test_synthetic_laps_are_learned_from_never_scored():
    from f1telemetry.models import synthetic

    laps = pd.DataFrame(
        {
            "season": [2025, 2026, 2026, 2026],
            "round": [20, 1, 2, 3],
            "event": "e",
            "driver": "AAA",
            "lap_number": [5, 5, 5, 5],
            "clean": True,
            "clean_racing": True,
            "ratio": [1.05, 1.06, 1.07, 1.08],
        }
    )
    real = synthetic.sample(laps, before_round=3, cols=["clean", "ratio"])
    assert len(real) == 2 and real["ratio"].max() == 1.07  # nothing from round 3 on
    table = synthetic.combine(laps, real.assign(clean=1, clean_racing=1))
    syn = table[table["synthetic"]]
    assert (syn["round"] == synthetic.SYNTHETIC_ROUND).all() and syn["clean"].all()
    assert not table[~table["synthetic"]]["round"].eq(0).any()


def test_synthetic_flags_come_back_from_text():
    from f1telemetry.models import synthetic

    laps = pd.DataFrame(
        {"season": [2026], "round": [1], "event": "e", "driver": "AAA", "lap_number": [3],
         "clean": [True], "clean_racing": [True], "ratio": [1.07]}
    )  # fmt: skip
    syn = pd.DataFrame(
        {"driver": ["AAA", "BBB"], "clean": ["True", "1"], "clean_racing": ["True", "False"],
         "ratio": [1.08, 1.09], "lap_number": [4, 5]}
    )  # fmt: skip
    table = synthetic.combine(laps, syn)
    rows = table[table["synthetic"]]
    assert rows["clean"].tolist() == [True, True]
    assert rows["clean_racing"].tolist() == [True, False]


def test_synthetic_keeps_team_gaps():
    """Laps are learned against their team's real pace and put back on it: a team
    0.05 slower stays 0.05 slower, and real laps rebuild exactly."""
    from f1telemetry.models import synthetic

    rows = []
    for team, engine, pace, laps in (("Fast", "mercedes", 1.05, 8), ("Slow", "ferrari", 1.10, 8)):
        for stint in (1, 2):
            for lap in range(laps):
                rows.append(
                    {"season": 2026, "round": 1, "event": "e", "driver": team[:3].upper(),
                     "stint": stint, "lap_number": stint * 10 + lap, "team": team,
                     f"engine_{engine}": 1, "ratio": pace + 0.002 * lap,
                     "compound": "MEDIUM", "compound_rank": 2, "fresh_tyre": 1,
                     "tyre_life_laps": lap + 1, "laps_remaining": 50 - stint * 10 - lap,
                     "reference_ms": 90_000.0}
                )  # fmt: skip
    real = pd.DataFrame(rows).fillna({"engine_mercedes": 0, "engine_ferrari": 0})
    runs, laps = synthetic.to_runs(real)
    assert set(runs["engine"]) == {"mercedes", "ferrari"}
    assert laps["ratio"].between(0.99, 1.01).all()  # only what moves within a run
    level = runs["team_pace"] * runs["run_pace"]
    assert (runs["wear"] * level).round(9).eq(0.002).all()  # the real wear, held as a fact
    assert laps["ratio"].std() < 1e-9  # with the wear taken out, nothing is left to learn
    back = synthetic.from_runs(runs, laps)
    want = real.sort_values(["driver", "stint", "lap_number"])["ratio"].to_numpy()
    assert abs(back.sort_values(["driver", "lap_number"])["ratio"].to_numpy() - want).max() < 1e-12
    plan = synthetic.test_plan(runs, 4)
    assert plan["wear"].notna().all()
    gap = back.groupby("team")["ratio"].median()
    assert abs(gap["Slow"] - gap["Fast"] - 0.05) < 1e-9
