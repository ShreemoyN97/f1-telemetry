import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from f1telemetry.models import sectors  # noqa: E402


def _laps():
    # Two drivers, one stint each, laps 90 s; B's laps end 1 s after A's.
    rows = []
    for d, offset in (("AAA", 0), ("BBB", 1000)):
        for n in range(1, 6):
            s = [30_000.0, 30_000.0, 30_000.0 + (500.0 if n >= 3 else 0.0)]
            rows.append(
                {
                    "session_id": "2025-01-R",
                    "season": 2025,
                    "round": 1,
                    "event": "2025-01",
                    "driver": d,
                    "lap_number": n,
                    "stint": 1,
                    "compound": "INTERMEDIATE" if (d, n) == ("AAA", 3) else "MEDIUM",
                    "clean": n > 1,
                    "clean_racing": n > 1,
                    "lap_condition": "clear",
                    "sector1_ms": s[0],
                    "sector2_ms": s[1],
                    "sector3_ms": s[2],
                    "lap_time_ms": sum(s),
                    "reference_ms": 90_000.0,
                    "lap_start_ms": float(offset + (n - 1) * 90_000),
                    "lap_end_ms": float(offset + n * 90_000),
                }
            )
    laps = pd.DataFrame(rows)
    laps["ratio"] = laps["lap_time_ms"] / laps["reference_ms"]
    clean = laps["ratio"].where(laps["clean"])
    laps["stint_median_ratio"] = clean.groupby(laps["driver"]).transform(
        lambda s: s.shift().expanding().median()
    )
    shares = pd.DataFrame(
        {
            "season": [2025],
            "round": [1],
            "share_s1": [1 / 3],
            "share_s2": [1 / 3],
            "share_s3": [1 / 3],
        }
    )
    return sectors.add_sector_ratios(laps, shares)


def test_sector_ratios_and_history_use_earlier_laps_only():
    laps = _laps().set_index(["driver", "lap_number"])
    assert laps.loc[("AAA", 2), "s3_ratio"] == pytest.approx(1.0)
    assert laps.loc[("AAA", 3), "s3_ratio"] == pytest.approx(30_500 / 30_000)
    assert laps.loc[("AAA", 3), "last_s3_ratio"] == pytest.approx(1.0)  # lap 2, not lap 3
    assert np.isnan(laps.loc[("AAA", 2), "last_s3_ratio"])  # lap 1 is not clean


def test_field_drift_comes_from_laps_finished_before_the_lap_starts():
    laps = sectors.add_field(_laps()).set_index(["driver", "lap_number"])
    # B's lap 4 starts 1 s after A's lap 3 ended, the first lap with a slower sector 3:
    # the field then shows sector 3 running slower than earlier in the stint.
    assert laps.loc[("BBB", 4), "field_s3_drift"] == pytest.approx(500 / 30_000)
    assert laps.loc[("BBB", 4), "field_s1_drift"] == pytest.approx(0.0)
    # B's lap 3 starts before A's slow lap 3 has finished: nothing to go on yet.
    assert np.isnan(laps.loc[("BBB", 3), "field_s3_drift"])
    # A's lap 3 on intermediates: 1 of the 5 laps finished in the five minutes before
    # B's lap 4 (A 1-3, B 1-2), and none before A's lap 3 itself.
    assert laps.loc[("BBB", 4), "field_wet_share"] == pytest.approx(1 / 5)
    assert laps.loc[("AAA", 3), "field_wet_share"] == pytest.approx(0.0)


def test_long_table_and_back_add_up_to_the_lap():
    laps = _laps()
    long = sectors.long_table(laps, ["lap_number"])
    assert len(long) == 3 * len(laps)
    assert long["lap_time_ms"].sum() == pytest.approx(laps["lap_time_ms"].sum())
    preds = long.assign(
        model_ms=long["lap_time_ms"],
        median_ms=long["reference_ms"],
        last_lap_ms=long["lap_time_ms"],
        has_history=True,
    )
    back = sectors.to_laps(preds.drop(index=0))  # one sector of one lap missing
    assert len(back) == len(laps) - 1
    merged = back.merge(laps, on=["driver", "lap_number"], suffixes=("", "_lap"))
    assert (merged["lap_time_ms"] == merged["lap_time_ms_lap"]).all()
    assert merged["reference_ms"].to_numpy() == pytest.approx(90_000.0)
