from f1telemetry.models import debrief


def _run():
    return {
        "all": {"laps": 900, "mae_s": 0.37, "bias_s": 0.03, "last_lap_mae_s": 0.42},
        "clean_racing": {"laps": 800, "mae_s": 0.30, "bias_s": 0.0, "last_lap_mae_s": 0.4},
        "tyre_age": [{"key": "(0, 5]", "mae_s": 0.69, "bias_s": 0.26, "n": 108},
                     {"key": "(10, 15]", "mae_s": 0.28, "bias_s": -0.01, "n": 206}],
        "team": [{"key": "Tiny", "mae_s": 2.0, "bias_s": 1.0, "n": 5}],
        "worst": [{"driver": "AAA", "team": "T", "lap_number": 2, "compound": "MEDIUM",
                   "tyre_life_laps": 2, "err_s": 2.5}],
    }  # fmt: skip


def test_findings_keep_big_groups_that_miss_more():
    fs = debrief.findings(_run())
    assert [f["group"] for f in fs] == ["(0, 5]"]  # "Tiny" has too few laps


def test_markdown_names_the_start():
    text = debrief.markdown({"event": "2026-03", "runs": {"in13": _run()}})
    assert "start" in text and "0.370 s a lap" in text
