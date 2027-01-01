import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from f1telemetry.cli.pace import _settings, main  # noqa: E402
from f1telemetry.models.pace import (  # noqa: E402
    _quali_gaps,
    compound_ranks,
    long_runs,
    score,
    walk_forward,
)


def test_compounds_ranked_within_each_weekend():
    laps = pd.DataFrame(
        {
            "session_id": ["2018-01-R"] * 3 + ["2021-01-R"] * 3 + ["2021-02-R"] * 2,
            "compound": ["ULTRASOFT", "SUPERSOFT", "SOFT", "HARD", "MEDIUM", "SOFT"]
            + ["MEDIUM", "SOFT"],
        }
    )
    # The softest of each weekend is 2; a two-compound weekend keeps the softest at 2.
    assert compound_ranks(laps).tolist() == [2, 1, 0, 0, 1, 2, 1, 2]


def _laps(races=12, drivers=4, length=20):
    rows = []
    for rnd in range(1, races + 1):
        for d in range(drivers):
            for lap in range(2, length + 2):
                ratio = 1.08 + 0.002 * d + 0.0005 * lap
                rows.append(
                    {
                        "season": 2020 + (rnd > 6),
                        "round": rnd,
                        "event": f"e{rnd}",
                        "driver": f"D{d}",
                        "lap_number": lap,
                        "tyre_life_laps": lap,
                        "team_quali_gap": 0.002 * d,
                        "ratio": ratio,
                        "last_ratio": ratio - 0.0005,
                        "reference_ms": 80000.0,
                        "lap_time_ms": ratio * 80000,
                        "clean": True,
                        "clean_racing": True,
                        "lap_condition": "clear_air",
                    }
                )
    return pd.DataFrame(rows)


def test_walk_forward_trains_only_on_earlier_races():
    seen = []

    class Recorder:
        def fit(self, X, y):
            seen.append(len(X))
            return self

        def predict(self, X):
            return X["team_quali_gap"].to_numpy() + 1.08

    laps = _laps()
    predictions = walk_forward(
        laps, ["team_quali_gap", "tyre_life_laps"], [2021], Recorder, min_train_races=3
    )
    per_race = 4 * 20
    assert seen == [per_race * n for n in range(6, 12)]  # races 7-12, each on those before
    assert set(predictions["round"]) == set(range(7, 13))
    assert score(predictions)["laps"].iloc[0] == 6 * per_race


def test_unclean_laps_are_predicted_but_not_learned_from():
    seen = []

    class Recorder:
        def fit(self, X, y):
            seen.append(len(X))
            return self

        def predict(self, X):
            return X["team_quali_gap"].to_numpy() + 1.08

    laps = _laps()
    sc = (laps["lap_number"] == 5) & (laps["driver"] == "D0")
    laps.loc[sc, ["clean", "clean_racing", "lap_condition"]] = [False, False, "safety_car"]
    traffic = (laps["lap_number"] == 6) & (laps["driver"] == "D0")
    laps.loc[traffic, ["clean_racing", "lap_condition"]] = [False, "traffic"]
    predictions = walk_forward(
        laps, ["team_quali_gap"], [2021], Recorder, min_train_races=3, train_on="clean_racing"
    )
    assert seen[0] == 6 * (4 * 20 - 2)  # neither the safety car nor the traffic lap
    assert len(predictions) == 6 * 4 * 20  # but every lap is predicted
    by_condition = score(predictions, ["lap_condition"])
    assert by_condition.loc["safety_car", "laps"] == 6
    assert predictions["clean"].sum() == 6 * (4 * 20 - 1)


def test_settings_from_sagemaker_hyperparameters(tmp_path):
    hp = tmp_path / "hyperparameters.json"
    hp.write_text(json.dumps({"max_iter": "50", "learning_rate": "0.1", "test_seasons": "2021"}))
    args = type("A", (), {"hyperparameters": str(hp), "features": "pre_race", "max_iter": None})()
    settings = _settings(args)
    assert settings["max_iter"] == 50 and settings["learning_rate"] == 0.1
    assert settings["test_seasons"] == [2021] and settings["features"] == "pre_race"


def test_train_writes_model_and_scores(tmp_path):
    data = tmp_path / "pace_laps.parquet"
    laps = _laps()
    from f1telemetry.models.pace import DEFAULT_FEATURES, FEATURE_SETS

    # No --features or --train-on: the defaults, the chosen in-race model.
    for col in FEATURE_SETS[DEFAULT_FEATURES["in_race"]]:
        if col not in laps:
            laps[col] = 0.0
    # It predicts each sector (decision 0008): three equal sectors of every lap.
    for k in (1, 2, 3):
        laps[f"share_s{k}"] = 1 / 3
        laps[f"sector{k}_ms"] = laps["lap_time_ms"] / 3
        laps[f"s{k}_ratio"] = laps["ratio"]
        laps[f"last_s{k}_ratio"] = laps["last_ratio"]
        laps[f"stint_median_s{k}_ratio"] = laps["stint_median_ratio"]
    laps.to_parquet(data)
    main(
        [
            "train",
            "--data",
            str(data),
            "--model-dir",
            str(tmp_path / "model"),
            "--output-dir",
            str(tmp_path / "out"),
            "--hyperparameters",
            str(tmp_path / "none.json"),
            "--test-seasons",
            "2021",
            "--max-iter",
            "20",
        ]
    )
    meta = json.loads((tmp_path / "model" / "model.json").read_text())
    assert meta["trained_on"]["races"] == 12 and meta["params"]["max_iter"] == 20
    assert meta["target"].startswith("each sector")
    assert (tmp_path / "model" / "model.joblib").exists()
    assert (tmp_path / "out" / "scores_by_race.csv").exists()


def test_long_runs_keep_steady_runs_and_compare_with_the_field():
    rows = []
    for d, (team, pace) in enumerate([("A", 90000), ("B", 90900), ("C", 90450)]):
        for lap in range(1, 9):
            time = pace + 50 * lap  # wear: 50 ms a lap, the same for everyone
            if lap == 8:
                time = 99000  # a cool-down lap: over 110% of the fastest, dropped
            rows.append((f"D{d}", team, 1, lap, time))
        rows.append((f"D{d}", team, 2, 1, 88000))  # a qualifying run: too short
        rows.append((f"D{d}", team, 2, 2, 88100))
    laps = pd.DataFrame(rows, columns=["driver", "team", "stint", "tyre_life_laps", "lap_time_ms"])
    laps = laps.assign(
        session_id="2021-01-FP2",
        compound="MEDIUM",
        track_status="1",
        pit_in_ms=None,
        pit_out_ms=None,
        deleted=False,
    )

    runs = long_runs(laps)
    assert len(runs) == 3 * 7  # seven steady laps per driver; short runs dropped
    delta = runs.groupby("team")["delta"].median()
    assert delta["A"] < 0 < delta["B"] and abs(delta["C"]) < 1e-3
    assert runs["deg"].abs().max() < 1e-5  # the same wear for all, so ~none against the field


def test_anchored_model_learns_pace_against_the_anchor():
    from f1telemetry.models.pace import Anchored

    class Mean:
        def fit(self, X, y):
            self.y = float(y.mean())
            return self

        def predict(self, X):
            return [self.y] * len(X)

    X = pd.DataFrame({"anchor": [1.05, 1.05, 1.10, 1.10]})
    y = X["anchor"] * 1.01  # every race 1% slower than its long runs
    model = Anchored(Mean()).fit(X, y)
    assert model.model.y == pytest.approx(1.01)
    assert model.predict(pd.DataFrame({"anchor": [1.08]})) == pytest.approx([1.08 * 1.01])


def test_a_feature_not_measured_yet_does_not_stop_training():
    from f1telemetry.models.pace import _trainable, default_model

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0] * 5, "sprint": [float("nan")] * 20})
    model = default_model(max_iter=5).fit(_trainable(X), X["a"] * 0.1)
    assert len(model.predict(X)) == 20


def test_the_command_offers_every_feature_set():
    pytest.importorskip("pandas")
    from f1telemetry.cli.pace import FEATURE_NAMES
    from f1telemetry.models.pace import FEATURE_SETS

    assert sorted(FEATURE_NAMES) == sorted(FEATURE_SETS)


def test_layers_add_their_features_in_order():
    from f1telemetry.models.pace import FEATURE_SETS, RELATIVE
    from f1telemetry.processing import cars

    base = FEATURE_SETS["pre_race_anchored"]
    full = FEATURE_SETS["pre_race_anchored_shape_rel_street"]
    assert full == [*base, *cars.SHAPE, *RELATIVE, "street_circuit"]
    assert not set(cars.DELTAS) & set(full)  # shape replaces the car's speed


def test_quali_gaps_fall_back_to_laps_when_results_lack_times(tmp_path):
    laps = tmp_path / "laps" / "season=2025" / "session_type=qualifying"
    drivers = tmp_path / "drivers" / "season=2025" / "session_type=qualifying"
    laps.mkdir(parents=True)
    drivers.mkdir(parents=True)
    pd.DataFrame(
        {
            "session_id": ["2025-06-Q"] * 4,
            "driver": ["VER", "VER", "NOR", "NOR"],
            "compound": ["SOFT"] * 4,
            "lap_time_ms": [86204, 85000, 86269, 87000],
            "deleted": [False, True, False, False],  # a deleted lap is no pole
        }
    ).to_parquet(laps / "2025-06-Q.parquet")
    pd.DataFrame(
        {
            "session_id": ["2025-06-Q"] * 2,
            "driver": ["VER", "NOR"],
            "team": ["Red Bull Racing", "McLaren"],
            "q1_ms": pd.array([None, None], dtype="Int64"),
            "q2_ms": pd.array([None, None], dtype="Int64"),
            "q3_ms": pd.array([None, None], dtype="Int64"),
        }
    ).to_parquet(drivers / "2025-06-Q.parquet")
    gaps = _quali_gaps(tmp_path).set_index("driver")
    assert gaps["reference_ms"].tolist() == [86204, 86204]
    assert gaps.loc["NOR", "driver_quali_gap"] == pytest.approx(86269 / 86204 - 1)
    # Relative gaps: in units of the weekend's spread, so pole is below average.
    assert gaps.loc["VER", "team_quali_z"] < 0 < gaps.loc["NOR", "team_quali_z"]


def test_models_take_their_familys_tuned_settings():
    from f1telemetry.models.pace import FIRST_SETTINGS, TUNED, make_model

    pre = make_model("pre_race_anchored_cars")
    assert pre.model.get_params()["min_samples_leaf"] == TUNED["pre_race"]["min_samples_leaf"]
    in_race = make_model("in_race_context")
    assert in_race.get_params()["max_leaf_nodes"] == TUNED["in_race"]["max_leaf_nodes"]
    # Given settings win: the ladder's first steps rerun with the settings they had.
    first = make_model("in_race", **FIRST_SETTINGS)
    assert first.get_params()["min_samples_leaf"] == FIRST_SETTINGS["min_samples_leaf"]


def test_track_figures_use_only_events_up_to_the_race(tmp_path):
    pd = pytest.importorskip("pandas")
    from f1telemetry.models.pace import track_as_of

    rows = [
        {"season": 2024, "round": 1, "layout_id": "x-1", "circuit_id": "x", "length_m": 1000.0},
        {"season": 2025, "round": 1, "layout_id": "x-1", "circuit_id": "x", "length_m": 1010.0},
        {"season": 2026, "round": 1, "layout_id": "x-1", "circuit_id": "x", "length_m": 1100.0},
    ]
    for r in rows:
        r.update(full_throttle_pct=60.0, braking_zones=8, avg_speed_kph=200.0)
    (tmp_path / "event_layouts").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "event_layouts" / "part.parquet")
    (tmp_path / "layouts").mkdir()
    pd.DataFrame([{"layout_id": "x-1", "circuit_id": "x", "length_m": 1010.0}]).to_parquet(
        tmp_path / "layouts" / "part.parquet"
    )
    (tmp_path / "circuits").mkdir()
    pd.DataFrame([{"circuit_id": "x", "circuit_type": "street"}]).to_parquet(
        tmp_path / "circuits" / "part.parquet"
    )
    t = track_as_of(tmp_path).set_index("season")
    assert t.loc[2024, "length_m"] == 1000.0  # its own qualifying only
    assert t.loc[2025, "length_m"] == pytest.approx(1005.0)  # never the 2026 figure
    assert t.loc[2026, "street_circuit"] == 2.0
    assert t.loc[2026, "length_m"] == 1100.0  # new rules: its own qualifying only


def test_rules_era():
    pd = pytest.importorskip("pandas")
    from f1telemetry.models.pace import rules_era

    assert rules_era(pd.Series([2018, 2021, 2022, 2025, 2026])).tolist() == [0, 0, 1, 1, 2]


def test_last_lap_anchored_learns_the_change_from_the_last_lap():
    import numpy as np

    from f1telemetry.models.pace import LastLapAnchored

    class Mean:
        def fit(self, X, y):
            self.value = float(y.mean())
            return self

        def predict(self, X):
            return np.full(len(X), self.value)

    X = pd.DataFrame({"last_any_ratio": [1.2, 1.3, np.nan], "field_recent_ratio": [1.0, 1.0, 1.25]})
    y = pd.Series([1.2 * 0.99, 1.3 * 0.99, 1.25 * 0.99])  # each lap 1% quicker than the last
    model = LastLapAnchored(Mean()).fit(X, y)
    assert model.predict(X) == pytest.approx(y.to_numpy())


def test_wet_laps_are_chosen_lap_by_lap_from_tyres_and_rain():
    from f1telemetry.models.pace import wet_lap

    laps = pd.DataFrame(
        {"wet_compound": [0.0, 1.0, 0.0, 2.0], "rain_station": [0.0, 0.0, 1.0, 1.0]}
    )
    assert wet_lap(laps).tolist() == [False, True, True, True]


def test_live_correction_uses_only_finished_laps():
    from f1telemetry.models.pace import live_correct

    p = pd.DataFrame(
        {
            "season": 2026,
            "round": 1,
            "driver": "AAA",
            "lap_number": range(1, 9),
            "lap_time_ms": [91000.0] * 8,
            "model_ms": [90000.0] * 8,
            "clean": True,
        }
    )
    fixed = live_correct(p, shrink=0.5, window=10, min_laps=3)
    assert (fixed.iloc[:3] == 90000.0).all()  # fewer than three laps finished
    assert fixed.iloc[3] == 90500.0  # half the 1 s miss on laps 1-3


def test_synthetic_share_sets_the_synthetic_laps_total_weight():
    np = pytest.importorskip("numpy")
    from f1telemetry.models import pace

    seen = []

    class Recorder:
        def fit(self, X, y, sample_weight=None):
            seen.append(sample_weight)
            return self

        def predict(self, X):
            return np.ones(len(X))

    base = {"x": 1.0, "ratio": 1.0, "last_ratio": 1.0, "stint_median_ratio": 1.0,
            "anchor": 1.0, "clean": True, "clean_racing": True, "event": "e",
            "lap_condition": "clear_air", "lap_time_ms": 9e4, "reference_ms": 9e4}  # fmt: skip
    rows = [
        {**base, "season": 2025, "round": r, "driver": "AAA", "lap_number": 1} for r in range(1, 6)
    ]
    rows += [{**base, "season": 2026, "round": r, "driver": "AAA", "lap_number": n}
             for r in (1, 2) for n in (1, 2)]  # fmt: skip
    rows += [{**base, "season": 2026, "round": 0, "driver": f"SYN-{d}", "lap_number": n}
             for d in ("AAA", "BBB") for n in range(1, 11)]  # fmt: skip
    laps = pd.DataFrame(rows)
    pace.walk_forward(
        laps, ["x"], [2026], Recorder, min_train_races=1, test_rounds=[2], synthetic_share=0.5
    )
    w = seen[-1]
    # Before 2026 round 2: two real 2026 laps; the 20 synthetic laps weigh 0.5 x 2 in all.
    assert np.isclose(w[w != 1.0].sum(), 1.0) and (w != 1.0).sum() == 20
