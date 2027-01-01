"""The team-level pace model: how fast each team is against the field at each race.

The lap models learn from 190,000 laps, but a car's speed is a fact about about 20 teams
a season, so they fit noise on team columns. This model works at the team's own level:
one row per team per race (about 1,750 rows for 2018-25), and its target is

    team_gap_pct   the team's race pace against the field, in percent: the median of its
                   drivers' clean racing laps (lap time / reference), against the median
                   team. 0 is a midfield car; -1 is one percent, about 0.9 s a lap, faster.

Features are known before the race: the weekend (qualifying and long-run gaps), the car
(speed profile and shape, upgrades, design) and the team's form (its gap at earlier
races, only ever from races before this one). A linear model on standardised features
lets each prediction be split into what came from the car, the weekend and form
(`contributions`), which answers "how much was that floor upgrade worth" and compares
teams' cars and teams' operations.

Scored as the lap models are: walk-forward, every race predicted by a model trained only
on earlier races, mean absolute error in percent and in seconds a lap.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from f1telemetry.ingestion import specs, upgrades
from f1telemetry.processing import cars

KEY = ["season", "round", "team"]
MIN_LAPS = 10  # clean racing laps a team needs at a race for its pace to count

WEEKEND = [
    "team_quali_gap",
    "team_quali_z",
    "team_longrun_delta",
    "team_longrun_deg",
    "team_sprint_delta",
]
CAR = cars.DELTAS + cars.SHAPES + [f"{c}_season" for c in cars.DELTAS + cars.SHAPES]
UPGRADES = list(upgrades.FEATURES)
DESIGN = list(specs.FEATURES)
TRACK = [
    "street_circuit",
    "track_slow_share",
    "track_medium_share",
    "track_fast_share",
    "rules_era",
    "wet_quali",
]
# The team's form, from its own earlier races only (see add_form).
FORM = ["form_last", "form_last3", "form_season", "form_prev_season", "races_in_season"]
GROUPS = {
    "weekend": WEEKEND,
    "car": CAR,
    "upgrades": UPGRADES,
    "design": DESIGN,
    "track": TRACK,
    "form": FORM,
}
FEATURE_SETS = {
    "form": FORM,
    "weekend": WEEKEND,
    "weekend_form": WEEKEND + FORM,
    "weekend_form_car": WEEKEND + FORM + CAR + TRACK,
    "all": WEEKEND + FORM + CAR + TRACK + UPGRADES + DESIGN,
}


def build_teams(laps: pd.DataFrame) -> pd.DataFrame:
    """One row per team per race: its pace against the field and its pre-race features."""
    laps = laps[laps["session_type"] == "race"] if "session_type" in laps else laps
    laps = laps.assign(team=laps["team"].map(upgrades.team_key))
    racing = laps[laps["clean_racing"]]
    pace = (
        racing.groupby(KEY)
        .agg(
            team_ratio=("ratio", "median"),
            laps=("ratio", "size"),
            reference_ms=("reference_ms", "first"),
        )
        .reset_index()
    )
    pace = pace[pace["laps"] >= MIN_LAPS]
    field = pace.groupby(["season", "round"])["team_ratio"].transform("median")
    pace["team_gap_pct"] = (pace["team_ratio"] / field - 1) * 100

    columns = [c for c in dict.fromkeys(sum(GROUPS.values(), [])) if c in laps and c not in FORM]
    # Pre-race columns are the same on every lap of a team's race, so any lap will do.
    features = laps.groupby(KEY)[columns + ["event"]].first().reset_index()
    teams = pace.merge(features, on=KEY, how="left")
    # Part counts are skewed (most races none, a few ten or more): count on a log scale.
    for col in UPGRADES:
        if col in teams and col.endswith("_parts"):
            teams[col] = np.log1p(teams[col])
    teams = add_form(teams.sort_values(["season", "round", "team"]).reset_index(drop=True))
    for col in sum(GROUPS.values(), []):
        if col not in teams:
            teams[col] = np.nan
    return teams


def add_form(teams: pd.DataFrame) -> pd.DataFrame:
    """The team's gap at its earlier races: never this race, so it is known beforehand."""
    teams = teams.sort_values(["team", "season", "round"]).copy()
    by_season = teams.groupby(["team", "season"])["team_gap_pct"]
    teams["form_last"] = by_season.shift()
    teams["form_last3"] = by_season.transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    teams["form_season"] = by_season.transform(lambda s: s.shift().expanding().mean())
    teams["races_in_season"] = teams.groupby(["team", "season"]).cumcount()
    last_season = (
        teams.groupby(["team", "season"])["team_gap_pct"]
        .mean()
        .rename("form_prev_season")
        .reset_index()
        .assign(season=lambda d: d["season"] + 1)
    )
    teams = teams.drop(columns="form_prev_season", errors="ignore").merge(
        last_season, on=["team", "season"], how="left"
    )
    return teams.sort_values(["season", "round", "team"]).reset_index(drop=True)


class Ridge:
    """Ridge regression on standardised columns; a missing value counts as average.

    Standardising makes each coefficient the effect of one typical swing of its column,
    so the parts of a prediction (`contributions`) can be compared across groups.
    """

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: pd.Series) -> Ridge:
        from sklearn.linear_model import Ridge as SkRidge

        self.columns = [c for c in X if X[c].notna().any()]
        X = X[self.columns]
        self.mean, self.std = X.mean(), X.std().replace(0, 1).fillna(1)
        self.model = SkRidge(alpha=self.alpha).fit(self._z(X), y)
        return self

    def _z(self, X: pd.DataFrame) -> np.ndarray:
        # Capped at 3 typical swings: a value far outside the training rows (ten new parts
        # when few races had any) must not extrapolate a line into a huge prediction.
        z = ((X[self.columns] - self.mean) / self.std).clip(-3, 3)
        return z.fillna(0).to_numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._z(X))

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Each prediction split by feature group; the parts and the intercept add up."""
        parts = pd.DataFrame(self._z(X) * self.model.coef_, columns=self.columns, index=X.index)
        out = pd.DataFrame(index=X.index)
        for group, cols in GROUPS.items():
            out[group] = parts[[c for c in cols if c in parts]].sum(axis=1)
        out["intercept"] = self.model.intercept_
        return out


def boosted() -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=40,
        l2_regularization=10.0,
        random_state=0,
    )


def walk_forward(
    teams: pd.DataFrame,
    features: list[str],
    test_seasons: list[int],
    make_model: Callable[[], Any],
    min_train_races: int = 20,
) -> pd.DataFrame:
    """Predict each test race's team gaps from a model trained on earlier races only."""
    races = teams[["season", "round"]].drop_duplicates().sort_values(["season", "round"])
    out = []
    for season, rnd in races.itertuples(index=False):
        if season not in test_seasons:
            continue
        earlier = (teams["season"] < season) | (
            (teams["season"] == season) & (teams["round"] < rnd)
        )
        train = teams[earlier]
        if train[["season", "round"]].drop_duplicates().shape[0] < min_train_races:
            continue
        test = teams[(teams["season"] == season) & (teams["round"] == rnd)]
        cols = [c for c in features if train[c].notna().any()]  # e.g. upgrades before 2024
        model = make_model().fit(train[cols], train["team_gap_pct"])
        row = test[[*KEY, "event", "team_gap_pct", "reference_ms"]].copy()
        row["predicted_pct"] = model.predict(test[cols])
        if isinstance(model, Ridge):
            row = row.join(model.contributions(test[cols]).add_prefix("part_"))
        out.append(row)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def baselines(teams: pd.DataFrame) -> pd.DataFrame:
    """Simple guesses a model has to beat, each from information before the race."""
    b = teams[[*KEY, "team_gap_pct", "reference_ms"]].copy()
    b["zero"] = 0.0  # every team the same
    b["last_race"] = teams["form_last"].fillna(teams["form_prev_season"])
    b["season_so_far"] = teams["form_season"].fillna(teams["form_prev_season"])
    return b


def score(predictions: pd.DataFrame, column: str = "predicted_pct") -> dict:
    """Mean absolute error in percent, and in seconds a lap at each race's reference."""
    p = predictions.dropna(subset=[column, "team_gap_pct"])
    miss = (p[column] - p["team_gap_pct"]).abs()
    return {
        "mae_pct": round(float(miss.mean()), 4),
        "mae_s": round(float((miss / 100 * p["reference_ms"] / 1000).mean()), 4),
        "rows": len(p),
    }


# The team layer of the lap models (pace.py's _team): the team's race form so far and this
# model's prediction for the race, each from earlier races only.
LAP_FEATURES = [
    "team_form_season",
    "team_form_last3",
    "team_form_prev_season",
    "team_model_gap_pct",
]
LAP_MODEL = "weekend_form_car"


def add_to_laps(laps: pd.DataFrame) -> pd.DataFrame:
    """The lap table with LAP_FEATURES. The prediction for each race comes from a team
    model trained on the races before it, so a lap model trained on earlier laps never
    sees a prediction that knew their outcome."""
    teams = build_teams(laps)
    predicted = walk_forward(
        teams, FEATURE_SETS[LAP_MODEL], sorted(teams["season"].unique()), lambda: Ridge(100.0)
    )
    layer = teams[[*KEY, "form_season", "form_last3", "form_prev_season"]].rename(
        columns={c: f"team_{c}" for c in ("form_season", "form_last3", "form_prev_season")}
    )
    if len(predicted):
        layer = layer.merge(
            predicted[[*KEY, "predicted_pct"]].rename(
                columns={"predicted_pct": "team_model_gap_pct"}
            ),
            on=KEY,
            how="left",
        )
    laps = laps.drop(columns=[c for c in LAP_FEATURES if c in laps])
    out = laps.assign(team_key=laps["team"].map(upgrades.team_key)).merge(
        layer.rename(columns={"team": "team_key"}),
        on=["season", "round", "team_key"],
        how="left",
    )
    for col in LAP_FEATURES:
        if col not in out:
            out[col] = np.nan
    return out.drop(columns="team_key")


# The teammate layer of the lap models (pace.py's _mate). Two cars of one team are the
# same car, so the teammate is the cleanest comparison there is:
#   driver_mate_gap_*   the driver's race pace against the teammate at earlier races, in
#                       percent (negative: quicker than the teammate). Known before the
#                       race; it separates the driver from the car.
#   mate_*              the teammate's laps already finished in this race, when this lap
#                       starts: the same car on the same track at the same time. In-race
#                       models only.
MATE_RATING = ["driver_mate_gap_season", "driver_mate_gap_last10"]
MATE_LIVE = ["mate_last_ratio", "mate_recent_ratio", "mate_tyre_life_diff", "mate_compound_diff"]
MATE_RECENT_LAPS = 5


def _teammates(laps: pd.DataFrame) -> pd.DataFrame:
    """session_id, driver and mate, for teams with exactly two drivers in the race."""
    pairs = laps[["session_id", "team", "driver"]].drop_duplicates()
    pairs = pairs[pairs.groupby(["session_id", "team"])["driver"].transform("size") == 2]
    both = pairs.merge(pairs, on=["session_id", "team"], suffixes=("", "_other"))
    both = both[both["driver"] != both["driver_other"]]
    return both.rename(columns={"driver_other": "mate"})[["session_id", "driver", "mate"]]


def mate_rating(laps: pd.DataFrame) -> pd.DataFrame:
    """Each driver's race gap to the teammate, from races before this one only."""
    racing = laps[laps["clean_racing"]]
    pace = racing.groupby(["season", "round", "session_id", "driver"])["ratio"].median()
    pace = pace.reset_index()
    mates = _teammates(laps)
    pace = pace.merge(mates, on=["session_id", "driver"]).merge(
        pace[["session_id", "driver", "ratio"]].rename(
            columns={"driver": "mate", "ratio": "mate_ratio"}
        ),
        on=["session_id", "mate"],
    )
    pace["gap"] = (pace["ratio"] / pace["mate_ratio"] - 1) * 100
    pace = pace.sort_values(["driver", "season", "round"])
    by_season = pace.groupby(["driver", "season"])["gap"]
    pace["driver_mate_gap_season"] = by_season.transform(lambda s: s.shift().expanding().mean())
    # Any team counts: a gap to the teammate says little about the car either way.
    pace["driver_mate_gap_last10"] = pace.groupby("driver")["gap"].transform(
        lambda s: s.shift().rolling(10, min_periods=3).mean()
    )
    return pace[["session_id", "driver", *MATE_RATING]]


def mate_live(laps: pd.DataFrame) -> pd.DataFrame:
    """For every lap: the teammate's clean laps finished before this lap started."""
    mates = _teammates(laps)
    clean = laps[laps["clean"]].sort_values(["session_id", "driver", "lap_end_ms"]).copy()
    clean["recent"] = clean.groupby(["session_id", "driver"])["ratio"].transform(
        lambda s: s.rolling(MATE_RECENT_LAPS, min_periods=1).median()
    )
    done = clean[
        ["session_id", "driver", "lap_end_ms", "ratio", "recent", "tyre_life_laps", "compound_rank"]
    ].rename(
        columns={
            "driver": "mate",
            "ratio": "mate_last_ratio",
            "recent": "mate_recent_ratio",
            "tyre_life_laps": "mate_tyre_life",
            "compound_rank": "mate_compound_rank",
        }
    )
    left = laps[
        ["session_id", "driver", "lap_number", "lap_start_ms", "tyre_life_laps", "compound_rank"]
    ].merge(mates, on=["session_id", "driver"], how="left")
    left = left.dropna(subset=["mate"]).sort_values("lap_start_ms")
    done = done.sort_values("lap_end_ms")
    # The teammate's latest clean lap that ended no later than this lap's start.
    found = pd.merge_asof(
        left,
        done,
        left_on="lap_start_ms",
        right_on="lap_end_ms",
        by=["session_id", "mate"],
        direction="backward",
        allow_exact_matches=True,
    )
    found["mate_tyre_life_diff"] = found["tyre_life_laps"] - found["mate_tyre_life"]
    found["mate_compound_diff"] = found["compound_rank"] - found["mate_compound_rank"]
    return found[["session_id", "driver", "lap_number", *MATE_LIVE]]


def add_teammates(laps: pd.DataFrame) -> pd.DataFrame:
    """The lap table with MATE_RATING and MATE_LIVE."""
    laps = laps.drop(columns=[c for c in MATE_RATING + MATE_LIVE if c in laps])
    laps = laps.merge(mate_rating(laps), on=["session_id", "driver"], how="left")
    return laps.merge(mate_live(laps), on=["session_id", "driver", "lap_number"], how="left")
