"""Race pace model: predict each green-flag race lap's time.

Lap times are modelled as a ratio to the weekend's reference time (pole, or the best dry
practice lap when qualifying was wet), so one model covers every
track. The features describe the tyre (compound, age), the fuel load (how far into the
race), the weather, the layout and the car's qualifying pace. The in-race feature set
adds the driver's own recent laps, known while the race runs.

build_laps() turns the curated zone into one training row per clean race lap.
walk_forward() scores a model race by race, training each time on earlier races only,
the way it would be used during a season.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from f1telemetry.ingestion import puparts, specs, upgrades
from f1telemetry.ingestion import weather as weather_report
from f1telemetry.models import sectors, teams
from f1telemetry.processing import cars, energy, energymap

# Pirelli's dry compounds from hardest to softest across 2018-2026. The three a weekend
# uses are ranked among themselves, so a 2018 "supersoft" and a 2021 "soft" both become
# the softest of that weekend.
DRY_COMPOUNDS = ("SUPERHARD", "HARD", "MEDIUM", "SOFT", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT")
GREEN = "1"  # track_status when the whole lap ran under green flags
MAX_RATIO = 1.25  # slower than 125% of pole is a spin, damage or a slow lap, not pace
WET_COMPOUNDS = ("INTERMEDIATE", "WET")
WET_SHARE = 0.05  # qualifying with more wet-tyre laps than this is treated as wet
# A practice long run: at least this many steady laps on one set of tyres.
LONG_RUN_LAPS = 5
LONG_RUN_PACE = 1.10  # laps slower than 110% of the session's fastest are not push laps
LONG_RUN_STEADY = 1.03  # and laps over 103% of the run's median are cool-down or traffic
LONG_RUN_FIELD = 3  # drivers needed on a compound in a session to compare against

QUALI_GAPS = ["driver_quali_gap", "team_quali_gap", "team_quali_z", "driver_quali_z"]
PRE_RACE = [
    "compound_rank",  # 0 hardest of the weekend, 2 softest
    "tyre_life_laps",
    "fresh_tyre",
    "race_fraction",  # fuel burned so far
    "laps_remaining",
    "track_temp_c",
    "air_temp_c",
    "humidity_pct",
    "length_m",
    "full_throttle_pct",
    "braking_zones",
    "avg_speed_kph",
    "team_quali_gap",  # the team's best qualifying lap, as a fraction slower than pole
    "wet_quali",
    "driver_quali_gap",
    "grid_position",
    # Practice long runs, each compared with the field on the same compound and session.
    "field_longrun_ratio",  # the field's median long-run lap, as a ratio to the reference
    "field_longrun_slope",  # the field's change in lap time per lap of a run (fuel and wear)
    "team_longrun_delta",  # fraction faster (-) or slower (+) than the field
    "driver_longrun_delta",
    "team_longrun_deg",  # extra time lost per lap of tyre age, as a fraction of lap time
    "driver_longrun_laps",
    # The sprint on sprint weekends: a long run on lighter fuel, the day before the race.
    "field_sprint_ratio",
    "field_sprint_slope",
    "team_sprint_delta",
    "driver_sprint_delta",
    "rules_era",  # 0 for 2018-21, 1 for the ground-effect cars of 2022-25, 2 from 2026
]
# The first season of each set of car rules. 2026 brought new engines with a bigger
# battery share, active aero in place of DRS and an overtake mode within about 1 s.
ERAS = (2018, 2022, 2026)


def rules_era(season: pd.Series) -> pd.Series:
    return season.astype(int).apply(lambda y: sum(y >= start for start in ERAS[1:])).astype(float)


IN_RACE = PRE_RACE + [
    "position",
    "last_ratio",  # the driver's last clean lap this race
    "stint_median_ratio",  # median of the driver's clean laps so far this stint
    "laps_since_clean",
]
# Anchored models predict each lap relative to the weekend's own long-run pace, not pole:
# most of a pre-race miss is the whole race running quicker or slower than expected.
TAG_KEY = ["session_id", "driver_number", "lap_number"]
# Tags kept on each lap: the gaps for CONTEXT, and clear_racing to choose training laps.
TAGS = [
    "gap_ahead_s",
    "gap_behind_s",
    "traffic",
    "restart_lap",
    "blue_flag",
    "clear_racing",
    "lap_condition",
]
# Which laps to learn from; the headline score is always on clean laps. clean_racing_wet
# adds the wet laps (wet_clean), so a model can learn wet pace too; wet_clean alone makes
# a model of wet laps only.
TRAIN_ON = ("clean", "clean_racing", "clean_racing_wet", "wet_clean")
WET_MAX_RATIO = 1.5  # wet laps run 108-135% of pole (5th to 95th percentile)
WET_FEATURES = [
    "wet_compound",  # 0 dry tyres, 1 intermediates, 2 full wets
    "rain_station",  # F1's trackside station says it is raining (1) or not (0)
    "last_any_ratio",  # the driver's last green racing lap, dry or wet
    "rain_mm",
    "rain_30min_mm",  # rain lately: a track stays wet after it stops
    "rain_60min_mm",
    "field_wet_share",  # the field's laps in the last five minutes on intermediates or wets
    "field_full_wet_share",  # and on full wets: how wet, not only whether
    "field_lap_change",  # the field's laps against their lap before: drying or wetter
]
ANCHOR_FALLBACK = 1.07  # typical race pace against pole, for a weekend with no long runs
FEATURE_SETS = {
    "pre_race": PRE_RACE,
    "in_race": IN_RACE,
    "pre_race_anchored": [*PRE_RACE, "anchor"],
    "in_race_anchored": [*IN_RACE, "anchor"],
}
# The context layer (tags.py), as known at the start of the lap: the gaps on track to
# the cars just ahead and behind. Only for in-race models, since gaps come from the race.
CONTEXT = ["gap_ahead_s", "gap_behind_s"]
FEATURE_SETS |= {
    f"{name}_context": [*FEATURE_SETS[name], *CONTEXT] for name in ("in_race", "in_race_anchored")
}
# Optional layers, added to any set above by suffix, in this order:
#   _cars   the car layer (cars.py): each team's straight-line and corner speed against
#           the field, and the track's mix of slow, medium and fast corners
#   _shape  the car layer as shape, not speed: what the car is good at, whatever its pace
#   _rel    qualifying gaps in units of the weekend's spread between teams and drivers
#   _street the circuit's type: 0 permanent, 1 semi-street (a park or car park), 2 street
#   _upg    the parts the team declared new at this race and so far this season (2024 on)
#   _specs  how the car is built: engine maker, works engine, suspension, gearbox
#   _team   the team's race form so far and the team model's prediction (teams.py)
#   _mate   the driver against the teammate at earlier races; in-race sets also get the
#           teammate's laps already finished in this race (teams.py)
#   _energy battery use, seen as clipping (energy.py): the team's in qualifying; in-race
#           sets also get the driver's on earlier laps of the race
#   _ers    battery use in depth (energymap.py, puparts.py): each driver's battery age and
#           this weekend's new power-unit parts (FIA), the track's energy limits (2026 on);
#           in-race sets also get the driver's lift and coast, clipping and deployment on
#           the previous lap and how they trend through the stint
#   _wx     the detailed weather (weather.py): rain, cloud and sunshine from 15-minute
#           models, and the trackside wind resolved along the lap and each sector
#   _field  what the field shows right now (sectors.py): how its laps and each sector are
#           running against earlier in each car's stint, over the last five minutes
#   _field2 the same drift over the last two minutes, beside the five-minute figures
#   _wet    for learning wet laps too: tyre type, rain, and the driver's last lap dry or wet
#   _m4     the weekend pace update (weekend.py): each team's race pace against the field
#           and the field's race pace, estimated after the weekend's last session
RELATIVE = ["team_quali_z", "driver_quali_z"]
CIRCUIT = ["street_circuit"]
STREET = {"permanent": 0.0, "semi_street": 1.0, "street": 2.0}
LAYERS = {
    "cars": cars.FEATURES,
    "shape": cars.SHAPE,
    "rel": RELATIVE,
    "street": CIRCUIT,
    "upg": upgrades.FEATURES,
    "specs": specs.FEATURES,
    "team": teams.LAP_FEATURES,
    "mate": teams.MATE_RATING,  # in-race sets also get teams.MATE_LIVE: see feature_set
    "energy": energy.QUALI_FEATURES,  # in-race sets also get energy.RACE_FEATURES
    "ers": puparts.BATTERY_FEATURES + puparts.ENERGY_RULES,  # in-race: + energymap.LIVE
    "wx": weather_report.LAP_FEATURES,
    "field": sectors.FIELD_FEATURES,
    "field2": sectors.FIELD_SHORT,
    "wet": WET_FEATURES,
    "m4": ["m4_team_delta", "m4_field_ratio"],  # weekend.LAP_FEATURES
}


def layer_names(base: list[str]) -> list[str]:
    """Every feature-set name: each base name with any of the layers, in LAYERS order,
    at most one of _cars and _shape."""
    options = [
        ("", "_cars", "_shape"),
        ("", "_rel"),
        ("", "_street"),
        ("", "_upg"),
        ("", "_specs"),
        ("", "_team"),
        ("", "_mate"),
        ("", "_energy"),
        ("", "_ers"),
        ("", "_wx"),
        ("", "_field"),
        ("", "_field2"),
        ("", "_wet"),
        ("", "_m4"),
    ]
    return [name + "".join(parts) for name in base for parts in itertools.product(*options)]


def feature_set(name: str) -> list[str]:
    for suffix in (
        "_m4",
        "_wet",
        "_field2",
        "_field",
        "_wx",
        "_ers",
        "_energy",
        "_mate",
        "_team",
        "_specs",
        "_upg",
        "_street",
        "_rel",
        "_shape",
        "_cars",
    ):
        if name.endswith(suffix):
            layer = LAYERS[suffix[1:]]
            if suffix == "_mate" and name.startswith("in_race"):
                layer = [*layer, *teams.MATE_LIVE]  # the race so far: in-race only
            if suffix == "_ers" and name.startswith("in_race"):
                layer = [*layer, *energymap.LIVE]
            if suffix == "_energy" and name.startswith("in_race"):
                layer = [*layer, *energy.RACE_FEATURES]
            return list(dict.fromkeys([*feature_set(name.removesuffix(suffix)), *layer]))
    return FEATURE_SETS[name]


FEATURE_SETS = {name: feature_set(name) for name in layer_names(list(FEATURE_SETS))}
ANCHORED = {name for name in FEATURE_SETS if "anchored" in name}


def _read(curated: Path, table: str, **filters: Any) -> pd.DataFrame:
    conditions = [(k, "==", v) for k, v in filters.items()]
    return pd.read_parquet(curated / table, filters=conditions or None)


def compound_ranks(laps: pd.DataFrame) -> pd.Series:
    """Rank each lap's dry compound among those used that weekend (0 hardest, 2 softest)."""
    order = {c: i for i, c in enumerate(DRY_COMPOUNDS)}
    event = laps["session_id"].str.rsplit("-", n=1).str[0]
    hardness = laps["compound"].map(order)
    used = pd.DataFrame({"event": event, "h": hardness}).dropna().drop_duplicates().sort_values("h")
    used["rank"] = used.groupby("event").cumcount()
    # A weekend with fewer than three compounds seen keeps the softest at 2.
    used["rank"] += 3 - used.groupby("event")["h"].transform("size").clip(upper=3)
    lookup = used.set_index(["event", "h"])["rank"]
    keys = pd.MultiIndex.from_arrays([event, hardness])
    return pd.Series(lookup.reindex(keys).to_numpy(), index=laps.index, dtype="float")


def _quali_gaps(curated: Path) -> pd.DataFrame:
    """Each event's reference time and each driver's and team's qualifying gap.

    The reference is pole, unless qualifying was wet: then it is the fastest dry lap of
    practice, since a wet pole says nothing about a dry race. Both are known before the race.
    """
    laps = pd.read_parquet(
        curated / "laps", columns=["session_id", "driver", "compound", "lap_time_ms", "deleted"]
    )
    laps["event"] = laps["session_id"].str.rsplit("-", n=1).str[0]
    code = laps["session_id"].str.rsplit("-", n=1).str[1]
    is_wet = laps["compound"].isin(WET_COMPOUNDS)
    wet_quali = is_wet[code == "Q"].groupby(laps["event"]).mean() > WET_SHARE
    dry_practice = laps[code.str.startswith("FP") & ~is_wet]
    practice_best = dry_practice.groupby("event")["lap_time_ms"].min()

    d = _read(curated, "drivers", session_type="qualifying")
    d["best_ms"] = d[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)
    # Some results lack the Q1-Q3 times (Miami 2025): use the best valid lap instead.
    valid = laps[(code == "Q") & ~laps["deleted"].fillna(False).astype(bool)]
    best_lap = valid.groupby(["session_id", "driver"])["lap_time_ms"].min()
    lap_best = pd.Series(
        best_lap.reindex(pd.MultiIndex.from_frame(d[["session_id", "driver"]])).to_numpy(),
        index=d.index,
    )
    d["best_ms"] = d["best_ms"].fillna(lap_best)
    d = d.dropna(subset=["best_ms"])
    d["event"] = d["session_id"].str.rsplit("-", n=1).str[0]
    pole = d.groupby("event")["best_ms"].min().rename("pole_ms")
    d = d.join(pole, on="event")
    team = d.groupby(["event", "team"])["best_ms"].min().rename("team_best_ms")
    d = d.join(team, on=["event", "team"])
    d["driver_quali_gap"] = d["best_ms"] / d["pole_ms"] - 1
    d["team_quali_gap"] = d["team_best_ms"] / d["pole_ms"] - 1
    d["wet_quali"] = d["event"].map(wet_quali).fillna(False).astype(bool)
    fallback = d["event"].map(practice_best)
    d["reference_ms"] = d["pole_ms"].where(~d["wet_quali"] | fallback.isna(), fallback)
    # Relative gaps: in units of this weekend's spread, since the field has bunched up
    # (a 1% gap was midfield in 2018 and near the back in 2025).
    teams = d.drop_duplicates(["event", "team"])
    team_spread = teams.groupby("event")["team_quali_gap"].agg(["mean", "std"])
    d = d.join(team_spread, on="event")
    d["team_quali_z"] = (d["team_quali_gap"] - d["mean"]) / d["std"].replace(0, np.nan)
    driver_spread = d.groupby("event")["driver_quali_gap"].agg(["mean", "std"])
    d = d.drop(columns=["mean", "std"]).join(driver_spread, on="event")
    d["driver_quali_z"] = (d["driver_quali_gap"] - d["mean"]) / d["std"].replace(0, np.nan)
    cols = [*QUALI_GAPS, "wet_quali", "reference_ms"]
    return d[["event", "driver", *cols]]


def long_runs(laps: pd.DataFrame) -> pd.DataFrame:
    """Steady practice laps in runs of LONG_RUN_LAPS or more, with each lap's pace and
    tyre wear compared with the field on the same compound in the same session.

    laps holds practice laps. Returns one row per long-run lap with event, driver, team,
    delta (fraction slower than the field's median) and the run's wear slope.
    """
    fastest = laps.groupby("session_id")["lap_time_ms"].transform("min")
    steady = laps[
        (laps["track_status"] == GREEN)
        & laps["pit_in_ms"].isna()
        & laps["pit_out_ms"].isna()
        & ~laps["deleted"].fillna(False).astype(bool)
        & laps["compound"].isin(DRY_COMPOUNDS)
        & (laps["lap_time_ms"] < LONG_RUN_PACE * fastest)
    ].copy()
    run = ["session_id", "driver", "stint"]
    median = steady.groupby(run)["lap_time_ms"].transform("median")
    steady = steady[steady["lap_time_ms"] <= LONG_RUN_STEADY * median]
    steady = steady[steady.groupby(run)["lap_time_ms"].transform("size") >= LONG_RUN_LAPS]

    group = ["session_id", "compound"]
    field = steady.groupby(group)["lap_time_ms"].transform("median")
    drivers = steady.groupby(group)["driver"].transform("nunique")
    steady = steady[drivers >= LONG_RUN_FIELD]
    steady["delta"] = steady["lap_time_ms"] / field[steady.index] - 1
    cols = ["event", "session_id", "driver", "team", "compound", "lap_time_ms", "delta"]
    if steady.empty:  # a session with no long runs, such as a wet one
        return pd.DataFrame(columns=[*cols, "slope", "deg"])

    def slope(g: pd.DataFrame) -> float:
        x, y = g["tyre_life_laps"].astype(float), g["lap_time_ms"] / g["lap_time_ms"].median()
        return float(np.polyfit(x, y, 1)[0]) if x.nunique() > 2 else np.nan

    slopes = steady.groupby(run).apply(slope, include_groups=False).rename("slope")
    steady = steady.join(slopes, on=run)
    # Fuel burn makes every run quicker lap by lap; compare with the field to cancel it.
    steady["deg"] = steady["slope"] - steady.groupby(group)["slope"].transform("median")
    steady["event"] = steady["session_id"].str.rsplit("-", n=1).str[0]
    return steady[[*cols, "slope", "deg"]]


def _sprint_features(curated: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per sprint weekend: the field's sprint pace, and each team's and driver's against it."""
    path = curated / "laps"
    sprints = [p for p in path.glob("season=*/session_type=sprint/*.parquet")]
    if not sprints:
        empty = pd.DataFrame(columns=["event"])
        return empty, empty.assign(team=[]), empty.assign(driver=[])
    runs = long_runs(_read(curated, "laps", session_type="sprint"))
    field = runs.groupby("event").agg(
        field_sprint_ms=("lap_time_ms", "median"), field_sprint_slope=("slope", "median")
    )
    team = runs.groupby(["event", "team"]).agg(team_sprint_delta=("delta", "median"))
    driver = runs.groupby(["event", "driver"]).agg(driver_sprint_delta=("delta", "median"))
    return field.reset_index(), team.reset_index(), driver.reset_index()


def _long_run_features(curated: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per event: the field's long-run pace, and each team's and driver's against it."""
    runs = long_runs(_read(curated, "laps", session_type="practice"))
    field = runs.groupby("event").agg(
        field_longrun_ms=("lap_time_ms", "median"), field_longrun_slope=("slope", "median")
    )
    team = runs.groupby(["event", "team"]).agg(
        team_longrun_delta=("delta", "median"), team_longrun_deg=("deg", "median")
    )
    driver = runs.groupby(["event", "driver"]).agg(
        driver_longrun_delta=("delta", "median"), driver_longrun_laps=("delta", "size")
    )
    return field.reset_index(), team.reset_index(), driver.reset_index()


def _with_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """The latest weather reading at each lap's start."""
    cols = ["session_time_ms", "track_temp_c", "air_temp_c", "humidity_pct", "rainfall"]
    parts = []
    for sid, group in laps.groupby("session_id", sort=False):
        w = weather.loc[weather["session_id"] == sid, cols].dropna(subset=["session_time_ms"])
        g = group.sort_values("lap_start_ms")
        if w.empty or g["lap_start_ms"].isna().all():
            parts.append(g.assign(**{c: np.nan for c in cols[1:]}))
            continue
        merged = pd.merge_asof(
            g.dropna(subset=["lap_start_ms"]),
            w.sort_values("session_time_ms"),
            left_on="lap_start_ms",
            right_on="session_time_ms",
            direction="backward",
        ).drop(columns="session_time_ms")
        parts.append(merged)
    return pd.concat(parts, ignore_index=True)


def _history(laps: pd.DataFrame) -> pd.DataFrame:
    """The driver's recent clean laps, using only laps before the current one."""
    laps = laps.sort_values(["session_id", "driver", "lap_number"]).copy()
    clean_ratio = laps["ratio"].where(laps["clean"])
    by_driver = clean_ratio.groupby([laps["session_id"], laps["driver"]])
    laps["last_ratio"] = by_driver.transform(lambda s: s.shift().ffill())
    by_stint = clean_ratio.groupby([laps["session_id"], laps["driver"], laps["stint"]])
    laps["stint_median_ratio"] = by_stint.transform(lambda s: s.shift().expanding().median())
    last_clean_lap = laps["lap_number"].where(laps["clean"])
    last_clean_lap = last_clean_lap.groupby([laps["session_id"], laps["driver"]]).transform(
        lambda s: s.shift().ffill()
    )
    laps["laps_since_clean"] = laps["lap_number"] - last_clean_lap
    if "wet_clean" in laps:
        racing = laps["ratio"].where(laps["clean"] | laps["wet_clean"])
        by = racing.groupby([laps["session_id"], laps["driver"]])
        laps["last_any_ratio"] = by.transform(lambda s: s.shift().ffill())
    return laps


TRACK = ["length_m", "full_throttle_pct", "braking_zones", "avg_speed_kph"]


def track_as_of(curated: str | Path) -> pd.DataFrame:
    """Each event's layout figures as known before its race: the median over the
    layout's events of the same rules era up to and including this one. Each event is
    measured from its own qualifying (layouts.MEASURE_ORDER), so nothing comes from this
    race or later."""
    curated = Path(curated)
    events = pd.read_parquet(curated / "event_layouts")
    layouts = pd.read_parquet(curated / "layouts")[["layout_id", "circuit_id"]]
    circuits = pd.read_parquet(curated / "circuits")[["circuit_id", "circuit_type"]]
    track = events.drop(columns="circuit_id", errors="ignore").merge(layouts, on="layout_id")
    track = track.merge(circuits, on="circuit_id", how="left")
    track = track.sort_values(["season", "round"]).reset_index(drop=True)
    # Full-throttle share and speeds depend on the car as well as the track, so a new
    # set of rules starts again: the first race of an era uses its own qualifying.
    track["rules_era"] = rules_era(track["season"])
    for col in TRACK:
        if col not in track:
            track[col] = np.nan  # event_layouts from before these were stored: rebuild it
        track[col] = track.groupby(["layout_id", "rules_era"])[col].transform(
            lambda s: s.expanding().median()
        )
    track["street_circuit"] = track["circuit_type"].map(STREET)
    return track[["season", "round", "layout_id", *TRACK, "street_circuit"]]


def build_laps(curated: str | Path) -> pd.DataFrame:
    """One row per race lap with features and the target, clean laps marked."""
    curated = Path(curated)
    laps = _read(curated, "laps", session_type="race")
    laps = laps[laps["source"] == "f1"]  # Ergast laps have no tyre or timing detail
    laps["event"] = laps["session_id"].str.rsplit("-", n=1).str[0]
    laps["round"] = laps["session_id"].str.split("-").str[1].astype(int)

    laps = laps.merge(_quali_gaps(curated), on=["event", "driver"], how="inner")
    laps["ratio"] = laps["lap_time_ms"] / laps["reference_ms"]

    all_laps = pd.read_parquet(curated / "laps", columns=["session_id", "compound"])
    ranks = compound_ranks(pd.concat([all_laps, laps[["session_id", "compound"]]]))
    laps["compound_rank"] = ranks.iloc[len(all_laps) :].to_numpy()

    total = laps.groupby("session_id")["lap_number"].transform("max")
    laps["race_fraction"] = laps["lap_number"] / total
    laps["laps_remaining"] = total - laps["lap_number"]

    field_runs, team_runs, driver_runs = _long_run_features(curated)
    laps = laps.merge(field_runs, on="event", how="left")
    laps["field_longrun_ratio"] = laps["field_longrun_ms"] / laps["reference_ms"]
    laps = laps.merge(team_runs, on=["event", "team"], how="left")
    laps = laps.merge(driver_runs, on=["event", "driver"], how="left")
    laps["driver_longrun_laps"] = laps["driver_longrun_laps"].fillna(0)

    field_sprint, team_sprint, driver_sprint = _sprint_features(curated)
    laps = laps.merge(field_sprint, on="event", how="left")
    laps["field_sprint_ratio"] = laps.get("field_sprint_ms", np.nan) / laps["reference_ms"]
    laps = laps.merge(team_sprint, on=["event", "team"], how="left")
    laps = laps.merge(driver_sprint, on=["event", "driver"], how="left")
    for col in ("field_sprint_slope", "team_sprint_delta", "driver_sprint_delta"):
        if col not in laps:
            laps[col] = np.nan
    # The race's expected pace from this weekend's long runs: practice, else the sprint.
    laps["anchor"] = (
        laps["field_longrun_ratio"].fillna(laps["field_sprint_ratio"]).fillna(ANCHOR_FALLBACK)
    )
    laps["rules_era"] = rules_era(laps["season"])

    grid = _read(curated, "drivers", session_type="race")[["session_id", "driver", "grid_position"]]
    laps = laps.merge(grid, on=["session_id", "driver"], how="left")
    laps["grid_position"] = laps["grid_position"].where(laps["grid_position"] > 0, 20)

    track = track_as_of(curated)
    cols = ["length_m", "full_throttle_pct", "braking_zones", "avg_speed_kph", "street_circuit"]
    laps = laps.merge(track[["season", "round", *cols]], on=["season", "round"], how="left")

    profiles = cars.build_car_profiles(curated).drop(columns="session")
    laps = laps.merge(profiles, on=["season", "round", "team"], how="left")

    declared = curated / "upgrades" / "upgrades.parquet"
    parts = pd.read_parquet(declared) if declared.exists() else pd.DataFrame(columns=["season"])
    weekends = laps[["season", "round", "team"]].drop_duplicates()
    if len(parts):
        brought = upgrades.upgrade_features(parts.dropna(subset=["team"]), weekends)
        laps = laps.merge(brought, on=["season", "round", "team"], how="left")
    built = curated / "car_specs" / "car_specs.parquet"
    if built.exists():
        car_specs = pd.read_parquet(built)[["season", "team", *specs.FEATURES]]
        laps = laps.merge(car_specs, on=["season", "team"], how="left")
    for col in [*upgrades.FEATURES, *specs.FEATURES]:
        if col not in laps:
            laps[col] = np.nan

    weather = _read(curated, "weather", session_type="race")
    laps = _with_weather(laps, weather)
    laps["fresh_tyre"] = laps["fresh_tyre"].astype("float")
    laps["wet_quali"] = laps["wet_quali"].astype("float")

    tags = _read(curated, "lap_tags", session_type="race")[[*TAG_KEY, *TAGS]]
    laps = laps.merge(tags, on=TAG_KEY, how="left")
    laps["clear_racing"] = laps["clear_racing"].astype("boolean").fillna(False).astype(bool)
    laps["clean"] = (
        (laps["track_status"] == GREEN)
        & laps["pit_in_ms"].isna()
        & laps["pit_out_ms"].isna()
        & (laps["lap_number"] > 1)
        & ~laps["deleted"].fillna(False).astype(bool)
        & laps["is_accurate"].fillna(False).astype(bool)
        & laps["compound_rank"].notna()
        & ~laps["rainfall"].fillna(False).astype(bool)
        & laps["ratio"].between(0.95, MAX_RATIO)
    )
    # Clean laps that also show the car's own pace: not a restart, not stuck in traffic,
    # not lapping or being lapped (tags.clear_racing).
    laps["clean_racing"] = laps["clean"] & laps["clear_racing"]
    # Wet laps: green, no pit, timed, on wet tyres or in rain, and within WET_MAX_RATIO.
    wet_tyre = laps["compound"].isin(WET_COMPOUNDS)
    raining = laps["rainfall"].fillna(False).astype(bool)
    laps["wet_compound"] = laps["compound"].map({"INTERMEDIATE": 1.0, "WET": 2.0}).fillna(0.0)
    laps["rain_station"] = raining.astype(float)
    laps["wet_clean"] = (
        (laps["track_status"] == GREEN)
        & laps["pit_in_ms"].isna()
        & laps["pit_out_ms"].isna()
        & (laps["lap_number"] > 1)
        & ~laps["deleted"].fillna(False).astype(bool)
        & laps["is_accurate"].fillna(False).astype(bool)
        & (wet_tyre | raining)
        & laps["ratio"].between(0.95, WET_MAX_RATIO)
    )
    laps["clean_racing_wet"] = laps["clean_racing"] | laps["wet_clean"]
    laps = _history(laps)
    laps = sectors.add_sector_ratios(laps, sectors.sector_shares(curated))
    laps = sectors.add_field(laps)
    laps = teams.add_to_laps(laps)
    laps = teams.add_teammates(laps)
    laps = energy.add_energy(laps, curated)
    laps = energymap.add_to_laps(laps, curated)
    laps = puparts.add_to_laps(laps, curated)
    laps = weather_report.add_lap_weather(laps, curated)
    from f1telemetry.models import weekend  # imports this module

    laps = weekend.add_to_laps(laps, curated)
    return laps.sort_values(["season", "round", "driver", "lap_number"]).reset_index(drop=True)


def default_model(**params: Any):
    from sklearn.ensemble import HistGradientBoostingRegressor

    settings = {
        "max_iter": 400,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        # Early stopping holds back a random tenth of the laps; the seed picks which.
        "random_state": 0,
    }
    settings.update(params)
    return HistGradientBoostingRegressor(loss="absolute_error", **settings)


class LastLapAnchored:
    """Wraps a model to learn each lap against the driver's last lap, dry or wet
    (last_any_ratio; else the field's recent pace; else ANCHOR_FALLBACK): in the wet,
    where pace runs far from any dry reference but changes slowly, what is left to learn
    is the change from one lap to the next (apps/pace.py --target vs_last_lap)."""

    def __init__(self, model: Any):
        self.model = model

    @staticmethod
    def base(X: pd.DataFrame) -> np.ndarray:
        last = X["last_any_ratio"].fillna(X["field_recent_ratio"]).fillna(ANCHOR_FALLBACK)
        return last.to_numpy(float)

    def fit(self, X: pd.DataFrame, y: pd.Series, **kw: Any) -> LastLapAnchored:
        self.model.fit(X, y / self.base(X), **kw)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X) * self.base(X)


class Anchored:
    """Wraps a model to learn each lap's pace relative to the row's "anchor" column.

    fit divides the target by the anchor and predict multiplies it back, so the model
    learns how far the race runs from the weekend's long-run pace, not the pace itself.
    """

    def __init__(self, model: Any):
        self.model = model

    def fit(self, X: pd.DataFrame, y: pd.Series, **kw: Any) -> Anchored:
        self.model.fit(X, y / X["anchor"], **kw)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X) * X["anchor"].to_numpy()


def _trainable(X: pd.DataFrame) -> pd.DataFrame:
    """X with any all-missing column set to 0, which scikit-learn cannot bin.

    A feature not measured yet, like sprint pace before the first sprint in 2021, then
    carries no information instead of stopping training.
    """
    empty = [c for c in X.columns if X[c].isna().all()]
    return X.assign(**{c: 0.0 for c in empty}) if empty else X


# The chosen models (decision records 0005, 0006 and 0008): each tuned against
# over-fitting on 2022-23, then checked on every period with three seeds.
DEFAULT_FEATURES = {
    "pre_race": "pre_race_anchored_cars",
    "in_race": "in_race_context_shape_rel_street_upg_mate_field",  # decision 0008
}
# What each chosen model predicts: the in-race one each sector, added up to the lap
# (decision 0008); any other feature set predicts the lap unless told otherwise.
DEFAULT_TARGET = {DEFAULT_FEATURES["in_race"]: "sectors"}
# Wet laps get a model of their own (decision 0008), chosen lap by lap (wet_lap): it
# learns only wet laps, each against the driver's last lap, with the track's wetness.
WET_MODEL = {
    "features": "in_race_context_shape_rel_street_upg_mate_field_wet",
    "train_on": "wet_clean",
    "target": "vs_last_lap",
}


def wet_lap(laps: pd.DataFrame) -> pd.Series:
    """Which laps the wet model predicts: the car on intermediates or full wets, or the
    trackside station reporting rain. Everything else goes to the in-race default, so a
    mixed race switches lap by lap and car by car as each one changes tyres."""
    return (laps["wet_compound"] > 0) | (laps["rain_station"] > 0)


DEFAULT_TRAIN_ON = "clean_racing"
TUNED = {
    # Few rows a weekend and many weak team columns: big leaves, a strong penalty, and
    # half the columns per split keep the trees from fitting noise between teams.
    "pre_race": {
        "max_leaf_nodes": 31,
        "min_samples_leaf": 1000,
        "l2_regularization": 10.0,
        "max_features": 0.5,
    },
    "in_race": {"max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 1.0},
}
# What every model used before tuning: the decisions ladder's steps 1 to 9 ran with it.
FIRST_SETTINGS = {
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "max_features": 1.0,
}


def family(feature_set: str) -> str:
    return "pre_race" if feature_set.startswith("pre_race") else "in_race"


def make_model(feature_set: str, **params: Any) -> Any:
    """The model for a feature set: its family's tuned settings, then any given here."""
    model = default_model(**{**TUNED[family(feature_set)], **params})
    return Anchored(model) if feature_set in ANCHORED else model


LIVE_CORRECTION = {"shrink": 0.3, "window": 10, "min_laps": 3}  # feedback loop, round 1


def live_correct(
    predictions: pd.DataFrame, shrink: float = 0.3, window: int = 10, min_laps: int = 3
) -> pd.Series:
    """In-race predictions moved by the model's own recent miss on each driver: shrink
    times the mean miss over their last window clean laps of this race (at least
    min_laps), carried over laps that are not clean. Uses only finished laps."""
    p = predictions.sort_values(["season", "round", "driver", "lap_number"])
    keys = [p["season"], p["round"], p["driver"]]
    miss = (p["lap_time_ms"] - p["model_ms"]).where(p["clean"])
    recent = miss.groupby(keys).transform(
        lambda m: m.shift(1).rolling(window, min_periods=min_laps).mean()
    )
    recent = recent.groupby(keys).ffill()
    return (p["model_ms"] + shrink * recent.fillna(0.0)).reindex(predictions.index)


def races(laps: pd.DataFrame) -> list[tuple[int, int]]:
    return sorted(set(zip(laps["season"], laps["round"], strict=True)))


def walk_forward(
    laps: pd.DataFrame,
    features: list[str],
    test_seasons: Iterable[int],
    make_model: Callable[[], Any] = default_model,
    min_train_races: int = 10,
    train_on: str = "clean",
    test_rounds: Iterable[int] | None = None,
    era_weight: float = 1.0,
    synthetic_share: float = 0.0,
) -> pd.DataFrame:
    """Score race by race: train on every earlier race, predict this one's clean laps.

    train_on picks the laps to learn from (TRAIN_ON). Every lap of each test race with a
    time is predicted, with its clean, clean_racing and lap_condition marks, so a score
    can be taken on clean laps (the headline, comparable across choices), on clean racing
    laps, or per condition. Returns one row per lap with the model's and the baselines'
    predictions in ms.
    """
    clean = laps[laps["clean"]]
    learn = laps[laps[train_on]]
    order = races(clean)
    test_seasons = set(test_seasons)
    test_rounds = set(test_rounds) if test_rounds else None
    scored = []
    for i, (season, rnd) in enumerate(order):
        if season not in test_seasons or i < min_train_races:
            continue
        if test_rounds is not None and rnd not in test_rounds:
            continue
        before = set(order[:i])
        train = learn[[k in before for k in zip(learn["season"], learn["round"], strict=True)]]
        test = laps[
            (laps["season"] == season)
            & (laps["round"] == rnd)
            & laps["lap_time_ms"].notna()
            & laps["reference_ms"].notna()
        ]
        # era_weight > 1 counts laps from the test race's own rules era that many times
        # over, so a new era's few races are learned faster.
        same_era = rules_era(train["season"]) == rules_era(pd.Series([season])).iloc[0]
        weight = np.where(same_era, era_weight, 1.0)
        # synthetic_share > 0: the synthetic laps (drivers "SYN-...") together count as
        # that share of the real laps of the test season, however many there are.
        synthetic = train["driver"].astype(str).str.startswith("SYN-").to_numpy()
        if synthetic_share > 0 and synthetic.any():
            real_here = ((train["season"] == season).to_numpy() & ~synthetic).sum()
            weight = np.where(synthetic, synthetic_share * real_here / synthetic.sum(), weight)
        changed = era_weight != 1.0 or (synthetic_share > 0 and synthetic.any())
        kw = {"sample_weight": weight} if changed else {}
        model = make_model().fit(_trainable(train[features]), train["ratio"], **kw)
        cols = ["season", "round", "event", "driver", "lap_number", "lap_time_ms", "reference_ms"]
        marks = ["clean", "clean_racing", "lap_condition"]
        marks += [m for m in ("wet_clean",) if m in test]
        out = test[[*cols, *marks]]
        out = out.assign(
            model_ms=model.predict(test[features]) * test["reference_ms"],
            # Baselines to beat: the field's typical pace, and the driver's last clean lap.
            median_ms=train["ratio"].median() * test["reference_ms"],
            last_lap_ms=test["last_ratio"].fillna(train["ratio"].median()) * test["reference_ms"],
            has_history=test["last_ratio"].notna(),
        )
        scored.append(out)
    return pd.concat(scored, ignore_index=True)


def score(predictions: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Mean absolute error in seconds per lap, for the model and each baseline."""
    errors = pd.DataFrame(
        {
            name: (predictions[f"{name}_ms"] - predictions["lap_time_ms"]).abs() / 1000
            for name in ("model", "median", "last_lap")
        }
    )
    if by:
        errors[by] = predictions[by]
        return errors.groupby(by).mean().assign(laps=predictions.groupby(by).size())
    return errors.mean().to_frame("mae_s").T.assign(laps=len(predictions))


def fit(
    laps: pd.DataFrame,
    features: list[str],
    make_model: Callable[[], Any] = default_model,
    train_on: str = "clean",
):
    """Train on every lap marked train_on: the model to use for the next race."""
    learn = laps[laps[train_on]]
    return make_model().fit(_trainable(learn[features]), learn["ratio"])


def stint_curve(model, row: pd.Series, features: list[str], laps: int) -> pd.Series:
    """Predicted lap times over a stint, from one starting lap: a tyre wear curve."""
    rows = pd.DataFrame([row[features]] * laps).reset_index(drop=True)
    rows["tyre_life_laps"] = row["tyre_life_laps"] + np.arange(laps)
    total = row["lap_number"] + row["laps_remaining"]
    lap_numbers = row["lap_number"] + np.arange(laps)
    rows["race_fraction"] = lap_numbers / total
    rows["laps_remaining"] = total - lap_numbers
    return pd.Series(model.predict(rows[features]) * row["reference_ms"], index=lap_numbers)
