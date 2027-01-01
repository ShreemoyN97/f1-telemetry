"""Synthetic 2026 laps with MOSTLY AI, to train on beside the real ones.

The open-source MOSTLY AI SDK in local mode (MostlyAI(local=True)) trains a generator on
a table and samples look-alike rows from it. It runs inside our own Fargate task
(deploy/aws/docker/Dockerfile.synth), so no lap leaves our AWS account; nothing goes to MOSTLY AI's
hosted platform.

The rule that keeps the scores honest: the generator for round r learns only from the
real 2026 laps before round r, and synthetic laps are only ever learned from. They
carry synthetic=True, sit in their own folder, and are never scored: each round is
scored on its real laps alone.

Shaped like a test session: each run is one driver on one set of tyres at one weekend.
The weekend's facts (qualifying gaps, long runs, track figures, upgrades, the reference
lap) are the real ones for that driver and weekend; the generator learns, and then
writes, only how laps go through a run. Each round's test plan gives every driver about
LAPS_PER_DRIVER laps over runs on each compound, new and used sets, and light, medium and
heavy fuel (a start early, a third or two thirds into the race), at least MIN_ROWS laps.

    columns         the columns the chosen models need (features, target, sector parts)
    sample          the real laps a round's generator learns from
    to_runs         sample -> runs (one row per stint: weekend facts and specs) and laps
                    (the stint's laps, in order: what changes lap by lap)
    test_plan       the runs to generate: drivers x weekends x compounds x sets x fuel
    train_generate  (in the task) train the generator (runs, with laps as a sequence) and
                    write the planned runs' laps
    from_runs       synthetic runs and laps back to one row per lap, with lap numbers,
                    tyre age, fuel, lap times and the history columns worked out again
    compare         the synthetic laps' statistics against the real sample's
    combine         the training table with the synthetic laps as "round 0" of the season,
                    before every real round, so the walk-forward learns from them
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.models import pace, sectors

SEASON = 2026
SYNTHETIC_ROUND = 0  # before round 1: learned from at every round, never predicted
LAPS_PER_DRIVER = 2000
MIN_ROWS = 50_000
DRY = ["SOFT", "MEDIUM", "HARD"]
FUEL = {"heavy": 0.0, "medium": 1 / 3, "light": 2 / 3}  # where in the race the run starts
SPECS = [
    "compound",
    "compound_rank",
    "fresh_tyre",
    "stint_start_lap",
    "start_tyre_life",
    "race_laps",
]
# Worked out again from the generated laps, so a run is consistent with itself.
DERIVED = [
    "lap_number", "tyre_life_laps", "laps_remaining", "race_fraction", "lap_time_ms",
    "last_ratio", "stint_median_ratio", "clean",
    *[f"sector{k}_ms" for k in sectors.SECTORS],
    *[f"last_s{k}_ratio" for k in sectors.SECTORS],
    *[f"stint_median_s{k}_ratio" for k in sectors.SECTORS],
]  # fmt: skip
KEYS = ["season", "round", "event", "driver", "lap_number"]
MARKS = ["clean", "clean_racing", "lap_condition"]
TARGET = ["ratio", "reference_ms", "lap_time_ms", "last_ratio", "stint_median_ratio"]
SECTOR_PARTS = [
    f"{name}{k}{suffix}"
    for k in sectors.SECTORS
    for name, suffix in (
        ("share_s", ""),
        ("s", "_ratio"),
        ("sector", "_ms"),
        ("last_s", "_ratio"),
        ("stint_median_s", "_ratio"),
        ("headwind_s", "_ms"),
        ("crosswind_s", "_ms"),
        ("field_s", "_drift"),
    )
]
CATEGORICAL = ["team", "engine", "compound", "lap_condition"]
ENGINES = ["mercedes", "ferrari", "honda", "renault", "red_bull_ford", "audi"]
# Pace levels measured on the real laps of each weekend: the team's and its engine
# group's median pace, lap and sector. The generator learns laps against them and they
# are put back afterwards, so the gaps between teams are the real ones, not squeezed.
LEVELS = ["team_pace", "engine_pace", *[f"team_s{k}_pace" for k in sectors.SECTORS]]


def columns(feature_sets: list[str]) -> list[str]:
    """Every column the feature sets, their target and the sector model need."""
    features = [f for name in feature_sets for f in pace.FEATURE_SETS[name]]
    extra = ["anchor", "team", "compound", *[f"engine_{e}" for e in ENGINES]]
    return list(dict.fromkeys([*MARKS, *TARGET, *features, *SECTOR_PARTS, *extra]))


def sample(laps: pd.DataFrame, before_round: int, cols: list[str]) -> pd.DataFrame:
    """The real clean 2026 laps before before_round, with keys, stint and cols."""
    real = laps[(laps["season"] == SEASON) & (laps["round"] < before_round) & laps["clean"]]
    keep = ["season", "round", "event", "driver", "lap_number", "stint", "session_id"]
    keep = list(dict.fromkeys([*(c for c in keep if c in real), *(c for c in cols if c in real)]))
    out = real[keep].copy()
    for c in out:
        if out[c].dtype == bool or str(out[c].dtype) == "boolean":
            out[c] = out[c].astype(float)  # the generator reads booleans as categories
    return out.sort_values(["round", "driver", "lap_number"]).reset_index(drop=True)


def _weekend_columns(laps: pd.DataFrame) -> list[str]:
    """Columns that hold one value through a driver's weekend: its facts."""
    skip = {*KEYS, "stint", "session_id", *SPECS, *DERIVED, "clean_racing", "lap_condition"}
    g = laps.groupby(["round", "driver"])
    return [c for c in laps if c not in skip and (g[c].nunique(dropna=False) <= 1).mean() >= 0.95]


def engine_of(frame: pd.DataFrame) -> pd.Series:
    """Each row's engine supplier, from the engine_* marks."""
    marks = [f"engine_{e}" for e in ENGINES if f"engine_{e}" in frame]
    if not marks:
        return pd.Series("unknown", index=frame.index)
    values = frame[marks].apply(pd.to_numeric, errors="coerce").fillna(0)
    name = values.idxmax(axis=1).str.removeprefix("engine_")
    return name.where(values.max(axis=1) > 0, "unknown")


def levels(real: pd.DataFrame) -> pd.DataFrame:
    """Per weekend and team: the team's and its engine group's median pace on real
    clean laps, lap and sector, and the gap between them."""
    d = real.assign(engine=engine_of(real))
    d["ratio"] = pd.to_numeric(d["ratio"], errors="coerce")
    by_team = d.groupby(["round", "team"])
    out = by_team["ratio"].median().rename("team_pace").to_frame()
    out["engine"] = by_team["engine"].first()
    for k in sectors.SECTORS:
        col = f"s{k}_ratio"
        if col in d:
            out[f"team_s{k}_pace"] = by_team[col].median()
    out = out.reset_index()
    engine = d.groupby(["round", "engine"])["ratio"].median().rename("engine_pace")
    out = out.merge(engine.reset_index(), on=["round", "engine"], how="left")
    out["team_vs_engine"] = out["team_pace"] / out["engine_pace"]
    return out


WEAR_MIN_LAPS = 15  # fewer laps than this for a team on a compound: use the field's
WEAR = ["wear", *[f"wear_s{k}" for k in sectors.SECTORS]]


def _centred(frame: pd.DataFrame) -> pd.Series:
    """Each lap's place in its run, counted from the run's middle lap."""
    pos = frame.groupby("run_id").cumcount()
    return pos - pos.groupby(frame["run_id"]).transform("median")


def _slope(frame: pd.DataFrame, col: str) -> float:
    """How much col moves a lap within a run, from all runs together, each run's own
    level taken out."""
    f = frame[["run_id", "_c", col]].dropna()
    if len(f) < 3:
        return np.nan
    y = f[col] - f.groupby("run_id")[col].transform("mean")
    x = f["_c"] - f.groupby("run_id")["_c"].transform("mean")
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else np.nan


def wear(real: pd.DataFrame) -> pd.DataFrame:
    """Per weekend, team and compound: how pace (lap and each sector, against the run's
    level) changes each lap of a run, tyre wear and fuel together, measured on real laps.
    With too few laps it is the field's on that compound that weekend, then the
    compound's over all weekends."""
    cols = {"wear": "ratio", **{f"wear_s{k}": f"s{k}_ratio" for k in sectors.SECTORS}}
    cols = {w: c for w, c in cols.items() if c in real}

    def fit(groups):
        out = {}
        for key, g in groups:
            if len(g) >= WEAR_MIN_LAPS:
                out[key] = {w: _slope(g, c) for w, c in cols.items()}
        return pd.DataFrame.from_dict(out, orient="index")

    team = fit(real.groupby(["round", "team", "compound"]))
    field = fit(real.groupby(["round", "compound"]))
    overall = fit(real.groupby("compound"))
    keys = real[["round", "team", "compound"]].drop_duplicates()
    rows = []
    for r, t, c in keys.itertuples(index=False):
        row = {"round": r, "team": t, "compound": c}
        for w in cols:
            for table, key in ((team, (r, t, c)), (field, (r, c)), (overall, c)):
                if key in table.index and pd.notna(table.at[key, w]):
                    row[w] = table.at[key, w]
                    break
        rows.append(row)
    return pd.DataFrame(rows)


def to_runs(real: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """runs: one row per stint (run_id, round, event, driver, team, engine, their pace
    that weekend, the weekend's facts and the run's specs, and the run's own pace against
    its team); laps: run_id and what changes lap by lap, in order, with lap and sector
    pace against the run's level, so the generator learns only what moves within a run."""
    real = real.copy()
    real = real.merge(levels(real), on=["round", "team"], how="left")
    real["ratio"] = pd.to_numeric(real["ratio"], errors="coerce")
    real["run_id"] = (
        real["round"].astype(str) + "-" + real["driver"] + "-" + real["stint"].astype(str)
    )
    first = real.groupby("run_id").head(1).set_index("run_id")
    weekend = _weekend_columns(real)
    real["run_pace"] = real.groupby("run_id")["ratio"].transform("median") / real["team_pace"]
    first = real.groupby("run_id").head(1).set_index("run_id")
    weekend = [c for c in weekend if c not in {*LEVELS, "engine", "team_vs_engine"}]
    level_cols = [c for c in LEVELS if c in first]
    runs = first[["round", "event", "driver", "team", "engine", *level_cols, "team_vs_engine"]]
    runs = runs.copy()
    runs = runs.join(first[[c for c in weekend if c not in runs]])
    runs["compound"] = first["compound"]
    runs["compound_rank"] = first["compound_rank"]
    runs["fresh_tyre"] = first["fresh_tyre"]
    runs["stint_start_lap"] = first["lap_number"]
    runs["start_tyre_life"] = first["tyre_life_laps"]
    runs["race_laps"] = first["lap_number"] + first["laps_remaining"]
    runs["run_pace"] = first["run_pace"]  # generated: how this run sits against its team
    runs = runs.loc[:, ~runs.columns.duplicated()].reset_index()
    level = real["team_pace"] * real["run_pace"]
    real["ratio"] = real["ratio"] / level
    for k in sectors.SECTORS:
        col = f"s{k}_ratio"
        if col in real:
            sector_level = real[f"team_s{k}_pace"] * real["run_pace"]
            real[col] = pd.to_numeric(real[col], errors="coerce") / sector_level
    # Tyre wear and fuel, measured per team and compound, taken out lap by lap: the
    # generator learns what is left and the real wear is put back, so it cannot flatten.
    real["_c"] = _centred(real)
    worn = wear(real)
    real = real.merge(worn, on=["round", "team", "compound"], how="left")
    runs = runs.merge(worn, on=["round", "team", "compound"], how="left")
    for w, col in (("wear", "ratio"), *((f"wear_s{k}", f"s{k}_ratio") for k in sectors.SECTORS)):
        if w in real:
            real[col] = real[col] - real[w].fillna(0) * real["_c"]
    real = real.drop(columns=["_c", *[w for w in WEAR if w in real]])
    per_lap = [c for c in real if c not in {*runs.columns, *KEYS, "stint", "session_id", *DERIVED}]
    laps = real[["run_id", *per_lap]].reset_index(drop=True)
    return runs, laps


def test_plan(runs: pd.DataFrame, laps_per_run: float, rng_seed: int = 0) -> pd.DataFrame:
    """The runs to generate, as seed rows for the runs table: every driver at every
    weekend they raced, on each dry compound used there, new and used sets, heavy, medium
    and light fuel, repeated until each driver has about LAPS_PER_DRIVER laps and the
    whole plan at least MIN_ROWS. A weekend's facts are the driver's real ones."""
    rng = np.random.default_rng(rng_seed)
    drivers = runs["driver"].nunique()
    per_driver = max(LAPS_PER_DRIVER, int(np.ceil(MIN_ROWS / drivers)))
    runs_per_driver = int(np.ceil(per_driver / laps_per_run * 1.1))  # runs vary in length
    weekend = runs.drop_duplicates(["round", "driver"]).set_index(["round", "driver"])
    facts = [c for c in runs if c not in {"run_id", "run_pace", *SPECS}]
    plan = []
    for driver, mine in weekend.groupby(level="driver"):
        options = []
        for (rnd, _), row in mine.iterrows():
            here = runs[runs["round"] == rnd]
            ranks = here.groupby("compound")["compound_rank"].first()
            race_laps = int(here["race_laps"].max())
            for compound in [c for c in DRY if c in ranks.index]:
                for fresh in (1, 0):
                    for start in FUEL.values():
                        options.append(
                            (rnd, row, compound, ranks[compound], fresh, start, race_laps)
                        )
        for i in range(runs_per_driver):
            rnd, row, compound, rank, fresh, start, race_laps = options[i % len(options)]
            lap = max(2, int(start * race_laps) + int(rng.integers(0, 4)))
            spec = {
                "compound": compound,
                "compound_rank": rank,
                "fresh_tyre": fresh,
                "stint_start_lap": lap,
                "start_tyre_life": 1 if fresh else int(rng.integers(3, 7)),
                "race_laps": race_laps,
            }
            plan.append(
                {
                    **row[[c for c in facts if c in row]].to_dict(),
                    "round": rnd,
                    "driver": driver,
                    **spec,
                    "run_id": f"syn-{driver}-{i}",
                }
            )
    plan = pd.DataFrame(plan)
    worn = [w for w in WEAR if w in runs]
    if worn:
        by_team = runs.groupby(["round", "team", "compound"])[worn].first()
        by_field = runs.groupby(["round", "compound"])[worn].median()
        by_compound = runs.groupby("compound")[worn].median()
        plan = plan.drop(columns=[w for w in worn if w in plan])
        for w in worn:
            plan[w] = [
                by_team[w].get((r, t, c), by_field[w].get((r, c), by_compound[w].get(c)))
                for r, t, c in plan[["round", "team", "compound"]].itertuples(index=False)
            ]
    return plan[[c for c in runs.columns if c != "run_pace"]]


def train_generate(
    runs: pd.DataFrame, laps: pd.DataFrame, plan: pd.DataFrame, minutes: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """In the task: train a MOSTLY AI generator in local mode on runs and their laps (a
    sequence per run, with the run as its context), then write laps for the planned
    runs. Returns the synthetic runs, laps and the generator's accuracy figures."""
    from mostlyai.sdk import MostlyAI

    mostly = MostlyAI(local=True)
    # Every column listed (the key among them, as the SDK requires once any is); the
    # names are categories, the rest left to the SDK to read.
    categorical = [
        {"name": c, "model_encoding_type": "TABULAR_CATEGORICAL"}
        if c in ("event", "driver", "team", "engine", "compound")
        else {"name": c}
        for c in runs
    ]
    model = {
        "max_training_time": minutes,
        # Keep the real ranges: these are lap times, not people, and the extremes (slow
        # cars, old tyres) are what the pace model has to learn.
        "value_protection": False,
        "enable_model_report": True,
    }
    generator = mostly.train(
        config={
            "name": "f1-2026-test-runs",
            "tables": [
                {
                    "name": "runs",
                    "data": runs,
                    "primary_key": "run_id",
                    "columns": categorical,
                    "tabular_model_configuration": dict(model),
                },
                {
                    "name": "laps",
                    "data": laps,
                    "foreign_keys": [
                        {"column": "run_id", "referenced_table": "runs", "is_context": True}
                    ],
                    "tabular_model_configuration": dict(model),
                },
            ],
        },
        progress_bar=False,
    )
    dataset = mostly.generate(generator, seed={"runs": plan}, progress_bar=False)
    data = dataset.data()
    accuracy = {}
    try:
        accuracy = {t.name: t.tabular_model_metrics.model_dump() for t in generator.tables}
    except AttributeError:
        pass
    return data["runs"], data["laps"], accuracy


def from_runs(runs: pd.DataFrame, laps: pd.DataFrame) -> pd.DataFrame:
    """One row per synthetic lap: the run's facts and specs joined on, then lap number,
    tyre age, fuel, lap and sector times and the stint history worked out again."""
    d = laps.merge(runs, on="run_id", how="inner", suffixes=("", "_run"))
    d = d.loc[:, ~d.columns.str.endswith("_run")]
    pos = d.groupby("run_id").cumcount()
    num = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    d["lap_number"] = num("stint_start_lap") + pos
    d["tyre_life_laps"] = num("start_tyre_life") + pos
    d["laps_remaining"] = num("race_laps") - d["lap_number"]
    d = d[d["laps_remaining"] >= 0].copy()
    d["race_fraction"] = d["lap_number"] / num("race_laps").loc[d.index]
    run_pace = num("run_pace").loc[d.index]
    d["run_id"] = d["run_id"].astype(str)
    centre = _centred(d)
    if "wear" in d:
        d["ratio"] = (
            pd.to_numeric(d["ratio"], errors="coerce") + num("wear").loc[d.index].fillna(0) * centre
        )
    d["ratio"] = (
        pd.to_numeric(d["ratio"], errors="coerce") * num("team_pace").loc[d.index] * run_pace
    )
    d["lap_time_ms"] = d["ratio"] * pd.to_numeric(d["reference_ms"], errors="coerce")
    by = d.groupby("run_id")
    d["last_ratio"] = by["ratio"].shift()
    d["stint_median_ratio"] = by["ratio"].transform(lambda s: s.shift().expanding().median())
    for k in sectors.SECTORS:
        col = f"s{k}_ratio"
        if col in d and f"team_s{k}_pace" in d:
            worn = pd.to_numeric(d.get(f"wear_s{k}", 0), errors="coerce")
            d[col] = (
                (
                    pd.to_numeric(d[col], errors="coerce")
                    + pd.Series(worn, index=d.index).fillna(0) * centre
                )
                * pd.to_numeric(d[f"team_s{k}_pace"], errors="coerce")
                * run_pace
            )
            share = pd.to_numeric(d[f"share_s{k}"], errors="coerce")
            d[f"sector{k}_ms"] = d[col] * pd.to_numeric(d["reference_ms"], errors="coerce") * share
            d[f"last_s{k}_ratio"] = by[col].shift()
            d[f"stint_median_s{k}_ratio"] = by[col].transform(
                lambda s: s.shift().expanding().median()
            )
    d["clean"] = 1
    return d.reset_index(drop=True)


def compare(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict:
    """The statistics that matter for pace, real against synthetic: each numeric
    column's mean, spread and quartiles; pace by tyre and by team; how pace falls with
    tyre age; and how the qualifying gap carries into race pace."""

    def numeric(frame):
        return frame.select_dtypes("number")

    real = real.assign(engine=engine_of(real))
    synthetic = synthetic.assign(engine=engine_of(synthetic))
    cols = [c for c in numeric(real) if c in synthetic]
    stats = {}
    for c in cols:
        r, s = real[c].astype(float), pd.to_numeric(synthetic[c], errors="coerce")
        stats[c] = {
            "real_mean": r.mean(),
            "syn_mean": s.mean(),
            "real_std": r.std(),
            "syn_std": s.std(),
            "real_q": r.quantile([0.05, 0.5, 0.95]).round(5).tolist(),
            "syn_q": s.quantile([0.05, 0.5, 0.95]).round(5).tolist(),
            "real_missing": r.isna().mean(),
            "syn_missing": s.isna().mean(),
        }

    def by(frame, key):
        if key not in frame:
            return {}
        return frame.groupby(key)["ratio"].agg(["mean", "size"]).round(5).to_dict("index")

    def slope(frame):
        f = frame[["tyre_life_laps", "ratio"]].dropna().astype(float)
        return float(np.polyfit(f["tyre_life_laps"], f["ratio"], 1)[0]) if len(f) > 10 else None

    def in_run(frame):
        """Pace change a lap within a run, by compound: wear and fuel as a run sees it."""
        f = frame.assign(ratio=pd.to_numeric(frame["ratio"], errors="coerce"))
        if "run_id" not in f:
            f["run_id"] = f["round"].astype(str) + f["driver"].astype(str) + f["stint"].astype(str)
        f["_c"] = f.groupby("run_id").cumcount()
        return {c: _slope(g, "ratio") for c, g in f.groupby("compound")}

    def corr(frame, a, b):
        if a in frame and b in frame:
            return float(frame[a].astype(float).corr(frame[b].astype(float)))
        return None

    pairs = [
        ("team_quali_gap", "ratio"),
        ("last_ratio", "ratio"),
        ("stint_median_ratio", "ratio"),
        ("tyre_life_laps", "ratio"),
        ("field_drift", "ratio"),
    ]
    return {
        "rows": {"real": len(real), "synthetic": len(synthetic)},
        "columns": stats,
        "ratio_by_compound": {"real": by(real, "compound"), "syn": by(synthetic, "compound")},
        "ratio_by_team": {"real": by(real, "team"), "syn": by(synthetic, "team")},
        "ratio_by_engine": {"real": by(real, "engine"), "syn": by(synthetic, "engine")},
        "tyre_slope": {"real": slope(real), "syn": slope(synthetic)},
        "wear_in_run": {"real": in_run(real), "syn": in_run(synthetic)},
        "correlations": {
            f"{a}~{b}": {"real": corr(real, a, b), "syn": corr(synthetic, a, b)} for a, b in pairs
        },
    }


def _flag(values: pd.Series) -> pd.Series:
    """A true/false mark from what the generator writes back: 1/0 or "True"/"False"."""
    text = values.astype(str).str.strip().str.lower()
    return text.isin(["1", "1.0", "true"])


def combine(laps: pd.DataFrame, synthetic: pd.DataFrame) -> pd.DataFrame:
    """The training table with the synthetic laps added as round 0 of 2026."""
    syn = synthetic.copy()
    for c in ("clean", "clean_racing"):
        if c in syn:
            syn[c] = _flag(syn[c])
    syn = syn.assign(
        season=SEASON,
        round=SYNTHETIC_ROUND,
        event="synthetic",
        driver="SYN-" + syn["driver"].astype(str),
        synthetic=True,
    )
    if "wet_clean" in laps:
        syn["wet_clean"] = False
    if "clean_racing_wet" in laps:
        syn["clean_racing_wet"] = syn["clean_racing"]
    for c in syn:
        if c in laps and laps[c].dtype.kind in "fiu" and syn[c].dtype == object:
            syn[c] = pd.to_numeric(syn[c], errors="coerce")
    real = laps.assign(synthetic=False)
    return pd.concat([real, syn[[c for c in syn if c in real]]], ignore_index=True)


def write(table: pd.DataFrame, folder: str | Path, name: str) -> Path:
    path = Path(folder) / f"{name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path
