"""Power units: each track's energy rules, and each driver's parts, from the FIA.

Two kinds of document a Grand Prix, posted on the FIA's site before and during the
weekend (2026 on; the energy rules are new with the 2026 power units):

    Power Unit Information        the track's energy rules: the most a car may recharge
                                  per lap (race, qualifying, out laps), the lap distance
                                  run power-limited, the overtake detection and
                                  activation points
    New PU elements for this      each driver fitting a new power-unit element: engine
    Competition                   (ICE), turbo (TC), MGU-K, battery (ES), control
                                  electronics (CE), exhaust (EXH), ancillaries (PU-ANC),
                                  with how many of that kind they had used before

    download_season   saves both into the raw zone (raw/fia/power_unit/season=YYYY/)
    energy_rules      one row per event: track energy limits (ENERGY_RULES)
    new_elements      one row per driver, event and element fitted
    element_ages      per (season, round, driver): how many of each element used so far
                      and races since the battery was changed (BATTERY_FEATURES)

Everything here is published before the race starts, so it is known to a pre-race model.
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

from f1telemetry.ingestion import upgrades as fia

RAW = "fia/power_unit"
KINDS = {"info": "power_unit_information", "new": "new_pu_elements"}
ELEMENTS = ["ICE", "TC", "MGU-K", "ES", "CE", "EXH", "ANC"]  # FIA names, "PU-" dropped
ENERGY_RULES = ["max_recharge_race_mj", "max_recharge_quali_mj", "power_limited_m"]
BATTERY_FEATURES = ["es_used", "es_new", "races_since_es", "pu_elements_new"]


def document_links(season: int) -> dict[str, dict[str, list[str]]]:
    """Each Grand Prix with its power-unit documents of each kind, oldest first."""
    url = f"{fia.SITE}{fia.CHAMPIONSHIP}/season/{fia.SEASON_PAGES[season]}"
    pattern = rf"{fia.CHAMPIONSHIP}/season/[^\"]*/event/[^\"]*"
    events = fia._links(fia._get(url).decode(), pattern)
    found = {}
    for event_path in events:
        event = urllib.parse.unquote(event_path.rsplit("/event/", 1)[1])
        if "Grand Prix" not in event:
            continue
        html = fia._get(fia.SITE + event_path).decode()
        pdfs = fia._links(html, r"/[^\"]*decision-document/[^\"]*\.pdf")
        own = [p for p in pdfs if urllib.parse.unquote(p).rsplit("/", 1)[1].startswith(str(season))]
        found[event] = {k: [p for p in own if name in p] for k, name in KINDS.items()}
    return found


def download_season(season: int, raw: str | Path) -> list[Path]:
    """Save every power-unit document of the season, skipping ones already there."""
    out = Path(raw) / RAW / f"season={season}"
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for event, kinds in document_links(season).items():
        for kind, links in kinds.items():
            for i, link in enumerate(links):
                path = out / f"{event}__{kind}__{i}.pdf"
                if not path.exists():
                    body = fia._get(fia.SITE + urllib.parse.quote(link))
                    if not body.startswith(b"%PDF"):
                        continue
                    path.write_bytes(body)
                saved.append(path)
    return saved


def _text(path: Path) -> str:
    import pdfplumber  # only needed here

    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _mj(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"(\d+(?:\.\d+)?)\s*MJ", text)]


def parse_info(text: str) -> dict:
    """The track's energy limits from a Power Unit Information document. The limits row
    reads: race normal lap, race overtake, qualifying, out laps, practice (MJ), then the
    power-limited distance (m)."""
    mj = _mj(text)
    limited = re.search(r"MJ\s+(\d{3,5})\s*m", text)
    return {
        "max_recharge_race_mj": mj[0] if mj else None,
        "max_recharge_quali_mj": mj[2] if len(mj) > 2 else None,
        "power_limited_m": float(limited.group(1)) if limited else None,
    }


ROW = re.compile(r"^\s*(\d{1,2})\s+(.+?)\s+(\d{1,2})\s*$")
HEADER = re.compile(r"Previously used\s+([A-Z][A-Z0-9-]*)")


def parse_new(text: str) -> list[dict]:
    """Each driver and element in a New PU elements document: the rows of each table,
    whose header names the element ("Number Car Driver Previously used ES")."""
    rows, kind = [], None
    for line in text.splitlines():
        header = HEADER.search(line)
        if header:
            kind = header.group(1).replace("PU-", "") if header.group(1) != "PU-ANC" else "ANC"
            continue
        found = ROW.match(line)
        if kind and found:
            number, car_driver, before = found.groups()
            rows.append(
                {
                    "driver_number": int(number),
                    "car_driver": car_driver,
                    "element": kind,
                    "previously_used": int(before),
                }
            )
    return rows


def _round_of(event: str, season: int, curated: Path) -> int | None:
    sessions = pd.read_parquet(curated / "sessions", columns=["season", "round", "event"])
    match = sessions[(sessions["season"] == season) & (sessions["event"] == event)]
    return int(match["round"].iloc[0]) if len(match) else None


def build(raw: str | Path, curated: str | Path, season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """energy_rules and new_elements for a season from its saved documents."""
    raw, curated = Path(raw), Path(curated)
    rules, new = [], []
    for path in sorted((raw / RAW / f"season={season}").glob("*.pdf")):
        event, kind, _ = path.stem.split("__")
        rnd = _round_of(fia.EVENT_NAMES.get(event, event), season, curated)
        if rnd is None:
            continue
        text = _text(path)
        if kind == "info":
            rules.append({"season": season, "round": rnd, **parse_info(text)})
        else:
            new += [{"season": season, "round": rnd, **r} for r in parse_new(text)]
    rules = pd.DataFrame(rules).drop_duplicates(["season", "round"], keep="last")
    new = pd.DataFrame(new).drop_duplicates()
    return rules, new


def element_ages(new: pd.DataFrame, weekends: pd.DataFrame) -> pd.DataFrame:
    """BATTERY_FEATURES for each (season, round, driver_number) in weekends. Every
    driver starts the season on new elements (the first round's first document says so):
    es_used             batteries used so far this season, this weekend's included
    es_new              a new battery fitted this weekend (1) or not (0)
    races_since_es      races since the battery in the car was fitted
    pu_elements_new     power-unit elements fitted new this weekend, all kinds
    """
    rows = []
    for (season, number), group in weekends.groupby(["season", "driver_number"]):
        fitted = new[(new["season"] == season) & (new["driver_number"] == number)]
        es = fitted[fitted["element"] == "ES"]
        first = int(group["round"].min())
        for rnd in sorted(group["round"].unique()):
            here = fitted[fitted["round"] == rnd]
            before = es[es["round"] <= rnd]
            last = int(before["round"].max()) if len(before) else first
            rows.append(
                {
                    "season": season,
                    "round": rnd,
                    "driver_number": number,
                    "es_used": float(before["previously_used"].max() + 1) if len(before) else 1.0,
                    "es_new": float(len(here[here["element"] == "ES"]) > 0 or rnd == first),
                    "races_since_es": float(rnd - last),
                    "pu_elements_new": float(here["element"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def write(raw: str | Path, curated: str | Path, season: int) -> None:
    """curated/pu_energy_rules and curated/pu_elements for the season."""
    rules, new = build(raw, curated, season)
    for name, table in (("pu_energy_rules", rules), ("pu_elements", new)):
        out = Path(curated) / name / f"season={season}"
        out.mkdir(parents=True, exist_ok=True)
        table.drop(columns="season").to_parquet(out / "part.parquet", index=False)


def add_to_laps(laps: pd.DataFrame, curated: str | Path) -> pd.DataFrame:
    """The lap table with BATTERY_FEATURES and ENERGY_RULES (2026 on; missing before)."""
    curated = Path(curated)
    laps = laps.drop(columns=[c for c in BATTERY_FEATURES + ENERGY_RULES if c in laps])
    weekends = laps[["season", "round", "driver_number"]].drop_duplicates().dropna()
    weekends = weekends.astype({"driver_number": int})
    parts = []
    for folder in sorted((curated / "pu_elements").glob("season=*")):
        season = int(folder.name.split("=")[1])
        new = pd.read_parquet(folder)
        parts.append(
            element_ages(new.assign(season=season), weekends[weekends["season"] == season])
        )
    key = ["season", "round", "driver_number"]
    numbers = laps["driver_number"]
    laps = laps.assign(driver_number=pd.to_numeric(numbers, errors="coerce"))
    if parts:
        ages = pd.concat(parts, ignore_index=True)
        laps = laps.merge(ages.astype({"driver_number": float}), on=key, how="left")
    rules_dir = curated / "pu_energy_rules"
    if rules_dir.exists():
        rules = pd.read_parquet(rules_dir)
        rules["season"] = rules["season"].astype(int)
        rules = rules.drop_duplicates(["season", "round"])
        laps = laps.merge(
            rules[["season", "round", *ENERGY_RULES]], on=["season", "round"], how="left"
        )
    laps["driver_number"] = numbers.values
    for c in BATTERY_FEATURES + ENERGY_RULES:
        laps[c] = laps[c].astype(float) if c in laps else np.nan
    return laps
