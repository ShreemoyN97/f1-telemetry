"""Car design specs: how each team's car is built, one row per season and team.

F1DB (an open database, github.com/f1db/f1db) says which car each team raced and whose
engine it used. Each car's Wikipedia page gives the rest in a fixed box of facts, most
of it from the team's own technical specification. Both are saved in the raw zone.

    car_specs: one row per (season, team)
      chassis                 the car's name, e.g. McLaren MCL38
      engine_maker            who built the engine, whatever its badge (TAG Heuer was Renault)
      engine_<maker>          1 for the car's engine maker
      works_engine            1 when the team builds its own engine or is its partner
      front_pullrod           1 pull-rod front suspension, 0 push-rod
      rear_pullrod            the same at the rear
      own_gearbox             1 when the team makes its gearbox, 0 when it buys one
      brake_maker             brembo, carbone industrie, ap racing, as the page names it
      plus the page's text for suspension, gearbox, brakes and weight, for reading

The specs are fixed before the season, so every column is known at every race. They
change once a year, so they describe what kind of car it is more than how fast it is.
"""

from __future__ import annotations

import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from f1telemetry.ingestion.upgrades import team_key

F1DB_RELEASE = "https://api.github.com/repos/f1db/f1db/releases/latest"
WIKIPEDIA = "https://en.wikipedia.org/w/api.php"
AGENT = "f1telemetry personal research (one request every few seconds)"
PAUSE_S = 3.0
RAW_F1DB = "f1db/csv"
RAW_PAGES = "wikipedia/cars"
ENGINES = ("mercedes", "ferrari", "honda", "renault", "red_bull_ford", "audi")
# Engines raced under a sponsor's or partner's badge, by who built them.
BADGES = {
    "tag-heuer": "renault",  # Red Bull, 2018
    "bwt-mercedes": "mercedes",  # Racing Point, 2019-20
    "honda-rbpt": "honda",
    "rbpt": "honda",  # Honda-built, run by Red Bull Powertrains, 2022-23
    "red-bull-ford": "red_bull_ford",  # from 2026
}
# A works team builds its engine, or is the maker's partner team.
WORKS = {
    ("mercedes", "mercedes"),
    ("ferrari", "ferrari"),
    ("alpine", "renault"),
    ("red_bull", "honda"),
    ("red_bull", "red_bull_ford"),
    ("sauber", "audi"),
}
BRAKES = ("brembo", "carbone industrie", "ap racing", "carbon industrie")
# The box of facts: "{{Infobox racing car", or its short name "{{Racing car".
BOX = re.compile(r"\{\{\s*(?:Infobox[ _]+)?racing[ _]+car", re.I)
FIELDS = [
    "front_suspension",
    "rear_suspension",
    "gearbox_name",
    "brakes",
    "weight",
    "wheelbase",
]
FEATURES = [
    *[f"engine_{m}" for m in ENGINES],
    "works_engine",
    "front_pullrod",
    "rear_pullrod",
    "own_gearbox",
]


def _context() -> ssl.SSLContext:
    import certifi

    return ssl.create_default_context(cafile=certifi.where())


def _get(url: str, tries: int = 5) -> bytes:
    """One request, then a pause. Told to slow down (429), it waits and tries again."""
    import urllib.error

    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60, context=_context()) as response:
                body = response.read()
            time.sleep(PAUSE_S)
            return body
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 30 * (attempt + 1)))
    raise RuntimeError("unreachable")


def download_f1db(raw: str | Path) -> Path:
    """The latest F1DB release as CSV files, in raw/f1db/csv."""
    import io
    import zipfile

    release = json.loads(_get(F1DB_RELEASE))
    asset = next(a for a in release["assets"] if a["name"] == "f1db-csv.zip")
    out = Path(raw) / RAW_F1DB
    out.mkdir(parents=True, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(_get(asset["browser_download_url"]))).extractall(out)
    (out / "_release.txt").write_text(release["tag_name"] + "\n")
    return out


def f1db_cars(raw: str | Path, seasons: list[int]) -> pd.DataFrame:
    """Each team's car and engine maker per season, from F1DB."""
    d = Path(raw) / RAW_F1DB
    entries = pd.read_csv(d / "f1db-seasons-entrants-chassis.csv")
    chassis = pd.read_csv(d / "f1db-chassis.csv")[["id", "fullName"]]
    cars = entries[entries["year"].isin(seasons)].merge(
        chassis.rename(columns={"id": "chassisId", "fullName": "chassis"}), on="chassisId"
    )
    cars = cars.rename(columns={"year": "season", "engineManufacturerId": "engine_maker"})
    cars["key"] = cars["constructorId"].map(team_key)
    cars["engine_maker"] = cars["engine_maker"].replace(BADGES)
    # A team renamed mid-season (Force India to Racing Point, 2018) raced one car.
    cars = cars.drop_duplicates(["season", "key"])
    return cars[["season", "key", "constructorId", "chassisId", "chassis", "engine_maker"]]


def _clean(value: str) -> str:
    """Wiki markup to plain text: links to their words, references and templates out."""
    v = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", value, flags=re.S)
    v = re.sub(r"\{\{(?:convert|cvt)\|([^|}]+)\|([^|}]+)[^}]*\}\}", r"\1 \2", v)
    for _ in range(3):
        v = re.sub(r"\{\{[^{}]*\}\}", "", v)
    v = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", v)
    v = re.sub(r"<[^>]+>", " ", v)
    return " ".join(v.split())


def infobox(wikitext: str) -> dict[str, str]:
    """The fields of a page's racing car infobox, as plain text."""
    found = BOX.search(wikitext)
    if not found:
        return {}
    start = found.start()
    depth, end = 0, len(wikitext)
    for m in re.finditer(r"\{\{|\}\}", wikitext[start:]):
        depth += 1 if m.group() == "{{" else -1
        if depth == 0:
            end = start + m.end()
            break
    body = wikitext[start + 2 : end - 2]
    fields = {}
    for m in re.finditer(r"\n\s*\|\s*([a-z_]+)\s*=(.*?)(?=\n\s*\|\s*[a-z_]+\s*=|\Z)", body, re.S):
        fields[m.group(1)] = _clean(m.group(2))
    return fields


def _model_tokens(name: str) -> set[str]:
    """The parts of a car's name with a digit in them: MCL38, W09, RB14, C37."""
    tokens = re.split(r"[\s\-.+]", name.lower())
    return {t for t in tokens if re.search(r"\d", t) and t != "f1"}  # "Mercedes W13"


def find_page(chassis: str) -> str | None:
    """The Wikipedia page title for a car: the first search result whose title holds
    the car's model number, so the W08 page is never taken for the W09."""
    query = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": f"{chassis} Formula One car",
            "srlimit": 5,
            "format": "json",
            "formatversion": 2,
        }
    )
    hits = json.loads(_get(f"{WIKIPEDIA}?{query}"))["query"]["search"]
    need = _model_tokens(chassis)
    for hit in hits:
        if need and need <= _model_tokens(hit["title"]):
            return hit["title"]
    return None


def fetch_page(title: str) -> str:
    query = urllib.parse.urlencode(
        {
            "action": "parse",
            "page": title,
            "prop": "wikitext",
            "format": "json",
            "formatversion": 2,
            "redirects": 1,
        }
    )
    return json.loads(_get(f"{WIKIPEDIA}?{query}"))["parse"]["wikitext"]


def download_pages(raw: str | Path, seasons: list[int]) -> list[Path]:
    """Each car's Wikipedia page as raw/wikipedia/cars/<chassisId>.json, skipping saved
    ones. A car with no page found is saved empty and tried again on the next run."""
    out = Path(raw) / RAW_PAGES
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for car in f1db_cars(raw, seasons).drop_duplicates("chassisId").itertuples():
        path = out / f"{car.chassisId}.json"
        if path.exists() and BOX.search(json.loads(path.read_text())["wikitext"]):
            saved.append(path)
            continue
        title, text = car.chassis, ""
        try:
            text = fetch_page(title)  # the car's own name is usually its page
        except (KeyError, urllib.error.HTTPError):
            pass
        if not BOX.search(text):
            title = find_page(car.chassis)
            text = fetch_page(title) if title else ""
        path.write_text(json.dumps({"chassis": car.chassis, "title": title, "wikitext": text}))
        saved.append(path)
    return saved


def _pullrod(text: str) -> float:
    t = text.lower().replace("-", "").replace(" ", "")
    if "pullrod" in t:
        return 1.0
    return 0.0 if "pushrod" in t else float("nan")


def specs_row(car, fields: dict[str, str]) -> dict:
    """One car's specs from its F1DB row and its page's infobox fields."""
    brakes = fields.get("brakes", "").lower()
    gearbox = fields.get("gearbox_name", "").lower()
    team = car.key.replace("_", " ")
    maker = car.engine_maker
    return {
        "season": car.season,
        "key": car.key,
        "chassis": car.chassis,
        "engine_maker": maker,
        "works_engine": float((car.key, maker) in WORKS),
        **{f"engine_{m}": float(maker == m) for m in ENGINES},
        "front_pullrod": _pullrod(fields.get("front_suspension", "")),
        "rear_pullrod": _pullrod(fields.get("rear_suspension", "")),
        # Own gearbox: the box names the team (or its old name), not another maker.
        "own_gearbox": (
            float("nan")
            if not gearbox
            else float(team_key(gearbox) == car.key or team in gearbox or "own" in gearbox)
        ),
        "brake_maker": next((b.replace("carbon ", "carbone ") for b in BRAKES if b in brakes), ""),
        **{f: fields.get(f, "") for f in FIELDS},
    }


def build_car_specs(raw: str | Path, curated: str | Path, seasons: list[int]) -> pd.DataFrame:
    """car_specs for our teams: one row per (season, team) with its car's specs."""
    raw, curated = Path(raw), Path(curated)
    rows = []
    for car in f1db_cars(raw, seasons).itertuples():
        path = raw / RAW_PAGES / f"{car.chassisId}.json"
        page = json.loads(path.read_text()) if path.exists() else {"wikitext": ""}
        rows.append(specs_row(car, infobox(page["wikitext"])) | {"page": page.get("title")})
    specs = pd.DataFrame(rows)
    teams = pd.read_parquet(curated / "drivers", columns=["session_id", "team"]).dropna()
    teams["season"] = teams["session_id"].str[:4].astype(int)
    teams = teams.drop_duplicates(["season", "team"])[["season", "team"]]
    teams["key"] = teams["team"].map(team_key)
    out = teams.merge(specs, on=["season", "key"], how="left").drop(columns="key")
    return out.sort_values(["season", "team"]).reset_index(drop=True)
