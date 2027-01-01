"""Car upgrades: the parts each team brings to each race, from the FIA's documents.

Since 2024 every team declares, before each Grand Prix, each aerodynamic or bodywork
part it has changed since the last race, with the reason (performance, a track-specific
part, reliability). The FIA posts these as one "Car Presentation Submissions" PDF a race.

    download_season  saves each race's PDF into the raw zone, skipping ones already there
    parse_document   reads one PDF into one row per declared part
    build_upgrades   the curated table: every part, matched to our season, round and team
    upgrade_features one row per (season, round, team), the features the models use:
      upgrade_parts           parts new at this race
      upgrade_perf_parts      of those, declared for performance
      upgrade_parts_season    parts brought at earlier races this season
      races_since_upgrade     races since the team last brought a performance part
      upgrade_<area>_parts    parts new at this race in each area of the car: front wing,
                              rear wing, beam wing, floor, cooling (engine cover, sidepods,
                              louvres), brake ducts (the corners), suspension
      low_drag_parts          circuit-specific parts cut for drag: a low-downforce wing
      extra_cooling_parts     circuit-specific parts for more cooling: a hot race

The documents are published on the Friday of the race weekend, before qualifying, so
every column is known at the start of the race.
"""

from __future__ import annotations

import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

SITE = "https://www.fia.com"
CHAMPIONSHIP = "/documents/championships/fia-formula-one-world-championship-14"
SEASON_PAGES = {2024: "season-2024-2043", 2025: "season-2025-2071", 2026: "season-2026-2072"}
FIRST_SEASON = 2024  # earlier seasons have no such document
# The FIA's name for a race, where it differs from the timing data's.
EVENT_NAMES = {"Barcelona-Catalunya Grand Prix": "Barcelona Grand Prix"}
AGENT = "f1telemetry personal research (one request every few seconds)"
PAUSE_S = 3.0  # between requests to the FIA's site
RAW = "fia/car_presentation"  # under the raw zone
PERFORMANCE = "performance"
COLUMNS = [
    "season",
    "event",
    "team_fia",
    "item",
    "component",
    "area",
    "reason",
    "reason_kind",
    "purpose",
    "change",
]
# The car's areas, from the FIA's own part names; first match wins, so the beam wing is
# not read as a rear wing and a wing endplate stays with its wing.
AREAS = [
    ("beam_wing", ("beam",)),
    ("rear_wing", ("rear wing",)),
    ("front_wing", ("front wing",)),
    ("floor", ("floor", "diffuser", "fence")),
    ("cooling", ("coke", "engine cover", "louvre", "sidepod", "intake", "cooling", "inlet")),
    ("brake_ducts", ("corner", "brake")),  # the duct and winglets around each wheel
    ("suspension", ("suspension",)),
    ("nose", ("nose",)),
]
# What a circuit-specific part is for: a wing cut for drag, more cooling, or balance.
PURPOSES = ("drag", "cooling", "balance")
AREA_FEATURES = [f"upgrade_{a}_parts" for a, _ in AREAS[:7]]
PURPOSE_FEATURES = ["low_drag_parts", "extra_cooling_parts"]
FEATURES = [
    "upgrade_parts",
    "upgrade_perf_parts",
    "upgrade_parts_season",
    "races_since_upgrade",
    *AREA_FEATURES,
    *PURPOSE_FEATURES,
]


def _get(url: str) -> bytes:
    import ssl

    import certifi  # the system Python may have no certificates of its own

    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=60, context=context) as response:
        body = response.read()
    time.sleep(PAUSE_S)
    return body


def _links(html: str, pattern: str) -> list[str]:
    """Every quoted address matching pattern: links, and the season page's race menu."""
    return sorted(set(re.findall(rf'"({pattern})"', html)))


def document_links(season: int) -> dict[str, str]:
    """Each Grand Prix of the season with its car presentation PDF, by event name."""
    season_url = f"{SITE}{CHAMPIONSHIP}/season/{SEASON_PAGES[season]}"
    events = _links(_get(season_url).decode(), rf"{CHAMPIONSHIP}/season/[^\"]*/event/[^\"]*")
    found = {}
    for event_path in events:
        event = urllib.parse.unquote(event_path.rsplit("/event/", 1)[1])
        if "Grand Prix" not in event:
            continue  # testing
        html = _get(SITE + event_path).decode()
        # Every page also lists the latest documents: keep only this season's.
        pdfs = [
            p
            for p in _links(html, r"/[^\"]*decision-document/[^\"]*\.pdf")
            if re.search(r"car.presentation", p, re.I)
            and urllib.parse.unquote(p).rsplit("/", 1)[1].startswith(str(season))
        ]
        if pdfs:
            found[event] = pdfs[-1]  # a corrected version sorts last
    return found


def download_season(season: int, raw: str | Path) -> list[Path]:
    """Save the season's documents as raw/fia/car_presentation/season=YYYY/<event>.pdf."""
    out = Path(raw) / RAW / f"season={season}"
    out.mkdir(parents=True, exist_ok=True)
    saved = []
    for event, link in document_links(season).items():
        path = out / f"{event}.pdf"
        if not path.exists():
            body = _get(SITE + urllib.parse.quote(link))
            if not body.startswith(b"%PDF"):
                continue
            path.write_bytes(body)
        saved.append(path)
    return saved


HEADER = {
    "Updated": "component",
    "Primary": "reason",
    "Geometric": "change",
    "Brief": "how",
}


def reason_kind(reason: str) -> str:
    """The reason's category: performance, circuit specific, reliability or other. The
    PDFs' spacing varies ("Perform a n c e"), so it is matched without spaces."""
    r = re.sub(r"\s", "", reason.lower())
    for kind in ("performance", "circuitspecific", "reliability"):
        if kind in r:
            return kind.replace("circuitspecific", "circuit specific")
    return "other"


def part_area(component: str, change: str = "") -> str:
    """The car area a declared part belongs to, from its name, else its description."""
    for text in (component.lower(), change.lower()):
        for area, words in AREAS:
            if any(w in text for w in words):
                return area
    return "other"


def reason_purpose(reason: str) -> str:
    r = reason.lower()
    return next((p for p in PURPOSES if p in r), "")


def parse_page(
    words: list[dict], rules: list[float], walls: list[float] = (), layout: list | None = None
) -> tuple[list[dict], list | None]:
    """Declared parts on one page of the table, and the column layout it used. words:
    pdfplumber words (text, x0, top); rules: the y of each line between rows; walls:
    the x of each line between columns. A column starts at the wall left of its
    header's first word; a page with no header row keeps the layout of the page before.
    A row is the band between two rules holding an item number."""
    heads = {HEADER[w["text"]]: w for w in words if w["text"] in HEADER}

    def start(x: float) -> float:
        left = [w for w in walls if w <= x + 1]
        return max(left) if left else x - 8

    if "component" in heads and "reason" in heads:
        layout = sorted((start(w["x0"]), col) for col, w in heads.items())
        header_top = min(w["top"] for w in heads.values())
    elif layout:
        header_top = 0
    else:
        return [], None
    starts = layout
    number_end = starts[0][0]
    bands = sorted(r for r in rules if r > header_top + 5)
    parts = []
    for top, bottom in zip(bands, bands[1:], strict=False):
        inside = sorted(
            (w for w in words if top <= w["top"] < bottom), key=lambda w: (w["top"], w["x0"])
        )
        number = [w["text"] for w in inside if w["x0"] < number_end and w["text"].isdigit()]
        cols = {col: [] for _, col in starts}
        for w in inside:
            col = next((c for x, c in reversed(starts) if w["x0"] >= x), None)
            if col:
                cols[col].append(w["text"])
        text = {col: " ".join(ws) for col, ws in cols.items()}
        if not number and not (text["component"] and text["reason"]):
            continue  # the header, or an empty row; some teams leave out the number
        parts.append(
            {
                "item": int(number[0]) if number else None,
                "component": text["component"],
                "reason": text["reason"],
                "reason_kind": reason_kind(text["reason"]),
                "change": text.get("change", ""),
                "area": part_area(text["component"], text.get("change", "")),
                "purpose": reason_purpose(text["reason"]),
            }
        )
    return parts, layout


def page_team(text: str) -> str | None:
    """The team a page starts, if it starts one: the line after the page title, or the
    line before the table's header or before "No updates submitted"."""
    lines = [ln.strip() for ln in text.splitlines()]
    if len(lines) > 1 and lines[0].startswith("Car Presentation"):
        return lines[1].strip("*").strip()
    for name, after in zip(lines, lines[1:], strict=False):
        if after.startswith(("Updated", "Primary", "No updates")) and name.split()[0] not in HEADER:
            return name.strip("*").strip()
    return None


def parse_document(path: str | Path) -> pd.DataFrame:
    """One row per declared part in a car presentation PDF."""
    import pdfplumber  # only needed here

    rows, team, layout = [], None, None
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages[1:]:  # the first page is the cover
            team = page_team(page.extract_text() or "") or team
            if not team:
                continue
            # Row borders: thin rectangles or lines across the table.
            rules = [r["top"] for r in page.rects if r["height"] < 2 and r["width"] > 20]
            rules += [ln["top"] for ln in page.lines if ln["width"] > 20]
            rules = sorted({round(r) for r in rules})
            walls = [r["x0"] for r in page.rects if r["width"] < 2 and r["height"] > 10]
            walls += [ln["x0"] for ln in page.lines if ln["height"] > 10]
            parts, layout = parse_page(page.extract_words(), rules, sorted(walls), layout)
            for part in parts:
                rows.append({"team_fia": team, **part})
    parts = pd.DataFrame(rows, columns=COLUMNS[2:])
    parts = parts.drop_duplicates(["team_fia", "component", "reason", "change"])
    parts["item"] = parts.groupby("team_fia").cumcount() + 1  # in the order declared
    return parts.reset_index(drop=True)


def team_key(name: str) -> str:
    """One key per team, whatever its sponsor's or owner's name that year: Toro Rosso,
    AlphaTauri and RB are one team, as are Force India, Racing Point and Aston Martin."""
    n = name.lower().replace("-", " ")
    for key, words in [
        ("rb", ("racing bulls", "cash app", "rb f1", "alphatauri", "toro rosso")),
        ("red_bull", ("red bull",)),
        ("sauber", ("sauber", "stake", "kick", "audi", "alfa romeo")),
        ("aston_martin", ("aston", "force india", "racing point")),
        ("alpine", ("renault",)),
        ("haas", ("haas",)),
        ("mclaren", ("mclaren",)),
        ("ferrari", ("ferrari",)),
        ("mercedes", ("mercedes",)),
        ("alpine", ("alpine",)),
        ("williams", ("williams",)),
        ("cadillac", ("cadillac",)),
    ]:
        if any(w in n for w in words):
            return key
    return n if n != "rb" else "rb"


def build_upgrades(raw: str | Path, curated: str | Path) -> pd.DataFrame:
    """Every declared part, matched to our season, round and team names."""
    raw, curated = Path(raw), Path(curated)
    parts = []
    for path in sorted((raw / RAW).glob("season=*/*.pdf")):
        season = int(path.parent.name.split("=")[1])
        parts.append(parse_document(path).assign(season=season, event=path.stem))
    parts = pd.concat(parts, ignore_index=True)[COLUMNS] if parts else pd.DataFrame(columns=COLUMNS)

    events = pd.read_parquet(curated / "event_layouts")[["season", "round", "event"]]
    parts["event"] = parts["event"].replace(EVENT_NAMES)
    parts = parts.merge(events, on=["season", "event"], how="inner")
    teams = pd.read_parquet(curated / "drivers", columns=["session_id", "team"]).dropna()
    teams["season"] = teams["session_id"].str[:4].astype(int)
    teams = teams.drop_duplicates(["season", "team"])
    teams["key"] = teams["team"].map(team_key)
    parts["key"] = parts["team_fia"].map(team_key)
    parts = parts.merge(teams[["season", "key", "team"]], on=["season", "key"], how="left")
    return parts.drop(columns="key")


def upgrade_features(upgrades: pd.DataFrame, weekends: pd.DataFrame) -> pd.DataFrame:
    """Per (season, round, team) in weekends: parts this race and so far this season.
    A team with no declared parts at a covered race brought none."""
    covered = weekends[weekends["season"] >= FIRST_SEASON]
    covered = covered.drop_duplicates(["season", "round", "team"])[["season", "round", "team"]]
    u = upgrades.copy()
    if "area" not in u:
        u["area"] = [part_area(c, ch) for c, ch in zip(u["component"], u["change"], strict=True)]
    if "purpose" not in u:
        u["purpose"] = u["reason"].map(reason_purpose)
    u["perf"] = u["reason_kind"].eq(PERFORMANCE)
    circuit = u["reason_kind"].eq("circuit specific")
    u["low_drag"] = circuit & u["purpose"].eq("drag")
    u["extra_cooling"] = circuit & u["purpose"].eq("cooling")
    for area, _ in AREAS[:7]:
        u[f"upgrade_{area}_parts"] = u["area"].eq(area)
    counts = (
        u.groupby(["season", "round", "team"])
        .agg(
            upgrade_parts=("perf", "size"),
            upgrade_perf_parts=("perf", "sum"),
            low_drag_parts=("low_drag", "sum"),
            extra_cooling_parts=("extra_cooling", "sum"),
            **{c: (c, "sum") for c in AREA_FEATURES},
        )
        .reset_index()
    )
    counted = ["upgrade_parts", "upgrade_perf_parts", *AREA_FEATURES, *PURPOSE_FEATURES]
    f = covered.merge(counts, on=["season", "round", "team"], how="left")
    f[counted] = f[counted].fillna(0).astype(float)
    f = f.sort_values(["season", "team", "round"])
    by_team = f.groupby(["season", "team"])
    f["upgrade_parts_season"] = by_team["upgrade_parts"].transform(lambda s: s.cumsum() - s)
    # Races since the last performance part, counting this one as 0.
    since = []
    for _, g in by_team:
        n = None
        for perf_parts in g["upgrade_perf_parts"]:
            n = 0 if perf_parts > 0 else (None if n is None else n + 1)
            since.append(n)
    f["races_since_upgrade"] = pd.array(since, dtype="Float64").astype(float)
    return f[["season", "round", "team", *FEATURES]].reset_index(drop=True)
