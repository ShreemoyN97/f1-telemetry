# 0004. Car data from the FIA's documents, F1DB and Wikipedia

**Status:** accepted, December 2026

## Context
Timing and telemetry say how fast each car is, not how it is built or what changed on
it. Two cars with the same lap time can differ in wings, cooling, floor and brake ducts,
and those tweaks matter for pace and for strategy. Teams keep the numbers (downforce,
drag, cooling capacity) private, so only what they declare or publish is available:

- **FIA car presentation documents.** Since 2024 each team declares, before every Grand
  Prix, each aerodynamic or bodywork part changed since the last race, with its reason
  (performance, circuit specific for drag, cooling or balance, reliability). The FIA
  publishes one PDF a race on its documents page.
- **F1DB**, an open database (CC BY 4.0): which car each team raced each season and whose
  engine it used.
- **Wikipedia car pages** (CC BY-SA 4.0): a fixed box of design facts for every car
  (suspension layout, gearbox, brakes, weight), mostly cited from the team's own
  technical specification page. The teams' pages are the original source, but each is
  laid out differently, some publish little, and old ones disappear.
- **Write-ups** on F1.com and The Race explain upgrades in words, but repeat the FIA's
  documents and restrict scraping. Not used.

## Decision
- Fetch all three into the raw zone on the laptop, politely: one request every few
  seconds, waiting when a site says to slow down, and skipping files already saved.
  Nothing fetched is committed (`data/` is git-ignored), as decision 0003 requires.
- **Use now, as model features:**
  - from the FIA documents (`upgrades.py`): parts new at each race, by area of the car
    (front wing, rear wing, beam wing, floor, cooling, brake ducts, suspension), how many
    were for performance, low-drag and extra-cooling parts, and races since the last
    performance upgrade. 2024 onwards only.
  - from F1DB and Wikipedia (`specs.py`): engine maker, works or customer engine,
    push- or pull-rod suspension front and rear, own or bought gearbox.
- **Keep for later, for the agentic chat bot:** the full text of every declared part
  (what changed and how it works) and of every car's page. These are better read by a
  language model answering a question than turned into numbers now.
- Spot-check Wikipedia's facts against a few teams' own specification pages.
- Each model change is scored on the decisions ladder (`scripts/decision_ladder.py`)
  before it is kept.

## Consequences
- Upgrade features exist only from 2024; earlier seasons leave them empty, which the
  models handle as unknown.
- The FIA's PDF layout changes over time. The parser reads rows by the table's ruled
  lines; the 2024 Saudi Arabian Grand Prix document uses an older layout it cannot read.
- Design specs change once a season, so they describe the kind of car more than its
  pace through the year; the upgrades carry the changes in between.

## References
- [FIA documents](https://www.fia.com/documents)
- [F1DB](https://github.com/f1db/f1db)
- [Wikipedia API etiquette](https://www.mediawiki.org/wiki/API:Etiquette)
