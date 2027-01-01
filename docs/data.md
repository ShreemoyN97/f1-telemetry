# Data

Everything is fetched on the developer's machine into a local data lake under `data/`,
which git ignores. The repository ships code only; no data is committed or published.

## Sources

| Source | What it gives | Fetched by | Notes |
| --- | --- | --- | --- |
| F1 live timing, through [FastF1](https://github.com/theOehrly/Fast-F1) | Laps, sectors, car data (speed, throttle, brake, gear), positions, race control, weather at the track | `f1t-backfill`, `f1t-fetch --source fastf1` | Needs an F1 TV sign-in (`python -m fastf1 auth f1tv --authenticate`); about 500 requests an hour |
| [OpenF1](https://openf1.org) | The same timing from 2023, no sign-in | `f1t-fetch` (default source) | 3 requests a second, 30 a minute |
| [Jolpica](https://github.com/jolpica/jolpica-f1) (Ergast) | Results, and laps where timing data is missing | `f1t-backfill --fill-from-ergast` | |
| FIA documents | Parts each team declares new at each race (2024 on); power-unit elements used | `f1t-upgrades`, `ingestion/puparts.py` | One request every few seconds |
| [F1DB](https://github.com/f1db/f1db) and Wikipedia | How each car is built: engine maker, works or customer, suspension, gearbox | `f1t-specs` | CC BY 4.0 and CC BY-SA 4.0 |
| [Open-Meteo](https://open-meteo.com) | Rain, cloud, sunshine and wind in 15-minute steps | `f1t-weather` | |

## Zones

```
data/raw/        as fetched: season=YYYY/event=<name>/session=<FP1..R>/*.parquet, plus fia/, f1db/, geo/
data/curated/    cleaned tables: <table>/season=YYYY/session_type=<type>/<session>.parquet
data/features/   training tables built from curated (pace_laps.parquet and variants)
output/          model outputs, scores, replay files
models/          trained models
```

`f1t-curate` turns each raw session into the curated tables; re-running skips sessions
already done. `f1t-tags` adds what happened on each lap, `f1t-layouts` and
`f1t-trackgeo` measure each circuit layout.

## Curated tables

| Table | One row per |
| --- | --- |
| `seasons`, `sessions`, `circuits`, `drivers` | season, session, circuit, driver entry |
| `laps` | lap, with sector times, tyre, track status and personal-best flags |
| `stints`, `pit_stops` | stint and stop |
| `car_samples` | car data sample (about 4 a second) |
| `track_positions` | car position sample |
| `race_control` | flag, safety car or steward message |
| `lap_tags` | lap: traffic, pit in or out, flags, whether it is clean racing |
| `layouts`, `event_layouts`, `layout_fits`, `layout_outlines`, `track_geo` | circuit layout and how each event maps to one |
| `upgrades` | declared part, by team, race and area of the car |
| `car_specs` | car and season |
| `pu_elements`, `pu_energy_rules` | power-unit element used; the energy rules by season |
| `energy_laps` | lap: battery use seen in the car data (lift and coast, clipping, deployment) |

## Rules for the data

- Raw data stays local or in a private bucket, and is never committed.
- What is shown to anyone else is derived analysis (predictions, comparisons, scores),
  with attribution, not raw telemetry. The project is unofficial and non-commercial.
- Fetch politely: keep to each source's limits, wait when a site asks, and skip files
  already saved.
