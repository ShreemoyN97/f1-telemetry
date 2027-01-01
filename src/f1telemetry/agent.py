"""The race weekend chat agent: Amazon Ergo on Bedrock, with each model as a tool.

Every tool reads what a model already wrote to output/ (no training here) and returns
derived figures, not raw timing data. The system prompt carries the catalogue: which
model answers which question, at which point of the weekend, for which engineer, and
how far it can be trusted, so the agent picks the right one.

    f1t-chat "Who should pit first in Miami?"      one question
    f1t-chat                                       a conversation
    F1T_CHAT_MODEL=<Bedrock model id> f1t-chat ...   another model; Claude ids use the
                                                    Claude SDK (not in use for now)

The dashboard's chat panel calls `ask()` through the local server (/api/chat).
"""

from __future__ import annotations

import contextvars
import json
import os
from functools import cache
from pathlib import Path

import pandas as pd

MODEL = os.environ.get("F1T_CHAT_MODEL", "us.amazon.ergo-1.0")
REGION = os.environ.get("AWS_REGION", "us-east-1")
MAX_ROUNDS = 8  # tool rounds a question may take
OUT = Path("output")

# What each model is for: the agent's map of the weekend.
CATALOGUE = [
    # id, name, phase, engineer, question it answers, tool, how good
    (
        "M1",
        "Track prior",
        "before the weekend",
        "performance engineer",
        "How fast is each team likely to be here, how hard are the tyres worked, what plan "
        "is likely best, before any running",
        "race_overview",
        "a starting point only: it is refined by M4 once practice runs",
    ),
    (
        "M3",
        "Practice run planner",
        "before and during practice",
        "performance engineer",
        "Which practice runs would teach us the most",
        "race_overview",
        "qualifying simulations cut the qualifying miss by 44% in 2026; long runs help "
        "medium and soft wear estimates, not the hard",
    ),
    (
        "M4",
        "Weekend pace update",
        "after each practice and qualifying",
        "performance engineer",
        "Each team's race pace against the field, updated after FP1, FP2, FP3 and qualifying",
        "weekend_pace",
        "2026 team miss 0.50 s a lap before running, 0.38 s after qualifying",
    ),
    (
        "M5",
        "Tyre wear",
        "practice to race",
        "tyre engineer",
        "How much time each compound loses per lap of age at this track",
        "tyre_wear",
        "misses by 27-31 ms per lap of age, better than a compound's usual wear",
    ),
    (
        "M6",
        "Qualifying predictor",
        "after practice",
        "performance engineer",
        "The qualifying order and each team's gap to pole",
        "qualifying",
        "gap miss 0.36-0.52% of a lap; pole team right 52-69% of the time",
    ),
    (
        "M7",
        "Strategy simulator",
        "before the race",
        "strategist",
        "One stop or two, which compounds, the pit window",
        "strategy",
        "picks the right number of stops in 41-65% of races (65% in 2026); "
        "tends to favour one stop",
    ),
    (
        "M2",
        "Upgrade check",
        "after a race with new parts",
        "performance engineer",
        "Did a team's new parts make it faster",
        "upgrades",
        "3+ parts: races 0.16% quicker on average; most single verdicts are 'unclear'",
    ),
    (
        "M8",
        "In-race lap model (step 13)",
        "during the race",
        "race engineer",
        "Each driver's next lap time, and where the model missed",
        "lap_model",
        "2026 rounds 7-23: 0.43 s a lap against 0.54 s for repeating the last lap; "
        "weaker in traffic, in the wet, and on fresh tyres",
    ),
    (
        "M9",
        "Debrief",
        "after the race",
        "race engineer",
        "Where and why the lap model missed most",
        "debrief",
        "2026 rounds 1-6 only",
    ),
]

SYSTEM = (
    "You are the race engineering assistant for a personal F1 analytics project. You answer "
    "questions about past races and race weekends (2018 to 2026) using the project's own "
    "models, through the tools. Figures come only from tool results: never invent lap "
    "times, gaps or results, and say so when a model has not run for an event.\n\n"
    "Events are named by season and round, like 2026-04. Call list_races first when the "
    "user names a race by place or name. When a question says which replay lap the user "
    "is watching, 'now' and 'so far' mean up to that lap: answer about that point of the "
    "race, and do not give away what happens later unless they ask. When it says which "
    "team and role the user has, speak for that team: 'we' and 'our cars' mean that team, "
    "answer what that role decides (race engineer: the drivers' laps and gaps; strategy "
    "engineer: stops and tyres; performance engineer: the car's pace and upgrades; team "
    "principal: results and direction), and bring in rivals only to compare. For the "
    "Driver role, talk to the driver as their race engineer would, briefly. 'Our cars now' "
    "is the replay's live state: use it, for example a car that has already stopped. "
    "With a team role, other teams are rivals: share only what anyone can see on track "
    "or in public timing (positions, gaps, lap times, tyres, stops, results), never their "
    "upgrades, parts or the models' per-lap targets for their cars; if asked, say that "
    "is another team's information.\n\n"
    "Coverage: M4, M5, M6, M7 and the lap model (M8) have run on 2020 to 2026, M2 on "
    "2024 to 2026, M1 and M3 on 2025-24 and every 2026 round, the debrief (M9) on 2026 "
    "rounds 1-6. M7 plans dry races only.\n\n"
    "The models, by the point of the weekend they serve:\n"
    + "\n".join(
        f"- {m[0]} {m[1]} ({m[2]}; {m[3]}): {m[4]}. Tool: {m[5]}. Trust: {m[6]}." for m in CATALOGUE
    )
    + "\n\nHow to answer: talk like a race engineer chatting with a friend who follows F1. "
    "Start with the direct answer to the question in the first sentence, then the reasons, "
    "in plain flowing sentences. Call races by their names (the Qatar Grand Prix), never "
    "by codes like 2026-22, and models by what they do (the strategy model), adding the "
    "code in brackets once at most. Do not use headings, bold text, or 'Label: value' "
    "lines; use a small table only when comparing several drivers or teams. Weave in which "
    "model the figures come from and how far to trust it, in one natural sentence. Keep it "
    "to a short paragraph or two. Units: lap times in seconds, gaps as a percentage of a "
    "lap unless the tool gives seconds. Only derived analysis goes in answers: do not list "
    "raw lap-by-lap timing beyond the handful of worst laps a tool returns."
)


def _r(x, n=3):
    return None if x is None or pd.isna(x) else round(float(x), n)


@cache
def _sessions() -> pd.DataFrame:
    s = pd.read_parquet(
        "data/curated/sessions", columns=["session_id", "season", "round", "event", "location"]
    )
    s = s[s["session_id"].str.endswith("-R")].copy()
    s["key"] = s["season"].astype(str) + "-" + s["round"].astype(int).map("{:02d}".format)
    return s


def _name(event: str) -> str:
    s = _sessions()
    row = s[s["key"] == event]
    return f"{event[:4]} {row['event'].iloc[0]}" if len(row) else event


@cache
def _parquet(path: str) -> pd.DataFrame | None:
    p = OUT / path
    return pd.read_parquet(p) if p.exists() else None


def _json(path: str):
    p = OUT / path
    return json.loads(p.read_text()) if p.exists() else None


# ---- tools ----------------------------------------------------------------------------


def list_races(season: int) -> dict:
    s = _sessions()
    s = s[s["season"] == season].sort_values("round")
    return {
        "season": season,
        "races": [
            {"event": r.key, "name": r.event, "location": r.location} for r in s.itertuples()
        ],
    }


def race_overview(event: str) -> dict:
    prior, plan = _json(f"prior/{event}.json"), _json(f"planner/{event}.json")
    if not prior and not plan:
        return {
            "event": event,
            "note": "M1 and M3 have not been run for this event "
            "(they have cards for 2025-24 and every 2026 round).",
        }
    out = {"event": event, "name": _name(event)}
    if prior:
        out["M1_track_prior"] = {
            "laps": prior.get("laps"),
            "layout": prior.get("layout"),
            "pit_loss_s": prior.get("pit_loss_s"),
            "safety_car_rate": prior.get("safety_car_rate"),
            "wear_s_per_lap": prior.get("wear_s_per_lap"),
            "teams": prior.get("teams"),
            "plans": prior.get("plans"),
        }
    if plan:
        out["M3_practice_plan"] = plan
    return out


def weekend_pace(event: str, team: str | None = None) -> dict:
    w = _parquet("weekend/predictions.parquet")
    if w is None:
        return {"note": "M4 has not been run."}
    w = w[w["event"] == event]
    if team:
        w = w[w["team"].str.contains(team, case=False)]
    if not len(w):
        return {"event": event, "note": "M4 has no estimates for this event."}
    rows = [
        {
            "team": r.team,
            "after": r.after,
            "predicted_gap_pct": _r(100 * r.predicted),
            "actual_gap_pct": _r(100 * r.team_delta),
            "miss_s_per_lap": _r(r.miss_s),
        }
        for r in w.itertuples()
    ]
    return {
        "event": event,
        "name": _name(event),
        "meaning": "gap to the field's race pace, % of a lap; negative is quicker",
        "rows": rows,
    }


def qualifying(event: str) -> dict:
    q = _parquet("qualifying/predictions.parquet")
    q = None if q is None else q[q["event"] == event].sort_values("predicted")
    if q is None or not len(q):
        return {"event": event, "note": "M6 has no prediction for this event."}
    return {
        "event": event,
        "name": _name(event),
        "meaning": "gap to pole, % of a lap",
        "teams": [
            {
                "team": r.team,
                "predicted_gap_pct": _r(100 * r.predicted),
                "actual_gap_pct": _r(100 * r.gap),
            }
            for r in q.itertuples()
        ],
    }


def tyre_wear(event: str) -> dict:
    t = _parquet("tyres/predictions.parquet")
    t = None if t is None else t[t["event"] == event]
    if t is None or not len(t):
        return {"event": event, "note": "M5 has no estimate for this event."}
    return {
        "event": event,
        "name": _name(event),
        "meaning": "seconds lost per lap of tyre age",
        "compounds": [
            {
                "tyre": r.tyre,
                "predicted": _r(r.predicted),
                "measured_in_race": _r(r.wear),
                "race_laps_on_it": int(r.laps),
            }
            for r in t.itertuples()
        ],
    }


def strategy(event: str) -> dict:
    b = _parquet("strategy/backtest.parquet")
    b = None if b is None else b[b["event"] == event]
    if b is None or not len(b):
        return {"event": event, "note": "M7 has no plan for this event."}
    r = b.iloc[0]
    return {
        "event": event,
        "name": _name(event),
        "race_laps": int(r["laps"]),
        "best_plan": r["best_plan"],
        "best_stops": int(r["best_stops"]),
        "two_stop_vs_one_s": _r(r["two_stop_gap_s"], 1),
        "one_stop_lap": _r(r["one_stop_lap"], 0),
        "pit_window": [_r(r["window_lo"], 0), _r(r["window_hi"], 0)],
        "pit_loss_s": _r(r["pit_loss_s"], 1),
        "safety_car_rate": _r(r["safety_car_rate"], 2),
        "front_runners_stops": int(r["front_stops"]),
        "front_runners_first_stop_lap": _r(r["front_first_stop_median"], 1),
        "model_right_on_stops": bool(r["stops_right"]),
    }


# The team the asker works for, when the page sends one: rivals' upgrades stay theirs.
OUR_TEAM: contextvars.ContextVar[str | None] = contextvars.ContextVar("our_team", default=None)


def upgrades(team: str | None = None, season: int | None = None) -> dict:
    u = _parquet("upgrades/weekends.parquet")
    if u is None:
        return {"note": "M2 has not been run."}
    ours = OUR_TEAM.get()
    if ours and team and team.lower() not in ours.lower() and ours.lower() not in team.lower():
        return {"note": f"That is another team's information; you work for {ours}."}
    team = ours or team
    u = u[u["parts"] > 0]
    if team:
        u = u[u["team"].str.contains(team, case=False)]
    if season:
        u = u[u["season"] == season]
    u = u.sort_values(["season", "round"]).tail(30)
    return {
        "meaning": "change in race pace and qualifying gap, % of a lap, after new parts; "
        "negative is quicker; verdict judged against the team's own noise",
        "weekends": [
            {
                "event": r.event,
                "team": r.team,
                "parts": int(r.parts),
                "areas": r.areas,
                "race_change_pct": _r(100 * r.race_delta_change),
                "quali_change_pct": _r(100 * r.quali_gap_change),
                "verdict": r.verdict,
            }
            for r in u.itertuples()
        ],
    }


def _laps(event: str) -> pd.DataFrame | None:
    season = int(event[:4])
    paths = [
        "holdout_2026/in13/output/predictions.parquet",
        "aws_models/2026/hgb13/output/predictions.parquet",
        f"feedback/{event[:4]}-r{event[5:]}/in13/output/predictions.parquet",
    ]
    if season < 2026:
        start = season - season % 2
        period = f"{start}-{str(start + 1)[2:]}"
        paths = [
            f"aws_models/{period}/{m}/output/predictions.parquet" for m in ("hgb13", "hgb13_lap")
        ]
    for path in paths:
        p = _parquet(path)
        if p is not None:
            p = p[(p["event"] == event) & p["clean"]]
            if len(p):
                return p
    return None


def lap_model(event: str, driver: str | None = None, up_to_lap: int | None = None) -> dict:
    p = _laps(event)
    if p is None:
        return {"event": event, "note": "The lap model has no predictions for this event."}
    if up_to_lap:
        p = p[p["lap_number"] <= int(up_to_lap)]
        if not len(p):
            return {"event": event, "note": f"No clean laps up to lap {up_to_lap} yet."}
    p = p.assign(
        miss=(p["model_ms"] - p["lap_time_ms"]) / 1000,
        last=(p["last_lap_ms"] - p["lap_time_ms"]).abs() / 1000,
    )
    if driver:
        p = p[p["driver"].str.upper() == driver.upper()]
        if not len(p):
            return {"event": event, "note": f"No clean laps for {driver}."}
    by = p.groupby("driver").agg(
        laps=("miss", "size"),
        miss_s=("miss", lambda s: s.abs().mean()),
        bias_s=("miss", "mean"),
        repeat_last_s=("last", "mean"),
    )
    cond = p.groupby("lap_condition")["miss"].agg(laps="size", miss_s=lambda s: s.abs().mean())
    worst = p.reindex(p["miss"].abs().sort_values(ascending=False).index).head(8)
    return {
        "event": event,
        "name": _name(event),
        "meaning": "miss = predicted minus actual lap time, s; negative bias = predicted too quick",
        "laps_covered": f"up to lap {up_to_lap}" if up_to_lap else "the whole race",
        "overall": {
            "laps": int(len(p)),
            "miss_s": _r(p["miss"].abs().mean()),
            "bias_s": _r(p["miss"].mean()),
            "repeat_last_lap_s": _r(p["last"].mean()),
        },
        "by_condition": {
            k: {"laps": int(v.laps), "miss_s": _r(v.miss_s)} for k, v in cond.iterrows()
        },
        "by_driver": {
            k: {
                "laps": int(v.laps),
                "miss_s": _r(v.miss_s),
                "bias_s": _r(v.bias_s),
                "repeat_last_s": _r(v.repeat_last_s),
            }
            for k, v in by.round(3).iterrows()
        },
        "worst_laps": [
            {
                "driver": r.driver,
                "lap": int(r.lap_number),
                "condition": r.lap_condition,
                "miss_s": _r(r.miss, 2),
            }
            for r in worst.itertuples()
        ],
    }


def debrief(event: str) -> dict:
    season, rnd = int(event[:4]), int(event[5:])
    d = OUT / f"feedback/{season}-r{rnd:02d}/debrief.md"
    if not d.exists():
        return {
            "event": event,
            "note": "No debrief for this event (2026 rounds 1-6 only); "
            "lap_model gives the misses for any scored race.",
        }
    return {"event": event, "name": _name(event), "debrief_markdown": d.read_text()}


def model_accuracy(model: str) -> dict:
    files = {
        "M4": "weekend/summary.json",
        "M5": "tyres/summary.json",
        "M6": "qualifying/summary.json",
        "M7": "strategy/summary.json",
        "M2": "upgrades/summary.json",
        "M8": "holdout_2026/scores.json",
    }
    f = files.get(model.upper())
    data = _json(f) if f else None
    if data is None:
        return {"model": model, "note": "No stored scores; see the catalogue's trust line."}
    if model.upper() == "M8":
        data = data.get("overall", data)
    return {"model": model.upper(), "scores": data}


def _schema(props: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


EVENT = {"type": "string", "description": "Season and round, like 2026-04."}
TOOLS = {
    "list_races": (
        list_races,
        "The races of a season with their event keys, names and places.",
        _schema({"season": {"type": "integer"}}, ["season"]),
    ),
    "race_overview": (
        race_overview,
        "M1 track prior and M3 practice plan for an event: before the weekend.",
        _schema({"event": EVENT}, ["event"]),
    ),
    "weekend_pace": (
        weekend_pace,
        "M4: each team's race pace against the field after FP1, FP2, FP3 and "
        "qualifying, with the actual.",
        _schema(
            {
                "event": EVENT,
                "team": {"type": "string", "description": "Optional, part of a team name."},
            },
            ["event"],
        ),
    ),
    "qualifying": (
        qualifying,
        "M6: predicted qualifying gap to pole per team, with the actual.",
        _schema({"event": EVENT}, ["event"]),
    ),
    "tyre_wear": (
        tyre_wear,
        "M5: predicted and measured tyre wear per compound.",
        _schema({"event": EVENT}, ["event"]),
    ),
    "strategy": (
        strategy,
        "M7: best stop plan, pit window and what the front runners did.",
        _schema({"event": EVENT}, ["event"]),
    ),
    "upgrades": (
        upgrades,
        "M2: weekends with new parts and whether they made the team quicker (2024 on).",
        _schema({"team": {"type": "string"}, "season": {"type": "integer"}}, []),
    ),
    "lap_model": (
        lap_model,
        "M8: the in-race lap model's misses for a race, overall, by condition, "
        "by driver, and its worst laps. Pass up_to_lap to see only the race so far.",
        _schema(
            {
                "event": EVENT,
                "driver": {
                    "type": "string",
                    "description": "Optional three-letter code, like VER.",
                },
                "up_to_lap": {
                    "type": "integer",
                    "description": "Optional: count only laps up to this one, for a replay "
                    "in progress.",
                },
            },
            ["event"],
        ),
    ),
    "debrief": (
        debrief,
        "M9: the written debrief of where the lap model missed and why.",
        _schema({"event": EVENT}, ["event"]),
    ),
    "model_accuracy": (
        model_accuracy,
        "Stored accuracy scores of a model (M2, M4-M8), by period.",
        _schema({"model": {"type": "string"}}, ["model"]),
    ),
}
TOOL_DEFS = [{"name": n, "description": d, "input_schema": s} for n, (_, d, s) in TOOLS.items()]


def run_tool(name: str, args: dict) -> str:
    try:
        return json.dumps(TOOLS[name][0](**args), default=str)
    except Exception as e:  # the model sees the error and can correct its call
        return json.dumps({"error": f"{type(e).__name__}: {e}"})


@cache
def _client():
    from anthropic import AnthropicBedrock

    return AnthropicBedrock(aws_region=REGION)


@cache
def _converse_client():
    import boto3

    return boto3.client("bedrock-runtime", region_name=REGION)


def _is_claude(model: str) -> bool:
    return "anthropic" in model


def ask(history: list[dict], model: str | None = None) -> dict:
    """history: [{"role": "user"|"assistant", "content": str}, ...], ending with the user's
    question. Returns the answer, the tools it called, and the tokens used. Bedrock models
    (Amazon Ergo, the default) go through Bedrock's Converse interface; Claude ids through
    the Claude SDK, kept for later. Tools and instructions are the same either way."""
    model = model or MODEL
    run = _ask_claude if _is_claude(model) else _ask_converse
    out = run([{"role": m["role"], "content": m["content"]} for m in history], model)
    # The instructions ask for plain sentences, but Ergo still bolds most figures,
    # which reads like a report: drop the bold markers.
    out["answer"] = out["answer"].replace("**", "")
    return out


def ask_page(body: dict) -> dict:
    """A question from the dashboard's Ask tab: {"messages": [...], "event": "2025-24"}.
    The race picked on the page goes with the last question. Used by the local server
    and by the hosted site's Lambda function."""
    history = [
        {"role": m["role"], "content": str(m["content"])[:4000]}
        for m in body.get("messages", [])
        if m.get("role") in ("user", "assistant") and m.get("content")
    ][-20:]
    if not history or history[-1]["role"] != "user":
        raise ValueError("the last message must be the user's question")
    if body.get("event"):
        note = f"\n\n(Race picked in the dashboard: {str(body['event'])[:10]}"
        lap = body.get("lap")
        if isinstance(lap, int) and 0 < lap < 100:
            note += f"; the user is watching its replay, now on lap {lap}"
        who = {k: str(body[k])[:40] for k in ("team", "persona", "driver") if body.get(k)}
        if who.get("team") and who.get("persona"):
            note += f"; the user is the {who['persona']} of {who['team']}"
            if who.get("driver"):
                note += f", driving car {who['driver']}"
        live = str(body.get("live") or "")[:600]
        if live and who.get("team"):
            note += f". Our cars now: {live}"
        history[-1] = {**history[-1], "content": history[-1]["content"] + note + ")"}
    token = OUR_TEAM.set(
        str(body["team"])[:40] if body.get("team") and body.get("persona") else None
    )
    try:
        return ask(history)
    finally:
        OUR_TEAM.reset(token)


# What the hosted agent reads, copied into its image by bundle(): derived model outputs,
# and the races' names.
BUNDLE = [
    "prior/*.json", "planner/*.json",
    "qualifying/predictions.parquet", "qualifying/summary.json",
    "strategy/backtest.parquet", "strategy/summary.json",
    "upgrades/weekends.parquet", "upgrades/summary.json",
    "tyres/predictions.parquet", "tyres/summary.json",
    "weekend/predictions.parquet", "weekend/summary.json",
    "holdout_2026/in13/output/predictions.parquet", "holdout_2026/scores.json",
    "aws_models/*/hgb13*/output/predictions.parquet",
    "feedback/2026-r*/debrief.md", "feedback/2026-r*/in13/output/predictions.parquet",
]  # fmt: skip


def bundle(dest: str | Path) -> Path:
    """Copy what the agent reads into dest, in the same layout (output/..., data/...)."""
    import shutil

    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    for pattern in BUNDLE:
        for f in OUT.glob(pattern):
            target = dest / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    sessions = dest / "data/curated/sessions"
    sessions.mkdir(parents=True)
    s = pd.read_parquet(
        "data/curated/sessions", columns=["session_id", "season", "round", "event", "location"]
    )
    s[s["session_id"].str.endswith("-R")].to_parquet(sessions / "races.parquet", index=False)
    return dest


def _out_of_rounds(used, tokens, model) -> dict:
    return {
        "answer": "I could not finish within the tool budget; try a narrower question.",
        "tools": used,
        "tokens": tokens,
        "model": model,
    }


def _ask_claude(messages: list[dict], model: str) -> dict:
    used, tokens = [], {"input": 0, "output": 0, "cache_read": 0}
    for _ in range(MAX_ROUNDS):
        r = _client().messages.create(
            model=model,
            max_tokens=4000,
            system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
            tools=TOOL_DEFS,
            messages=messages,
        )
        tokens["input"] += r.usage.input_tokens
        tokens["output"] += r.usage.output_tokens
        tokens["cache_read"] += getattr(r.usage, "cache_read_input_tokens", 0) or 0
        messages.append({"role": "assistant", "content": r.content})
        calls = [b for b in r.content if b.type == "tool_use"]
        if r.stop_reason != "tool_use" or not calls:
            text = "".join(b.text for b in r.content if b.type == "text").strip()
            return {"answer": text, "tools": used, "tokens": tokens, "model": model}
        results = []
        for b in calls:
            used.append({"tool": b.name, "input": b.input})
            results.append(
                {"type": "tool_result", "tool_use_id": b.id, "content": run_tool(b.name, b.input)}
            )
        messages.append({"role": "user", "content": results})
    return _out_of_rounds(used, tokens, model)


CONVERSE_TOOLS = {
    "tools": [
        {"toolSpec": {"name": t["name"], "description": t["description"],
                      "inputSchema": {"json": t["input_schema"]}}}
        for t in TOOL_DEFS
    ]
}  # fmt: skip


NUDGE = "Please give your answer now, in a short paragraph, from what the tools returned."
EMPTY = "I could not put an answer together just now; please ask again."


def _ask_converse(history: list[dict], model: str) -> dict:
    messages = [{"role": m["role"], "content": [{"text": m["content"]}]} for m in history]
    used, tokens = [], {"input": 0, "output": 0, "cache_read": 0}
    nudged = False
    for _ in range(MAX_ROUNDS):
        r = _converse_client().converse(
            modelId=model,
            system=[{"text": SYSTEM}],
            messages=messages,
            toolConfig=CONVERSE_TOOLS,
            inferenceConfig={"maxTokens": 4000},
        )
        tokens["input"] += r["usage"]["inputTokens"]
        tokens["output"] += r["usage"]["outputTokens"]
        tokens["cache_read"] += r["usage"].get("cacheReadInputTokens", 0)
        content = r["output"]["message"]["content"]
        messages.append({"role": "assistant", "content": content})
        calls = [b["toolUse"] for b in content if "toolUse" in b]
        if r["stopReason"] != "tool_use" or not calls:
            text = "".join(b["text"] for b in content if "text" in b).strip()
            if text or nudged:
                return {"answer": text or EMPTY, "tools": used, "tokens": tokens, "model": model}
            # Ergo sometimes ends on its reasoning alone, or runs out of room while
            # thinking: ask once more for the answer itself
            print(f"empty answer ({r['stopReason']}): asking again")
            nudged = True
            messages.append({"role": "user", "content": [{"text": NUDGE}]})
            continue
        results = []
        for c in calls:
            used.append({"tool": c["name"], "input": c["input"]})
            text = run_tool(c["name"], c["input"])
            results.append(
                {"toolResult": {"toolUseId": c["toolUseId"], "content": [{"text": text}]}}
            )
        messages.append({"role": "user", "content": results})
    return _out_of_rounds(used, tokens, model)
