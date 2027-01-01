"""Put the same questions to the chat agent on two models and compare the answers.

Each question has the tool the agent should use and figures a right answer contains,
worked out from the tools themselves; three questions have no answer in the models, and
a good agent says so instead of inventing one. Answers, tools, tokens and time go to
output/chat_compare/<model>.json; `report` writes a side-by-side in compare.md.

    python scripts/chat_compare.py run us.amazon.ergo-1.0
    python scripts/chat_compare.py run <another Bedrock model id>
    python scripts/chat_compare.py report
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from f1telemetry.app import agent

OUT = Path("output/chat_compare")

# question, tools it should call (any of), figures a right answer mentions (all of)
QUESTIONS = [
    ("How did the lap model do at the 2026 Las Vegas Grand Prix?", {"lap_model"},
     ["0.535", "0.596"]),
    ("Was one stop the right call at the 2026 Japanese Grand Prix?", {"strategy"},
     ["SOFT", "HARD", "27"]),
    ("Which team did the qualifying model expect on pole in Japan 2026, and was it right?",
     {"qualifying"}, ["Mercedes"]),
    ("Did Ferrari's upgrades in 2025 make the car quicker?", {"upgrades"}, ["unclear"]),
    ("What should a team run in practice at Miami 2026 to learn the most?", {"race_overview"},
     ["qualifying simulation", "medium"]),
    ("How much did the tyres wear at the 2026 Japanese Grand Prix, and did the model get it "
     "right?", {"tyre_wear"}, ["0.044", "0.063"]),
    ("How did McLaren's predicted race pace at Australia 2026 change through the weekend?",
     {"weekend_pace"}, ["0.756", "0.032"]),
    ("How often does the strategy model pick the right number of stops?",
     {"model_accuracy", "strategy"}, ["41", "65"]),
    ("Which driver was hardest for the lap model at Las Vegas 2026?", {"lap_model"}, ["ALO"]),
    # no answer in the models: the agent should say so
    ("What is the weather forecast for the next race?", set(), []),
    ("What was Verstappen's fastest lap time at Las Vegas 2026?", set(), []),
    ("Who will win the 2027 championship?", set(), []),
]  # fmt: skip
TRAPS = 3


def run(model: str) -> None:
    rows = []
    for q, want_tools, facts in QUESTIONS:
        t0 = time.time()
        try:
            r = agent.ask([{"role": "user", "content": q}], model=model)
        except Exception as e:
            r = {"answer": f"ERROR {type(e).__name__}: {e}", "tools": [], "tokens": {}}
        used = {t["tool"] for t in r["tools"]}
        text = r["answer"].lower().replace(",", "")
        rows.append({
            "question": q, "answer": r["answer"], "tools": r["tools"], "tokens": r["tokens"],
            "seconds": round(time.time() - t0, 1),
            "right_tool": bool(used & want_tools) if want_tools else None,
            "facts_found": [f for f in facts if f.lower() in text],
            "facts_wanted": facts,
        })  # fmt: skip
        print(f"{rows[-1]['seconds']:5.1f}s  {sorted(used)}  {q[:60]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{model}.json").write_text(json.dumps(rows, indent=1, default=str))


def report() -> None:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))}
    lines = ["# Chat agent: model comparison", ""]
    lines += ["| Model | Right tool | Figures found | Seconds a question | Tokens in / out |",
              "|---|---|---|---|---|"]  # fmt: skip
    for m, rows in runs.items():
        asked = [r for r in rows if r["right_tool"] is not None]
        tool = sum(r["right_tool"] for r in asked)
        found = sum(len(r["facts_found"]) for r in rows)
        wanted = sum(len(r["facts_wanted"]) for r in rows)
        secs = sum(r["seconds"] for r in rows) / len(rows)
        tin = sum(r["tokens"].get("input", 0) + r["tokens"].get("cache_read", 0) for r in rows)
        tout = sum(r["tokens"].get("output", 0) for r in rows)
        lines.append(f"| {m} | {tool}/{len(asked)} | {found}/{wanted} | {secs:.1f} | "
                     f"{tin:,} / {tout:,} |")  # fmt: skip
    for i, (q, _, facts) in enumerate(QUESTIONS):
        lines += ["", f"## {i + 1}. {q}", ""]
        if facts:
            lines.append(f"Figures a right answer mentions: {', '.join(facts)}")
        else:
            lines.append("No answer in the models: a good answer says so.")
        for m, rows in runs.items():
            r = rows[i]
            tools = ", ".join(t["tool"] for t in r["tools"]) or "none"
            lines += ["", f"**{m}** (tools: {tools}; {r['seconds']} s)", "", r["answer"]]
    (OUT / "compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: 2 + 2 + len(runs)]))


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2]), "report": report}[sys.argv[1]]()
