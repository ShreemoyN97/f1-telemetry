"""M9, the debrief: after a race, where the lap model missed and why, in plain words.

It reads the feedback loop's diagnosis (scripts/feedback_loop.py diagnose) and ranks
the ways its misses split (team, compound, tyre age, part of the race, traffic,
battery) by how much of the total miss each group carries beyond the race's average.
A group counts as a finding when it misses by at least FINDING_S more than the race
does, or leans one way (bias) by at least LEAN_S, on MIN_LAPS laps or more. The worst
single laps are labelled with the likeliest cause.
"""

from __future__ import annotations

SPLITS = {
    "team": "team",
    "compound": "compound",
    "tyre_age": "tyre age (laps)",
    "part_of_race": "part of the race",
    "traffic": "traffic",
    "battery_age": "battery age (races)",
    "clip_trend": "battery clipping trend",
    "coast_trend": "lift-and-coast trend",
}
FINDING_S = 0.05
LEAN_S = 0.10
MIN_LAPS = 40


def findings(run: dict) -> list[dict]:
    """Groups that miss clearly more than the race does, or lean one way; biggest share
    of extra miss first."""
    base = run["all"]["mae_s"]
    out = []
    for key, name in SPLITS.items():
        for g in run.get(key, []):
            if g["n"] < MIN_LAPS:
                continue
            extra = g["mae_s"] - base
            if extra >= FINDING_S or abs(g["bias_s"]) >= LEAN_S:
                out.append(
                    {"split": name, "group": str(g["key"]), "laps": g["n"],
                     "miss_s": g["mae_s"], "extra_s": round(extra, 3),
                     "bias_s": g["bias_s"], "weight": extra * g["n"]}
                )  # fmt: skip
    return sorted(out, key=lambda f: -max(f["weight"], abs(f["bias_s"]) * f["laps"]))


def cause(lap: dict) -> str:
    """The likeliest reason for one badly missed lap."""
    if lap["lap_number"] <= 2:
        return "start: the field still bunched"
    if lap["err_s"] <= -2:
        return "slower than predicted: a problem, a battle or a blue flag"
    if lap["err_s"] >= 2:
        return "quicker than predicted: a push lap or clear air the model missed"
    return "within normal spread"


def _lean(b: float) -> str:
    return "predicted too slow" if b > 0 else "predicted too quick"


def markdown(diagnosis: dict, run: str = "in13") -> str:
    r = diagnosis["runs"][run]
    a, c = r["all"], r["clean_racing"]
    lines = [
        f"# Debrief: {diagnosis['event']} (model {run})",
        "",
        f"- Average miss: **{a['mae_s']:.3f} s a lap** over {a['laps']} clean laps "
        f"({_lean(a['bias_s'])} by {abs(a['bias_s']):.3f} s on average).",
        f"- Clean racing laps: {c['mae_s']:.3f} s. Repeating each driver's last lap: "
        f"{a['last_lap_mae_s']:.3f} s.",
        "",
        "## Where it missed most",
        "",
    ]
    fs = findings(r)
    if not fs:
        lines.append("No group missed clearly more than the race as a whole.")
    else:
        lines += ["| Split | Group | Laps | Miss | Extra | Lean |", "|---|---|---|---|---|---|"]
        for f in fs[:10]:
            lines.append(
                f"| {f['split']} | {f['group']} | {f['laps']} | {f['miss_s']:.3f} s | "
                f"{f['extra_s']:+.3f} s | {_lean(f['bias_s'])} {abs(f['bias_s']):.2f} s |"
            )
    lines += [
        "",
        "## Worst laps",
        "",
        "| Driver | Lap | Tyre | Miss | Likely cause |",
        "|---|---|---|---|---|",
    ]
    for w in r.get("worst", [])[:8]:
        lines.append(
            f"| {w['driver']} ({w['team']}) | {w['lap_number']} | {w['compound']}, "
            f"{w['tyre_life_laps']} laps | {w['err_s']:+.2f} s | {cause(w)} |"
        )
    return "\n".join(lines) + "\n"
