"""f1t-chat: ask the race weekend agent (Amazon Ergo on Bedrock) about past races.

f1t-chat "How did the lap model do in Las Vegas 2026?"
f1t-chat                      a conversation; an empty line ends it
"""

from __future__ import annotations

import sys

from f1telemetry.app import agent


def _show(reply: dict) -> None:
    for t in reply["tools"]:
        print(f"  [{t['tool']} {t['input']}]", file=sys.stderr)
    print(reply["answer"])
    k = reply["tokens"]
    print(f"  ({reply['model']}: {k['input']} in, {k['output']} out, {k['cache_read']} cached)",
          file=sys.stderr)  # fmt: skip


def main() -> None:
    history: list[dict] = []
    if len(sys.argv) > 1:
        _show(agent.ask([{"role": "user", "content": " ".join(sys.argv[1:])}]))
        return
    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
        if not q:
            break
        history.append({"role": "user", "content": q})
        reply = agent.ask(history)
        _show(reply)
        history.append({"role": "assistant", "content": reply["answer"] or "(no answer)"})


if __name__ == "__main__":
    main()
