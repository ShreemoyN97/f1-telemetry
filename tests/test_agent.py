import json
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("pandas")
from f1telemetry import agent  # noqa: E402


def _usage():
    return NS(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)


class FakeClient:
    """Calls one tool, then answers from its result."""

    def __init__(self, tool, args):
        self.tool, self.args, self.calls = tool, args, []
        self.messages = self

    def create(self, **kw):
        self.calls.append(kw)
        if len(self.calls) == 1:
            block = NS(type="tool_use", id="t1", name=self.tool, input=self.args)
            return NS(content=[block], stop_reason="tool_use", usage=_usage())
        result = kw["messages"][-1]["content"][0]["content"]
        return NS(content=[NS(type="text", text=f"seen {result[:40]}")],
                  stop_reason="end_turn", usage=_usage())  # fmt: skip


def test_ask_runs_the_tool_and_returns_the_answer(monkeypatch):
    fake = FakeClient("model_accuracy", {"model": "M99"})
    monkeypatch.setattr(agent, "_client", lambda: fake)
    reply = agent.ask([{"role": "user", "content": "How good is M99?"}], model="anthropic.x")
    assert reply["tools"] == [{"tool": "model_accuracy", "input": {"model": "M99"}}]
    assert reply["answer"].startswith("seen ")
    assert reply["tokens"] == {"input": 20, "output": 10, "cache_read": 0}
    first = fake.calls[0]
    assert first["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert {t["name"] for t in first["tools"]} == set(agent.TOOLS)


class FakeConverse:
    """Bedrock Converse: calls one tool, then answers from its result."""

    def __init__(self):
        self.calls = []

    def converse(self, **kw):
        self.calls.append(kw)
        usage = {"inputTokens": 10, "outputTokens": 5}
        if len(self.calls) == 1:
            use = {"toolUseId": "t1", "name": "model_accuracy", "input": {"model": "M99"}}
            msg = {"content": [{"reasoningContent": {}}, {"toolUse": use}]}
            return {"output": {"message": msg}, "stopReason": "tool_use", "usage": usage}
        result = kw["messages"][-1]["content"][0]["toolResult"]["content"][0]["text"]
        msg = {"content": [{"text": f"seen {result[:40]}"}]}
        return {"output": {"message": msg}, "stopReason": "end_turn", "usage": usage}


def test_ergo_is_the_default_and_runs_tools(monkeypatch):
    fake = FakeConverse()
    monkeypatch.setattr(agent, "_converse_client", lambda: fake)
    reply = agent.ask([{"role": "user", "content": "How good is M99?"}])
    assert agent.MODEL == "us.amazon.ergo-1.0" or "F1T_CHAT_MODEL" in __import__("os").environ
    assert reply["tools"] == [{"tool": "model_accuracy", "input": {"model": "M99"}}]
    assert reply["answer"].startswith("seen ")
    # the reasoning block goes back with the tool call, as Bedrock requires
    assert "reasoningContent" in fake.calls[1]["messages"][1]["content"][0]
    names = {t["toolSpec"]["name"] for t in fake.calls[0]["toolConfig"]["tools"]}
    assert names == set(agent.TOOLS)


def test_tool_errors_go_back_to_the_model():
    out = json.loads(agent.run_tool("debrief", {"event": "not-an-event"}))
    assert "error" in out


def test_every_tool_schema_matches_its_function():
    import inspect

    for name, (fn, _, schema) in agent.TOOLS.items():
        params = set(inspect.signature(fn).parameters)
        assert set(schema["properties"]) == params, name
        assert set(schema["required"]) <= params, name


def test_catalogue_names_only_real_tools():
    assert {m[5] for m in agent.CATALOGUE} <= set(agent.TOOLS)


def test_ask_page_adds_the_picked_race_and_trims(monkeypatch):
    seen = {}
    monkeypatch.setattr(agent, "ask", lambda h: seen.setdefault("h", h) and {"answer": "ok"})
    msgs = [{"role": "user", "content": "q"}] * 30 + [{"role": "system", "content": "x"}]
    agent.ask_page({"messages": msgs, "event": "2026-04"})
    assert len(seen["h"]) == 20
    assert seen["h"][-1]["content"].endswith("(Race picked in the dashboard: 2026-04)")
    with pytest.raises(ValueError):
        agent.ask_page({"messages": [{"role": "assistant", "content": "hi"}]})


def test_lambda_handler_replies_and_refuses_bad_requests(monkeypatch):
    import base64

    from f1telemetry import lambda_chat

    monkeypatch.setattr(agent, "ask", lambda h: {"answer": "ok", "tools": []})
    body = json.dumps({"messages": [{"role": "user", "content": "q"}]})
    r = lambda_chat.handler({"body": body}, None)
    assert r["statusCode"] == 200 and json.loads(r["body"])["answer"] == "ok"
    enc = base64.b64encode(body.encode()).decode()
    assert lambda_chat.handler({"body": enc, "isBase64Encoded": True}, None)["statusCode"] == 200
    assert lambda_chat.handler({"body": "not json"}, None)["statusCode"] == 400
    assert lambda_chat.handler({"body": "{}"}, None)["statusCode"] == 400


def test_lambda_serves_race_data_by_name_only(monkeypatch, tmp_path):
    import base64
    import gzip

    from f1telemetry import lambda_chat

    (tmp_path / "replay").mkdir()
    (tmp_path / "replay" / "2025-24.json").write_text('{"laps": 58}')
    (tmp_path / "secret.txt").write_text("no")
    monkeypatch.setattr(lambda_chat, "DATA", tmp_path)

    def get(name, enc=""):
        ev = {"routeKey": "GET /data/{proxy+}", "pathParameters": {"proxy": name},
              "headers": {"accept-encoding": enc}}  # fmt: skip
        return lambda_chat.handler(ev, None)

    r = get("replay/2025-24.json")
    assert r["statusCode"] == 200 and json.loads(r["body"]) == {"laps": 58}
    z = get("replay/2025-24.json", "gzip, br")
    assert z["headers"]["Content-Encoding"] == "gzip"
    assert json.loads(gzip.decompress(base64.b64decode(z["body"]))) == {"laps": 58}
    for bad in ["secret.txt", "../secret.txt", "replay/../secret.txt", "replay/2025-25.json"]:
        assert get(bad)["statusCode"] == 404


def test_signed_in_site_holds_no_race_data(monkeypatch, tmp_path):
    from f1telemetry.apps import dashboard as app

    monkeypatch.setattr(app, "write_data", lambda d: d.mkdir(parents=True))
    chat = {"api": "https://x.example/chat", "auth_domain": "https://a", "client_id": "c"}
    site = app.build(tmp_path / "s", chat=chat)
    assert not (site / "data").exists()
    assert '"data_api": "https://x.example/data"' in (site / "config.js").read_text()
    assert (app.build(tmp_path / "t") / "data").exists()
