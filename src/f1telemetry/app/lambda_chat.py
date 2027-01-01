"""The hosted dashboard's back end: API Gateway (HTTP API, Cognito sign-in) calls this
Lambda handler with the chat pop-up's questions (POST /chat) and for the race data the page
plays (GET /data/...), so nothing but the page's code is public.
Infrastructure: deploy/aws/terraform/agent.tf; image: deploy/aws/docker/Dockerfile.agent,
with the data in site_data/."""

from __future__ import annotations

import base64
import gzip
import json
import os
import re
from pathlib import Path

from f1telemetry.app import agent


def _reply(code: int, data: dict) -> dict:
    return {"statusCode": code, "headers": {"Content-Type": "application/json"},
            "body": json.dumps(data, default=str)}  # fmt: skip


DATA = Path(
    os.environ.get("F1T_SITE_DATA") or Path(os.environ.get("LAMBDA_TASK_ROOT", "."), "site_data")
)
DATA_FILE = re.compile(r"(races|(replay|weekend)/\d{4}-\d{2})\.json")


def _data(event: dict) -> dict:
    name = (event.get("pathParameters") or {}).get("proxy", "")
    f = DATA / name
    if not DATA_FILE.fullmatch(name) or not f.is_file():
        return _reply(404, {"error": "no such race data"})
    body = f.read_bytes()
    # the race list changes whenever races are added: always check it; a race keeps an hour
    cache = "no-cache" if name == "races.json" else "private, max-age=3600"
    headers = {"Content-Type": "application/json", "Cache-Control": cache}
    accept = (event.get("headers") or {}).get("accept-encoding", "")
    if "gzip" in accept:  # a replay is 2-3 MB of JSON, a few hundred KB zipped
        headers["Content-Encoding"] = "gzip"
        return {"statusCode": 200, "headers": headers, "isBase64Encoded": True,
                "body": base64.b64encode(gzip.compress(body)).decode()}  # fmt: skip
    return {"statusCode": 200, "headers": headers, "body": body.decode()}


def handler(event: dict, context) -> dict:
    if event.get("routeKey", "").startswith("GET /data/"):
        return _data(event)
    try:
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode()
        body = json.loads(raw)
    except (ValueError, TypeError):
        return _reply(400, {"error": "the request is not JSON"})
    try:
        return _reply(200, agent.ask_page(body))
    except ValueError as e:
        return _reply(400, {"error": str(e)})
    except Exception as e:  # logged for the owner; the page gets a short message
        print(f"agent failed: {type(e).__name__}: {e}")
        return _reply(502, {"error": "The agent could not answer just now."})
