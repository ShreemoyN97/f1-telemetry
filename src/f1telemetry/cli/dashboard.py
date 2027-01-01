"""f1t-dashboard: the race dashboard's first draft, served on this laptop.

    f1t-dashboard prepare 2025-24 2026-03     make races ready to stream
    f1t-dashboard serve --port 8050           http://localhost:8050
    f1t-dashboard build                       the hosted site, in output/dashboard/site
    f1t-dashboard deploy --app-id <id>        build, then upload it to Amplify

The server streams a prepared race as if it were live (Server-Sent Events): the cars'
positions as the race clock runs, each lap as it ends with the lap model's prediction,
and race control's flags. Speed and start point are chosen by the page. Standard
library only, so the same page can move to Amplify with an API in front later.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from f1telemetry.app import dashboard

STATIC = Path(__file__).resolve().parent.parent / "app" / "dashboard_static"
TICK_S = 0.1  # wall-clock seconds between frames sent
_cache: dict[str, dict] = {}


def _race(event: str) -> dict:
    if event not in _cache:
        path = dashboard.OUT / f"{event}.json"
        _cache[event] = json.loads(path.read_text())
    return _cache[event]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, code: int = 200) -> None:
        self._send(code, json.dumps(data, default=str).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        parts = [p for p in url.path.split("/") if p]
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if parts[:2] == ["api", "races"]:
                return self._json(dashboard.races())
            if parts[:2] == ["api", "weekend"] and len(parts) == 3:
                return self._json(dashboard.weekend(parts[2]))
            if parts[:2] == ["api", "replay"] and len(parts) == 4 and parts[3] == "meta":
                r = _race(parts[2])
                return self._json({k: v for k, v in r.items() if k not in ("cars", "lap_events")})
            if parts[:2] == ["api", "replay"] and len(parts) == 4 and parts[3] == "stream":
                return self._stream(parts[2], float(q.get("speed", 20)), float(q.get("from", 0)))
        except FileNotFoundError:
            return self._json({"error": "not prepared"}, 404)
        return self._static(url.path)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/chat":
            return self._json({"error": "not found"}, 404)
        from f1telemetry.app import agent

        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            return self._json(agent.ask_page(body))
        except Exception as e:  # Bedrock refusals and bad requests go back to the page
            return self._json({"error": f"{type(e).__name__}: {str(e)[:300]}"}, 502)

    def _static(self, path: str) -> None:
        f = (STATIC / (path.lstrip("/") or "index.html")).resolve()
        if STATIC not in f.parents or not f.is_file():
            f = STATIC / "index.html"
        kind = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        self._send(200, f.read_bytes(), kind)

    def _stream(self, event: str, speed: float, start_s: float) -> None:
        r = _race(event)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        step_ms = 1000 / r["hz"]
        n = len(next(iter(r["cars"].values()))["x"])
        laps, flags = r["lap_events"], r["flags"]
        t = start_s * 1000
        # what happened before the start point, so the page can fill its tables
        self._event("catchup", {"laps": [x for x in laps if x["t"] <= t],
                                "flags": [x for x in flags if x["t"] <= t]})  # fmt: skip
        li = sum(1 for x in laps if x["t"] <= t)
        fi = sum(1 for x in flags if x["t"] <= t)
        try:
            while t <= r["duration_ms"]:
                i = min(n - 1, int(t // step_ms))
                cars = {
                    num: [c["x"][i], c["y"][i]]
                    for num, c in r["cars"].items()
                    if c["x"][i] is not None
                }
                new_laps = []
                while li < len(laps) and laps[li]["t"] <= t:
                    new_laps.append(laps[li])
                    li += 1
                new_flags = []
                while fi < len(flags) and flags[fi]["t"] <= t:
                    new_flags.append(flags[fi])
                    fi += 1
                self._event(
                    "frame", {"t": int(t), "cars": cars, "laps": new_laps, "flags": new_flags}
                )
                time.sleep(TICK_S)
                t += TICK_S * 1000 * speed
            self._event("end", {"t": r["duration_ms"]})
        except (BrokenPipeError, ConnectionResetError):
            return

    def _event(self, name: str, data) -> None:
        self.wfile.write(
            f"event: {name}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()
        )
        self.wfile.flush()


SITE = Path("output/dashboard/site")


def build(site: Path = SITE, chat: dict | None = None) -> Path:
    """The site as static files for Amplify: the page, set to play races from files.
    chat: the hosted API and sign-in (api, auth_domain, client_id, from the outputs of
    deploy/aws/terraform/agent.tf). With it the page signs in first and fetches each race
    from the API, which
    serves write_data's files from the agent's image, so the site holds no data. Without
    it the race files go in the site itself, for a local preview or a password-locked
    site."""
    import shutil

    if site.exists():
        shutil.rmtree(site)
    shutil.copytree(STATIC, site)
    config = {"mode": "files"}
    if chat:
        config |= {"chat": chat, "data_api": chat["api"].removesuffix("/chat") + "/data"}
    else:
        write_data(site / "data")
    (site / "config.js").write_text(f"window.DASHBOARD = {json.dumps(config)};\n")
    return site


def write_data(data: Path) -> Path:
    """Each prepared race's replay and its weekend's model outputs, as the page reads them."""
    import shutil

    if data.exists():
        shutil.rmtree(data)
    (data / "replay").mkdir(parents=True)
    (data / "weekend").mkdir()
    races = dashboard.races()
    (data / "races.json").write_text(json.dumps(races))
    for r in races:
        shutil.copy(dashboard.OUT / f"{r['event']}.json", data / "replay" / f"{r['event']}.json")
        (data / "weekend" / f"{r['event']}.json").write_text(
            json.dumps(dashboard.weekend(r["event"]), default=str)
        )
    return data


def deploy(app_id: str, branch: str = "main", chat: dict | None = None) -> str:
    """Upload the built site to Amplify as a zip. With chat the site holds only the page,
    and the data needs a signed-in user; without it the race files are in the site, so the
    upload is refused while the branch has no password."""
    import io
    import urllib.request
    import zipfile

    import boto3

    amplify = boto3.client("amplify")
    b = amplify.get_branch(appId=app_id, branchName=branch)["branch"]
    app = amplify.get_app(appId=app_id)["app"]
    locked = b.get("enableBasicAuth") or app.get("enableBasicAuth")
    if not (chat or locked):
        raise SystemExit(
            "Without --chat-api the race files go in the site, and the branch is open to "
            "anyone: pass the sign-in settings, or turn on a password in Amplify's console "
            "(Hosting > Access control). Nothing was uploaded."
        )
    site = build(chat=chat)
    if not locked and (site / "data").exists():
        raise SystemExit("The site holds race files and has no password. Nothing was uploaded.")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(site.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(site).as_posix())
    # a failed upload leaves its job pending, which blocks the next deployment
    for j in amplify.list_jobs(appId=app_id, branchName=branch)["jobSummaries"]:
        if j["status"] == "PENDING":
            amplify.stop_job(appId=app_id, branchName=branch, jobId=j["jobId"])
    d = amplify.create_deployment(appId=app_id, branchName=branch)
    req = urllib.request.Request(d["zipUploadUrl"], data=buf.getvalue(), method="PUT",
                                 headers={"Content-Type": "application/zip"})  # fmt: skip
    # python.org's Python has no certificate store of its own: use certifi's (botocore's)
    import ssl

    import certifi

    urllib.request.urlopen(req, context=ssl.create_default_context(cafile=certifi.where())).read()
    job = amplify.start_deployment(appId=app_id, branchName=branch, jobId=d["jobId"])["jobSummary"]
    for _ in range(60):
        status = amplify.get_job(appId=app_id, branchName=branch, jobId=job["jobId"])["job"][
            "summary"
        ]["status"]
        if status in ("SUCCEED", "FAILED", "CANCELLED"):
            break
        time.sleep(5)
    return f"{status}: https://{branch}.{app['defaultDomain']}"


def main() -> None:
    ap = argparse.ArgumentParser(prog="f1t-dashboard")
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("events", nargs="+")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8050)
    sub.add_parser("build")
    dp = sub.add_parser("deploy")
    dp.add_argument("--app-id", required=True)
    dp.add_argument("--chat-api", help="the hosted agent: terraform output chat_api_url")
    dp.add_argument("--auth-domain", help="terraform output chat_auth_domain")
    dp.add_argument("--client-id", help="terraform output chat_client_id")
    args = ap.parse_args()
    if args.action == "prepare":
        for e in args.events:
            print(dashboard.prepare(e))
    elif args.action == "build":
        print(build())
    elif args.action == "deploy":
        chat = None
        if args.chat_api:
            chat = {"api": args.chat_api, "auth_domain": args.auth_domain,
                    "client_id": args.client_id}  # fmt: skip
        print(deploy(args.app_id, chat=chat))
    else:
        print(f"dashboard on http://localhost:{args.port}")
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
