// Race dashboard, first draft: streams a past race from the local server as if live.
const $ = (s) => document.querySelector(s);
const state = { meta: null, drivers: {}, cars: {}, prev: {}, lastFrame: 0, frameAt: 0, rows: {},
  misses: [], es: null, playing: false, t: 0, box: null };

const fmtLap = (ms) => ms == null ? "" : `${Math.floor(ms / 60000)}:${((ms % 60000) / 1000).toFixed(3).padStart(6, "0")}`;
const fmtClock = (ms) => { const s = Math.floor(ms / 1000); return `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`; };
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// Where races come from: the local server's stream ("sse", f1t-dashboard serve), or files
// played in the page ("files", the hosted site). Both send the same events. On the hosted
// site the files come from the API, for signed-in users only (DATA).
const MODE = (window.DASHBOARD || {}).mode || "sse";
const DATA = (window.DASHBOARD || {}).data_api;
const FILES = DATA || "data";

async function getJSON(url, fresh = false) {
  const signed = DATA && url.startsWith(DATA);
  const opts = { ...(signed ? { headers: { Authorization: `Bearer ${idToken()}` } } : {}), ...(fresh ? { cache: "no-cache" } : {}) };
  const r = await fetch(url, opts);
  if (signed && r.status === 401) { sessionStorage.removeItem("idToken"); showGate(); throw new Error("signed out"); }
  if (!r.ok) throw new Error(url);
  return r.json();
}

const api = {
  races: () => (MODE === "files" ? getJSON(`${FILES}/races.json`, true) : getJSON("/api/races")),
  meta: async (ev) => {
    if (MODE !== "files") return getJSON(`/api/replay/${ev}/meta`);
    state.full = await getJSON(`${FILES}/replay/${ev}.json`);
    return state.full;
  },
  weekend: (ev) => (MODE === "files" ? getJSON(`${FILES}/weekend/${ev}.json`) : getJSON(`/api/weekend/${ev}`)),
  stream: (ev, speed, fromS) => (MODE === "files" ? new FilePlayer(state.full, +speed, fromS)
    : new EventSource(`/api/replay/${ev}/stream?speed=${speed}&from=${fromS}`)),
};

// The server's stream, played from the race file: catchup, a frame every 100 ms, end.
class FilePlayer extends EventTarget {
  constructor(race, speed, fromS) {
    super();
    const TICK = 100, step = 1000 / race.hz, n = race.cars[Object.keys(race.cars)[0]].x.length;
    const laps = race.lap_events, flags = race.flags;
    let t = fromS * 1000, li = laps.findIndex((x) => x.t > t), fi = flags.findIndex((x) => x.t > t);
    if (li < 0) li = laps.length; if (fi < 0) fi = flags.length;
    const send = (name, data) => this.dispatchEvent(new MessageEvent(name, { data: JSON.stringify(data) }));
    setTimeout(() => {
      send("catchup", { laps: laps.slice(0, li), flags: flags.slice(0, fi) });
      this.timer = setInterval(() => {
        if (t > race.duration_ms) { this.close(); send("end", { t: race.duration_ms }); return; }
        const i = Math.min(n - 1, Math.floor(t / step)), cars = {};
        for (const [num, c] of Object.entries(race.cars)) if (c.x[i] != null) cars[num] = [c.x[i], c.y[i]];
        const newLaps = [], newFlags = [];
        while (li < laps.length && laps[li].t <= t) newLaps.push(laps[li++]);
        while (fi < flags.length && flags[fi].t <= t) newFlags.push(flags[fi++]);
        send("frame", { t: Math.floor(t), cars, laps: newLaps, flags: newFlags });
        t += TICK * speed;
      }, TICK);
    }, 0);
  }
  close() { clearInterval(this.timer); }
}

// ---- setup -------------------------------------------------------------------------
async function init() {
  const races = await api.races();
  // grouped by season, newest first; each race as "R07 Emilia Romagna Grand Prix"
  const seasons = {};
  for (const r of races) (seasons[r.event.slice(0, 4)] ||= []).push(r);
  $("#race").innerHTML = Object.keys(seasons).sort().reverse().map((y) => `<optgroup label="${y}">${seasons[y]
    .map((r) => `<option value="${esc(r.event)}">R${esc(r.event.slice(5))} ${esc(r.name.replace(/^\d{4} /, ""))}</option>`).join("")}</optgroup>`).join("");
  $("#race").onchange = () => loadRace($("#race").value);
  $("#play").onclick = () => (state.playing ? stop() : play());
  $("#speed").onchange = () => { if (state.playing) play(); };
  $("#from").oninput = () => ($("#fromLabel").textContent = $("#from").value);
  $("#from").onchange = () => jump(+$("#from").value);
  document.querySelectorAll(".tab").forEach((b) => (b.onclick = () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
    document.querySelectorAll(".view").forEach((v) => v.classList.toggle("hidden", v.id !== b.dataset.tab));
    if (b.dataset.tab === "live") resize();
  }));
  window.onresize = resize;
  if (races.length) { const last = races[races.length - 1].event; $("#race").value = last; await loadRace(last); }
  requestAnimationFrame(draw);
}

async function loadRace(event) {
  stop();
  const m = await api.meta(event);
  Object.assign(state, { meta: m, cars: {}, prev: {}, rows: {}, misses: [], t: 0 });
  state.drivers = Object.fromEntries(m.drivers.map((d) => [d.num, d]));
  resetTables();
  $("#raceName").textContent = m.name;
  $("#from").max = m.laps; $("#from").value = 1; $("#fromLabel").textContent = "1";
  bounds(m.outline); resize(); renderOrder(); renderMiss();
  loadWeekend(event);
}

function bounds(pts) {
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  state.box = { x0: Math.min(...xs), x1: Math.max(...xs), y0: Math.min(...ys), y1: Math.max(...ys) };
}

// ---- streaming ---------------------------------------------------------------------
function play() {
  // stream from the race clock where it stands (0 at the start, or where a jump set it)
  if (state.es) state.es.close();
  const ev = state.meta.event, speed = $("#speed").value;
  const es = api.stream(ev, speed, state.t / 1000);
  state.es = es; state.playing = true; $("#play").textContent = "Pause";
  es.addEventListener("catchup", (e) => {
    const d = JSON.parse(e.data);
    if (d.laps.length || d.flags.length) { resetTables(); d.laps.forEach((l) => onLap(l, false)); d.flags.forEach(onFlag); }
    renderOrder(); renderMiss();
  });
  es.addEventListener("frame", (e) => onFrame(JSON.parse(e.data)));
  es.addEventListener("end", () => { stop(); $("#play").textContent = "Replay"; state.t = 0; });
  es.onerror = () => { if (state.playing) stop(); };
}
function jump(lap) {
  const was = state.playing;
  stop();
  state.t = lapStart(lap); state.cars = {}; state.prev = {};
  resetTables(); renderOrder(); renderMiss();
  $("#clock").textContent = `race clock ${fmtClock(state.t)}`;
  if (was || lap > 1) play();
}
function resetTables() {
  state.misses = []; $("#flags").innerHTML = ""; setStatus("");
  for (const k in state.drivers) state.rows[k] = { pos: state.drivers[k].grid ?? 99, lap: 0 };
}
function stop() { if (state.es) state.es.close(); state.es = null; state.playing = false; $("#play").textContent = "Play"; }
function lapStart(lap) {
  // the race clock when the leader started this lap: estimated from the average lap
  if (lap <= 1) return 0;
  return Math.max(0, (state.meta.duration_ms / state.meta.laps) * (lap - 1) - 5000);
}

function onFrame(f) {
  state.prev = state.cars; state.cars = f.cars; state.frameAt = performance.now();
  state.t = f.t; $("#clock").textContent = `race clock ${fmtClock(f.t)}`;
  let changed = false;
  for (const l of f.laps) { onLap(l, true); changed = true; }
  for (const fl of f.flags) onFlag(fl);
  if (changed) { renderOrder(); renderMiss(); }
}

function onLap(l, live) {
  const row = state.rows[l.num] || (state.rows[l.num] = {});
  Object.assign(row, { pos: l.pos ?? row.pos, lap: l.lap, time: l.time_ms, pred: l.pred_ms, tyre: l.tyre, age: l.age, cond: l.cond, fresh: live });
  // the chart counts clean laps only, as the model is scored
  if (l.clean && l.time_ms && l.pred_ms && l.last_ms)
    state.misses.push({ lap: l.lap, model: Math.abs(l.pred_ms - l.time_ms) / 1000, last: Math.abs(l.last_ms - l.time_ms) / 1000 });
}

function onFlag(f) {
  const li = document.createElement("li");
  li.innerHTML = `<b>${fmtClock(f.t)}</b>${esc(f.msg)}`;
  $("#flags").prepend(li);
  const m = f.msg.toUpperCase();
  if (m.includes("RED FLAG")) setStatus("red");
  else if (m.includes("VIRTUAL SAFETY CAR DEPLOYED") || m.includes("VSC DEPLOYED")) setStatus("sc", "Virtual safety car");
  else if (m.includes("SAFETY CAR DEPLOYED")) setStatus("sc", "Safety car");
  else if (m.includes("GREEN LIGHT") || m.includes("TRACK CLEAR") || m.includes("ENDING") || m.includes("IN THIS LAP")) setStatus("");
  else if (m.includes("CHEQUERED")) setStatus("", "Chequered flag");
}
function setStatus(kind, text) {
  const el = $("#status"); el.className = "status " + (kind || "");
  el.textContent = text || ({ red: "Red flag", sc: "Safety car", yellow: "Yellow" }[kind] || "Green");
}

// ---- drawing -----------------------------------------------------------------------
function resize() {
  for (const id of ["#map", "#miss"]) {
    const c = $(id), r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    c.width = r.width * dpr; c.height = r.height * dpr;
  }
  renderMiss();
}

function project(c) {
  const b = state.box, pad = 24 * (window.devicePixelRatio || 1);
  const s = Math.min((c.width - 2 * pad) / (b.x1 - b.x0), (c.height - 2 * pad) / (b.y1 - b.y0));
  const ox = (c.width - s * (b.x1 - b.x0)) / 2, oy = (c.height - s * (b.y1 - b.y0)) / 2;
  return (x, y) => [ox + (x - b.x0) * s, c.height - (oy + (y - b.y0) * s)];
}

function draw() {
  const c = $("#map"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  if (state.meta && state.box) {
    const P = project(c), dpr = window.devicePixelRatio || 1;
    g.lineWidth = 9 * dpr; g.strokeStyle = "#2a303c"; g.lineJoin = "round"; g.beginPath();
    state.meta.outline.forEach(([x, y], i) => { const [px, py] = P(x, y); i ? g.lineTo(px, py) : g.moveTo(px, py); });
    g.closePath(); g.stroke();
    // cars, eased between the last two frames
    const a = Math.min(1, (performance.now() - state.frameAt) / 100);
    const order = Object.entries(state.cars).sort((p, q) => (state.rows[q[0]]?.pos ?? 99) - (state.rows[p[0]]?.pos ?? 99));
    g.font = `${11 * dpr}px -apple-system, sans-serif`;
    for (const [num, [x, y]] of order) {
      const p0 = state.prev[num] || [x, y];
      const [px, py] = P(p0[0] + (x - p0[0]) * a, p0[1] + (y - p0[1]) * a);
      const d = state.drivers[num] || {};
      g.fillStyle = d.colour || "#888"; g.beginPath(); g.arc(px, py, 6 * dpr, 0, 7); g.fill();
      g.lineWidth = 1.5 * dpr; g.strokeStyle = "#0f1115"; g.stroke();
      g.fillStyle = "#e8eaf0"; g.fillText(d.code || num, px + 8 * dpr, py - 6 * dpr);
    }
  }
  requestAnimationFrame(draw);
}

function renderOrder() {
  const rows = Object.entries(state.rows).sort((a, b) => (a[1].pos ?? 99) - (b[1].pos ?? 99));
  $("#order tbody").innerHTML = rows.map(([num, r]) => {
    const d = state.drivers[num] || {};
    const miss = r.time && r.pred ? (r.pred - r.time) / 1000 : null;
    const cls = miss == null ? "" : Math.abs(miss) <= 0.5 ? "ok" : "off";
    const fresh = r.fresh ? ' class="flash"' : "";
    r.fresh = false;
    return `<tr${fresh}><td>${r.pos ?? ""}</td>
      <td><span class="drv"><span class="bar" style="background:${esc(d.colour)}"></span>${esc(d.code)} <span class="muted">${esc(d.team)}</span></span></td>
      <td class="num">${r.lap || ""}</td><td class="num">${fmtLap(r.time)}</td><td class="num">${fmtLap(r.pred)}</td>
      <td class="num miss ${cls}" title="predicted minus actual">${miss == null ? "" : (miss > 0 ? "+" : "") + miss.toFixed(2)}</td>
      <td>${r.tyre ? `<span class="tyre t-${esc(r.tyre)}"></span>${r.age ?? ""}` : ""}</td></tr>`;
  }).join("");
}

function renderMiss() {
  const c = $("#miss"), g = c.getContext("2d"), dpr = window.devicePixelRatio || 1;
  g.clearRect(0, 0, c.width, c.height);
  const laps = state.meta ? state.meta.laps : 50;
  // average miss per lap number, then a running average over the race so far
  const by = {};
  for (const m of state.misses) { (by[m.lap] ||= { model: 0, last: 0, n: 0 }); by[m.lap].model += m.model; by[m.lap].last += m.last; by[m.lap].n++; }
  const pts = Object.keys(by).map(Number).sort((a, b) => a - b).map((l) => ({ lap: l, model: by[l].model / by[l].n, last: by[l].last / by[l].n }));
  const maxY = 1.5, L = 34 * dpr, B = 18 * dpr, W = c.width - L - 8 * dpr, H = c.height - B - 6 * dpr;
  const X = (lap) => L + (lap / laps) * W, Y = (v) => 6 * dpr + H - (Math.min(v, maxY) / maxY) * H;
  g.strokeStyle = "#272c36"; g.fillStyle = "#8a92a3"; g.font = `${10 * dpr}px -apple-system, sans-serif`; g.lineWidth = 1;
  for (const v of [0, 0.5, 1, 1.5]) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(L + W, Y(v)); g.stroke(); g.fillText(`${v} s`, 2 * dpr, Y(v) + 3 * dpr); }
  for (let l = 10; l <= laps; l += 10) g.fillText(`lap ${l}`, X(l) - 14 * dpr, c.height - 4 * dpr);
  for (const [key, colour] of [["last", "#8a92a3"], ["model", "#e10600"]]) {
    g.strokeStyle = colour; g.lineWidth = 2 * dpr; g.beginPath();
    pts.forEach((p, i) => (i ? g.lineTo(X(p.lap), Y(p[key])) : g.moveTo(X(p.lap), Y(p[key]))));
    g.stroke();
  }
  const n = state.misses.length, avg = (k) => n ? (state.misses.reduce((s, m) => s + m[k], 0) / n).toFixed(3) : "–";
  $("#missNow").innerHTML = `<div class="kpi"><b>${avg("model")} s</b><span>lap model, average miss so far</span></div>
    <div class="kpi"><b>${avg("last")} s</b><span>repeating each driver's last lap</span></div>
    <div class="kpi"><b>${n}</b><span>clean laps scored</span></div>`;
}

// ---- weekend models ----------------------------------------------------------------
async function loadWeekend(event) {
  const w = await api.weekend(event);
  const none = '<div class="empty">Not run for this race yet.</div>';
  const p = w.prior;
  $("#prior").innerHTML = p ? `
    <h3>Team race pace against the field, from form (negative: quicker)</h3>
    <table><tr><th>Team</th><th class="num">Race pace</th><th class="num">Qualifying gap</th></tr>
    ${p.teams.filter((t) => t.race_delta != null).map((t) => `<tr><td>${esc(t.team)}</td><td class="num">${(100 * t.race_delta).toFixed(2)} %</td><td class="num">${t.quali_gap == null ? "" : (100 * t.quali_gap).toFixed(2) + " %"}</td></tr>`).join("")}</table>
    <h3>Tyres and pit lane</h3>
    <p>Wear per lap of tyre age: ${Object.entries(p.wear_s_per_lap).map(([k, v]) => `${k.toLowerCase()} ${v.toFixed(3)} s`).join(", ")}. Pit stop costs ${p.pit_loss_s} s; safety car in ${Math.round(100 * p.safety_car_rate)} % of races here.</p>
    <h3>Best plans</h3>
    <table><tr><th>Plan</th><th>Stop laps</th><th>Window</th><th class="num">Slower by</th></tr>
    ${p.plans.map((x) => `<tr><td>${esc(x.plan.toLowerCase().replaceAll("-", " → "))}</td><td>${x.stop_laps.join(", ")}</td><td>${x.window.map((w) => w.join("–")).join(", ")}</td><td class="num">${x.gap_s.toFixed(1)} s</td></tr>`).join("")}</table>` : none;
  $("#planner").innerHTML = w.planner ? `<ol class="steps">${w.planner.programme.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>` : none;
  $("#quali").innerHTML = w.qualifying && w.qualifying.length ? `<table><tr><th>Team</th><th class="num">Predicted gap to pole</th><th class="num">Actual</th></tr>
    ${w.qualifying.map((q) => `<tr><td>${esc(q.team)}</td><td class="num">${q.predicted_pct.toFixed(2)} %</td><td class="num">${q.actual_pct == null ? "" : q.actual_pct.toFixed(2) + " %"}</td></tr>`).join("")}</table>` : none;
  const s = w.strategy;
  $("#strategy").innerHTML = s ? `<p>Fastest plan from what was known before the race: <b>${esc(s.best_plan.toLowerCase().replaceAll("-", " → "))}</b> (${s.best_stops} stop${s.best_stops > 1 ? "s" : ""}${s.one_stop_lap ? `, one-stop at lap ${s.one_stop_lap}` : ""}).</p>
    <p>The top ten mostly made ${s.front_stops} stop${s.front_stops > 1 ? "s" : ""}${s.front_one_stop_median ? `; one-stoppers pitted around lap ${Math.round(s.front_one_stop_median)}` : ""}. Pit stop cost: ${s.pit_loss_s} s.</p>` : none;
  $("#debrief").innerHTML = w.debrief ? `<div class="md">${markdown(w.debrief)}</div>` : '<div class="empty">Debriefs are written for the 2026 feedback loop races.</div>';
}

function markdown(text) {
  // just what the debrief uses: headings, bullets, tables and bold
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  const out = []; let table = null;
  for (const line of text.split("\n")) {
    if (line.startsWith("|")) {
      const cells = line.slice(1, -1).split("|").map((c) => c.trim());
      if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
      (table ||= []).push(cells); continue;
    }
    if (table) { out.push(`<table>${table.map((r, i) => `<tr>${r.map((c) => i ? `<td>${inline(c)}</td>` : `<th>${inline(c)}</th>`).join("")}</tr>`).join("")}</table>`); table = null; }
    if (line.startsWith("# ")) continue;
    if (line.startsWith("## ")) out.push(`<h3>${inline(line.slice(3))}</h3>`);
    else if (line.startsWith("- ")) out.push(`<li>${inline(line.slice(2))}</li>`);
    else if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  if (table) out.push(`<table>${table.map((r) => `<tr>${r.map((c) => `<td>${inline(c)}</td>`).join("")}</tr>`).join("")}</table>`);
  return out.join("");
}

// Ask: the chat agent, through the local server (/api/chat) or, on the hosted site, the
// agent's API behind Cognito sign-in (code flow with PKCE: no secret in the page).
const chat = [];
const CHAT = (window.DASHBOARD || {}).chat;
const b64url = (bytes) => btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const redirectUri = () => location.origin + "/";

async function signIn() {
  const verifier = b64url(crypto.getRandomValues(new Uint8Array(32)));
  const challenge = b64url(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier)));
  const st = b64url(crypto.getRandomValues(new Uint8Array(16)));
  sessionStorage.setItem("pkce", JSON.stringify({ verifier, st }));
  const q = new URLSearchParams({ response_type: "code", client_id: CHAT.client_id, redirect_uri: redirectUri(),
    scope: "openid email", code_challenge_method: "S256", code_challenge: challenge, state: st });
  location.assign(`${CHAT.auth_domain}/oauth2/authorize?${q}`);
}

async function finishSignIn() {
  // back from Cognito with ?code=...&state=...: swap the code for tokens, then tidy the URL
  const q = new URLSearchParams(location.search);
  if (!CHAT || !q.get("code")) return;
  const saved = JSON.parse(sessionStorage.getItem("pkce") || "{}");
  history.replaceState(null, "", location.pathname);
  if (q.get("state") !== saved.st) return;
  const r = await fetch(`${CHAT.auth_domain}/oauth2/token`, { method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: new URLSearchParams({ grant_type: "authorization_code", client_id: CHAT.client_id,
      code: q.get("code"), redirect_uri: redirectUri(), code_verifier: saved.verifier }) });
  sessionStorage.removeItem("pkce");
  if (!r.ok) return;
  const t = await r.json();
  sessionStorage.setItem("idToken", JSON.stringify({ token: t.id_token, until: Date.now() + (t.expires_in - 60) * 1000 }));
}

// The hosted site's front door: nothing loads until Cognito says who you are.
function showGate() {
  stop();
  $("#gate").classList.remove("hidden");
  $("#gateSignIn").onclick = signIn;
}
function signOut() {
  sessionStorage.removeItem("idToken");
  const q = new URLSearchParams({ client_id: CHAT.client_id, logout_uri: redirectUri() });
  location.assign(`${CHAT.auth_domain}/logout?${q}`);
}

function openChat(open = true) {
  $("#chatBox").classList.toggle("hidden", !open);
  $("#chatOpen").classList.toggle("hidden", open);
  if (open) $("#chatInput").focus();
}
$("#chatOpen").onclick = () => openChat(true);
$("#chatClose").onclick = () => openChat(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") openChat(false); });

function replayLap() {
  // the leader's lap in the replay, so "right now" questions know where the race is
  const laps = Object.values(state.rows).map((r) => r.lap || 0);
  return laps.length ? Math.max(...laps) : 0;
}

function idToken() {
  const t = JSON.parse(sessionStorage.getItem("idToken") || "null");
  return t && t.until > Date.now() ? t.token : null;
}

async function askAgent(body) {
  if (MODE !== "files") return fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body });
  return fetch(CHAT.api, { method: "POST", headers: { "Content-Type": "application/json", Authorization: `Bearer ${idToken()}` }, body });
}
$("#chatForm").onsubmit = async (e) => {
  e.preventDefault();
  const q = $("#chatInput").value.trim();
  if (!q) return;
  $("#chatInput").value = "";
  if (!chat.length) $("#chatLog").innerHTML = "";
  const log = $("#chatLog");
  const add = (cls, html) => { const d = document.createElement("div"); d.className = `msg ${cls}`; d.innerHTML = html; log.append(d); log.scrollTop = log.scrollHeight; return d; };
  add("user", esc(q));
  if (MODE === "files" && !CHAT) { add("bot", "Asking is not switched on for this site."); return; }
  if (MODE === "files" && !idToken()) {
    const d = add("bot", 'Sign in to ask the agent. <button class="primary" type="button">Sign in</button>');
    d.querySelector("button").onclick = signIn;
    return;
  }
  chat.push({ role: "user", content: q });
  const wait = add("bot", '<span class="muted">Thinking…</span>');
  try {
    const r = await askAgent(JSON.stringify({ messages: chat, event: $("#race").value, lap: replayLap() || undefined }));
    if (r.status === 401) { sessionStorage.removeItem("idToken"); throw new Error("signed out: ask again to sign in"); }
    const a = await r.json();
    if (!r.ok) throw new Error(a.error || r.status);
    chat.push({ role: "assistant", content: a.answer });
    const tools = a.tools.map((t) => t.tool).join(", ");
    wait.innerHTML = `<div class="md">${markdown(a.answer)}</div>` + (tools ? `<div class="tools">Models used: ${esc(tools)}</div>` : "");
    log.scrollTop = log.scrollHeight;
  } catch (err) {
    chat.pop();
    wait.innerHTML = `<span class="muted">Could not answer: ${esc(err.message)}</span>`;
  }
};

(async () => {
  await finishSignIn();
  if (DATA && !idToken()) { showGate(); return; }
  if (DATA) { $("#signOut").classList.remove("hidden"); $("#signOut").onclick = signOut; }
  init();
})();
