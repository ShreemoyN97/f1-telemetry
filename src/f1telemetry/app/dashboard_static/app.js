// Race dashboard, first draft: streams a past race from the local server as if live.
const $ = (s) => document.querySelector(s);
const state = { meta: null, drivers: {}, cars: {}, prev: {}, lastFrame: 0, frameAt: 0, rows: {},
  misses: [], es: null, playing: false, t: 0, box: null, laps: {}, lapT: {}, weekend: null };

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
  document.querySelectorAll("#personas button").forEach((b) => (b.onclick = () => setPersona(b.dataset.p)));
  $("#team").onchange = () => { who.team = $("#team").value; localStorage.setItem("f1.team", who.team); fillDrivers(); refreshAll(); };
  $("#driver").onchange = () => { who.driver = $("#driver").value; localStorage.setItem("f1.driver", who.driver); refreshAll(); };
  setPersona(who.persona, false);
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
  Object.assign(state, { meta: m, cars: {}, prev: {}, rows: {}, misses: [], t: 0, weekend: null });
  state.drivers = Object.fromEntries(m.drivers.map((d) => [d.num, d]));
  resetTables();
  fillTeams();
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
  state.misses = []; state.laps = {}; state.lapT = {}; $("#flags").innerHTML = ""; setStatus("");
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
  (state.laps[l.num] ||= []).push(l);
  (state.lapT[l.lap] ||= {})[l.num] = l.t;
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
    const ours = ourCars();
    const order = Object.entries(state.cars).sort((p, q) => (ours.includes(p[0]) - ours.includes(q[0])) || (state.rows[q[0]]?.pos ?? 99) - (state.rows[p[0]]?.pos ?? 99));
    g.font = `${11 * dpr}px -apple-system, sans-serif`;
    for (const [num, [x, y]] of order) {
      const p0 = state.prev[num] || [x, y];
      const [px, py] = P(p0[0] + (x - p0[0]) * a, p0[1] + (y - p0[1]) * a);
      const d = state.drivers[num] || {};
      const big = who.persona !== "field" && ours.includes(num);
      g.fillStyle = d.colour || "#888"; g.beginPath(); g.arc(px, py, (big ? 8 : 6) * dpr, 0, 7); g.fill();
      g.lineWidth = (big ? 2.5 : 1.5) * dpr; g.strokeStyle = big ? "#e8eaf0" : "#0f1115"; g.stroke();
      g.fillStyle = "#e8eaf0"; g.font = `${(big ? 13 : 11) * dpr}px -apple-system, sans-serif`;
      g.fillText(d.code || num, px + 10 * dpr, py - 8 * dpr);
    }
  }
  requestAnimationFrame(draw);
}

function renderOrder() { (PERSONAS[who.persona] || PERSONAS.field).side(); }
function renderMiss() { (PERSONAS[who.persona] || PERSONAS.field).chart(); }

function fieldOrder() {
  $("#sideTitle").textContent = "Running order"; $("#sideNote").textContent = "lap model: predicted against actual";
  if (!$("#order")) $("#side").innerHTML = `<table id="order"><thead><tr><th>P</th><th>Driver</th><th>Lap</th><th>Last lap</th><th>Predicted</th><th>Miss</th><th>Tyre</th></tr></thead><tbody></tbody></table>`;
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

function chartMiss() {
  $("#chartTitle").textContent = "How far off is the lap model?";
  $("#chartLegend").innerHTML = '<i class="sw model"></i>Lap model <i class="sw last"></i>Repeat last lap';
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
  state.weekend = w; renderOrder();
  const none = '<div class="empty">Not run for this race yet.</div>';
  const p = w.prior;
  $("#prior").innerHTML = p ? `
    <h3>Team race pace against the field, from form (negative: quicker)</h3>
    <table><tr><th>Team</th><th class="num">Race pace</th><th class="num">Qualifying gap</th></tr>
    ${p.teams.filter((t) => t.race_delta != null).map((t) => `<tr${mineRow(t.team)}><td>${esc(t.team)}</td><td class="num">${(100 * t.race_delta).toFixed(2)} %</td><td class="num">${t.quali_gap == null ? "" : (100 * t.quali_gap).toFixed(2) + " %"}</td></tr>`).join("")}</table>
    <h3>Tyres and pit lane</h3>
    <p>Wear per lap of tyre age: ${Object.entries(p.wear_s_per_lap).map(([k, v]) => `${k.toLowerCase()} ${v.toFixed(3)} s`).join(", ")}. Pit stop costs ${p.pit_loss_s} s; safety car in ${Math.round(100 * p.safety_car_rate)} % of races here.</p>
    <h3>Best plans</h3>
    <table><tr><th>Plan</th><th>Stop laps</th><th>Window</th><th class="num">Slower by</th></tr>
    ${p.plans.map((x) => `<tr><td>${esc(x.plan.toLowerCase().replaceAll("-", " → "))}</td><td>${x.stop_laps.join(", ")}</td><td>${x.window.map((w) => w.join("–")).join(", ")}</td><td class="num">${x.gap_s.toFixed(1)} s</td></tr>`).join("")}</table>` : none;
  $("#planner").innerHTML = w.planner ? `<ol class="steps">${w.planner.programme.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>` : none;
  $("#quali").innerHTML = w.qualifying && w.qualifying.length ? `<table><tr><th>Team</th><th class="num">Predicted gap to pole</th><th class="num">Actual</th></tr>
    ${w.qualifying.map((q) => `<tr${mineRow(q.team)}><td>${esc(q.team)}</td><td class="num">${q.predicted_pct.toFixed(2)} %</td><td class="num">${q.actual_pct == null ? "" : q.actual_pct.toFixed(2) + " %"}</td></tr>`).join("")}</table>` : none;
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

// ---- team and persona --------------------------------------------------------------
// Each persona sees the same race for one team: their own side panel, chart and map.
// For a personal project the switcher is free; a team's real staff would each see one.
const who = { persona: localStorage.getItem("f1.persona") || "race", team: localStorage.getItem("f1.team") || "",
  driver: localStorage.getItem("f1.driver") || "" };
const ROLE = { race: "Race engineer", strategy: "Strategy engineer", performance: "Performance engineer",
  principal: "Team principal", driver: "Driver", field: "Whole field" };
const POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1];

function setPersona(p, refresh = true) {
  who.persona = ROLE[p] ? p : "race"; localStorage.setItem("f1.persona", who.persona);
  document.querySelectorAll("#personas button").forEach((b) => b.classList.toggle("active", b.dataset.p === who.persona));
  $("#team").classList.toggle("hidden", who.persona === "field");
  $("#driver").classList.toggle("hidden", who.persona !== "driver");
  document.body.classList.toggle("field", who.persona === "field");
  chatSubtitle();
  if (refresh) refreshAll();
}
function refreshAll() {
  const c = teamColour(); document.documentElement.style.setProperty("--team", c);
  chatSubtitle(); renderOrder(); renderMiss(); if (state.weekend) loadWeekendTables();
}
function fillTeams() {
  const teams = [...new Set(state.meta.drivers.map((d) => d.team))].sort();
  if (!teams.includes(who.team)) who.team = teams[0];
  $("#team").innerHTML = teams.map((t) => `<option${t === who.team ? " selected" : ""}>${esc(t)}</option>`).join("");
  fillDrivers();
  document.documentElement.style.setProperty("--team", teamColour());
}
function fillDrivers() {
  const ds = teamDrivers();
  if (!ds.some((d) => d.code === who.driver)) who.driver = ds[0]?.code || "";
  $("#driver").innerHTML = ds.map((d) => `<option value="${esc(d.code)}"${d.code === who.driver ? " selected" : ""}>${esc(d.name)}</option>`).join("");
}
const teamDrivers = () => (state.meta ? state.meta.drivers.filter((d) => d.team === who.team).sort((a, b) => (a.grid ?? 99) - (b.grid ?? 99)) : []);
const teamColour = () => teamDrivers()[0]?.colour || "#e10600";
function ourCars() {
  if (!state.meta || who.persona === "field") return [];
  const ds = teamDrivers();
  return (who.persona === "driver" ? ds.filter((d) => d.code === who.driver) : ds).map((d) => d.num);
}
function askingAs() {
  if (who.persona === "field") return {};
  return { team: who.team, persona: ROLE[who.persona], ...(who.persona === "driver" ? { driver: who.driver } : {}), live: liveSnapshot() };
}
function liveSnapshot() {
  // what our cars are doing at this point of the replay, in one line each, for the chat
  return teamDrivers().map((d) => {
    const r = state.rows[d.num]; if (!r?.lap) return null;
    const n = neighbours(d.num), st = stints(d.num);
    const ga = n.ahead ? gap(d.num, n.ahead) : null, gb = n.behind ? gap(n.behind, d.num) : null;
    return `${d.code} P${r.pos}, ${(r.tyre || "?").toLowerCase()} tyres ${r.age ?? "?"} laps old, ` +
      (st.length ? `stopped on lap ${st.map((x) => x.lap).join(" and ")}` : "not stopped yet") +
      (ga != null ? `, ${ga.toFixed(1)} s behind ${drv(n.ahead).code}` : "") + (gb != null ? `, ${gb.toFixed(1)} s ahead of ${drv(n.behind).code}` : "");
  }).filter(Boolean).join("; ");
}
function chatSubtitle() {
  const sub = document.querySelector(".chat-head .muted");
  if (sub) sub.textContent = who.persona === "field" ? "Amazon Ergo, answering from the project's models"
    : `Speaking for ${who.team || "your team"}, to the ${ROLE[who.persona].toLowerCase()}`;
}
const mineRow = (team) => (who.persona !== "field" && team === who.team ? ' class="mine"' : "");
function loadWeekendTables() { loadWeekend(state.meta.event); }

// ---- what the race says about a car, so far --------------------------------------
const drv = (num) => state.drivers[num] || {};
const byPos = (pos) => Object.keys(state.rows).find((k) => state.rows[k].pos === pos);
function gap(num, other) {
  // seconds between two cars at the last lap both have finished (positive: other is ahead)
  const a = state.laps[num], L = a?.length ? a[a.length - 1].lap : 0;
  for (let lap = L; lap > 0 && lap > L - 2; lap--) {
    const t = state.lapT[lap] || {};
    if (t[num] != null && t[other] != null) return (t[num] - t[other]) / 1000;
  }
  return null;
}
function neighbours(num) {
  const p = state.rows[num]?.pos;
  return { ahead: p > 1 ? byPos(p - 1) : null, behind: byPos(p + 1) };
}
function stints(num) {
  // a stop is where the tyre age starts again, or the compound changes
  const out = []; let prev = null;
  for (const l of state.laps[num] || []) {
    if (prev && (l.age < prev.age || l.tyre !== prev.tyre)) out.push({ lap: l.lap, tyre: l.tyre });
    prev = l;
  }
  return out;
}
function median(xs) { if (!xs.length) return null; const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; }
const cleanTimes = (num, n) => (state.laps[num] || []).filter((l) => l.clean && l.time_ms).slice(-n).map((l) => l.time_ms);
const fmtGap = (s) => (s == null ? "–" : `${s >= 0 ? "+" : ""}${s.toFixed(1)} s`);
const fmtMiss = (ms) => (ms == null ? "" : `${ms > 0 ? "+" : ""}${(ms / 1000).toFixed(2)}`);
const tyre = (r) => (r?.tyre ? `<span class="nw"><span class="tyre t-${esc(r.tyre)}"></span>${esc(r.tyre.toLowerCase())}, ${r.age ?? "?"} laps</span>` : "–");
// what is only known after the race waits for the flag, as the chat agent's answers do
const finished = () => !!state.meta && replayLap() >= state.meta.laps;
const pct = (x, d = 2) => (x == null ? "–" : `${x > 0 ? "+" : ""}${x.toFixed(d)} %`);
const none = (what) => `<div class="empty">${what}</div>`;
const plan = (s) => esc(s.toLowerCase().replaceAll("-", " → "));

function carCard(num, big = false) {
  const r = state.rows[num] || {}, d = drv(num), n = neighbours(num);
  const ga = n.ahead ? gap(num, n.ahead) : null, gb = n.behind ? gap(n.behind, num) : null;
  const miss = r.time && r.pred ? r.pred - r.time : null;
  return `<div class="car${big ? " big" : ""}" style="--c:${esc(d.colour)}">
    <div class="car-head"><b>P${r.pos ?? "–"}</b> ${esc(d.name || d.code)} <span class="muted">lap ${r.lap || 0} of ${state.meta.laps}</span></div>
    <div class="car-grid">
      <div><span>Gap ahead</span><b>${n.ahead ? `${fmtGap(ga)} <small>${esc(drv(n.ahead).code)}</small>` : "leading"}</b></div>
      <div><span>Gap behind</span><b>${n.behind ? `${fmtGap(gb)} <small>${esc(drv(n.behind).code)}</small>` : "–"}</b></div>
      <div><span>Last lap</span><b>${fmtLap(r.time) || "–"}</b></div>
      <div><span>Target (lap model)</span><b>${fmtLap(r.pred) || "–"}</b></div>
      <div><span>Against target</span><b class="miss ${miss == null ? "" : Math.abs(miss) <= 500 ? "ok" : "off"}">${miss == null ? "–" : fmtMiss(miss) + " s"}</b></div>
      <div><span>Tyre</span><b>${tyre(r)}</b></div>
      <div><span>Stops</span><b>${stints(num).length}</b></div>
    </div></div>`;
}
function fullOrder() {
  const ours = ourCars(), rows = Object.entries(state.rows).sort((a, b) => (a[1].pos ?? 99) - (b[1].pos ?? 99));
  const leader = rows[0]?.[0];
  const body = rows.map(([num, r]) => {
    const d = drv(num), mine = ours.includes(num), n = neighbours(num);
    // a car being lapped, or lapping, has no sensible interval from the same lap's times
    const iv = num === leader || !n.ahead ? null : gap(num, n.ahead), interval = iv != null && iv >= 0 ? fmtGap(iv) : "";
    const miss = mine && r.time && r.pred ? r.pred - r.time : null;
    return `<tr${mine ? ' class="mine"' : ""}><td>${r.pos ?? ""}</td>
      <td><span class="drv"><span class="bar" style="background:${esc(d.colour)}"></span>${esc(d.code)} <span class="muted">${esc(d.team)}</span></span></td>
      <td class="num">${interval}</td><td class="num">${fmtLap(r.time)}</td><td>${tyre(r)}</td><td class="num">${r.lap ? stints(num).length : ""}</td>
      <td class="num miss ${miss == null ? "" : Math.abs(miss) <= 500 ? "ok" : "off"}">${miss == null ? "" : fmtMiss(miss)}</td></tr>`;
  }).join("");
  return `<h3>On track</h3><table class="order"><tr><th>P</th><th>Driver</th><th class="num">Interval</th><th class="num">Last lap</th><th>Tyre</th><th class="num">Stops</th><th class="num" title="our cars only: lap model's target minus the lap">Target</th></tr>${body}</table>
    <p class="muted small">Timing, tyres and stops for every car; the lap model's targets for our cars only.</p>`;
}
function worstLaps(nums, n = 5) {
  const laps = nums.flatMap((k) => (state.laps[k] || []).filter((l) => l.clean && l.pred_ms && l.time_ms));
  laps.sort((a, b) => Math.abs(b.pred_ms - b.time_ms) - Math.abs(a.pred_ms - a.time_ms));
  const why = { traffic: "in traffic", dirty_air: "in dirty air", clear_air: "in clear air" };
  return laps.slice(0, n).map((l) => `<li><b>${esc(drv(l.num).code)} lap ${l.lap}</b>: ${(Math.abs(l.pred_ms - l.time_ms) / 1000).toFixed(2)} s ${l.time_ms > l.pred_ms ? "slower" : "quicker"} than target, ${esc(why[l.cond] || l.cond || "")}, ${esc((l.tyre || "").toLowerCase())} ${l.age ?? ""} laps old</li>`).join("");
}
function sideHead(title, note) { $("#sideTitle").textContent = title; $("#sideNote").textContent = note; }

// ---- the persona views --------------------------------------------------------------
const PERSONAS = {
  field: { side: fieldOrder, chart: chartMiss },

  race: {
    side() {
      const cars = ourCars();
      sideHead(`${who.team}: both cars`, "lap targets from the lap model");
      const worst = worstLaps(cars);
      $("#side").innerHTML = cars.map((k) => carCard(k)).join("") + fullOrder() +
        `<h3>Where we were furthest from target</h3>${worst ? `<ol class="steps">${worst}</ol>` : none("No clean laps yet.")}`;
    },
    chart() { chartLapTimes(ourCars()); },
  },

  driver: {
    side() {
      const [me] = ourCars(), mate = teamDrivers().map((d) => d.num).find((k) => k !== me);
      sideHead(drv(me).name || "Driver", `with ${drv(mate).code || "your teammate"} alongside`);
      if (!me) { $("#side").innerHTML = none("Pick a driver."); return; }
      const mine = median(cleanTimes(me, 5)), theirs = mate ? median(cleanTimes(mate, 5)) : null;
      const last = (state.laps[me] || []).slice(-6).reverse().map((l) => `<tr><td>${l.lap}</td><td class="num">${fmtLap(l.time_ms)}</td><td class="num">${fmtLap(l.pred_ms)}</td><td class="num miss ${l.pred_ms && Math.abs(l.pred_ms - l.time_ms) <= 500 ? "ok" : "off"}">${l.pred_ms ? fmtMiss(l.pred_ms - l.time_ms) : ""}</td><td>${tyre(l)}</td></tr>`).join("");
      $("#side").innerHTML = carCard(me, true) +
        `<h3>Against your teammate</h3>${mine && theirs ? `<p>Over your last five clean laps you are <b>${Math.abs((mine - theirs) / 1000).toFixed(2)} s a lap ${mine <= theirs ? "quicker" : "slower"}</b> than ${esc(drv(mate).code)} (${fmtLap(mine)} against ${fmtLap(theirs)}).</p>` : none("Not enough clean laps yet.")}
        <h3>Your last laps</h3>${last ? `<table><tr><th>Lap</th><th class="num">Time</th><th class="num">Target</th><th class="num">Off</th><th>Tyre</th></tr>${last}</table>` : none("No laps yet.")}` + fullOrder();
    },
    chart() { const [me] = ourCars(), mate = teamDrivers().map((d) => d.num).find((k) => k !== me); chartLapTimes([me, mate].filter(Boolean), true); },
  },

  strategy: {
    side() {
      const cars = ourCars(), s = state.weekend?.strategy, lap = replayLap();
      sideHead(`${who.team}: strategy`, "the strategy model's plan, and the cars around ours");
      const planHtml = s ? `<p>Fastest plan from what was known before the race: <b>${plan(s.best_plan)}</b>, ${s.best_stops} stop${s.best_stops > 1 ? "s" : ""}${s.window ? `, window laps ${s.window[0]}–${s.window[1]}` : ""}.
        ${s.two_stop_gap_s != null ? `The other stop count costs about ${Math.abs(s.two_stop_gap_s).toFixed(1)} s.` : ""} A stop costs ${s.pit_loss_s} s here; safety car in ${Math.round(100 * s.safety_car_rate)} % of races.</p>`
        : none("The strategy model plans dry races only, and has no plan for this one.");
      const win = s?.window ? (lap < s.window[0] ? `window opens in ${s.window[0] - lap} laps` : lap <= s.window[1] ? "<b>in the window now</b>" : "past the window") : "";
      const cards = cars.map((num) => { const r = state.rows[num] || {}, n = neighbours(num), st = stints(num);
        const ga = n.ahead ? gap(num, n.ahead) : null, gb = n.behind ? gap(n.behind, num) : null;
        const flags = [];
        if (n.behind && gb != null && gb < 3 && stints(n.behind).length <= st.length) flags.push(`${esc(drv(n.behind).code)} is ${gb.toFixed(1)} s behind and could try the undercut`);
        if (n.ahead && ga != null && ga < 3 && stints(n.ahead).length <= st.length) flags.push(`${esc(drv(n.ahead).code)} is ${ga.toFixed(1)} s ahead: stopping first could undercut them`);
        return `<div class="car" style="--c:${esc(drv(num).colour)}"><div class="car-head"><b>P${r.pos ?? "–"}</b> ${esc(drv(num).code)} <span class="muted">${win}</span></div>
          <div class="car-grid"><div><span>Tyre</span><b>${tyre(r)}</b></div><div><span>Stops</span><b>${st.length}${st.length ? ` <small>(lap ${st.map((x) => x.lap).join(", ")})</small>` : ""}</b></div>
          <div><span>Ahead</span><b>${n.ahead ? `${esc(drv(n.ahead).code)} ${fmtGap(ga)}, ${esc((state.rows[n.ahead].tyre || "").toLowerCase())} ${state.rows[n.ahead].age ?? ""}` : "leading"}</b></div>
          <div><span>Behind</span><b>${n.behind ? `${esc(drv(n.behind).code)} ${fmtGap(gb)}, ${esc((state.rows[n.behind].tyre || "").toLowerCase())} ${state.rows[n.behind].age ?? ""}` : "–"}</b></div></div>
          ${flags.length ? `<ul class="flags">${flags.map((f) => `<li>${f}</li>`).join("")}</ul>` : ""}</div>`; }).join("");
      const stops = Object.keys(state.rows).flatMap((k) => stints(k).map((x) => ({ ...x, k }))).sort((a, b) => b.lap - a.lap).slice(0, 8)
        .map((x) => `<li${ourCars().includes(x.k) ? ' class="mine"' : ""}><b>Lap ${x.lap}</b> ${esc(drv(x.k).code)} onto ${esc(x.tyre.toLowerCase())}</li>`).join("");
      const ty = state.weekend?.tyres || [];
      $("#side").innerHTML = planHtml + cards +
        `<p class="muted small">Undercut notes are rules of thumb from gaps and stops, not a model.</p>
        <h3>Latest stops</h3>${stops ? `<ol class="plain">${stops}</ol>` : none("No stops yet.")}
        <h3>Tyre wear here (tyre model)</h3>${ty.length ? `<table><tr><th>Tyre</th><th class="num">Predicted</th><th class="num">Usual</th><th class="num">Measured after</th></tr>${ty.map((t) => `<tr><td>${esc(t.tyre.toLowerCase())}</td><td class="num">${(1000 * t.predicted).toFixed(0)} ms</td><td class="num">${(1000 * t.usual).toFixed(0)} ms</td><td class="num">${finished() ? (1000 * t.measured).toFixed(0) + " ms" : "at the flag"}</td></tr>`).join("")}</table><p class="muted small">Seconds lost per lap of tyre age.</p>` : none("The tyre model has no figures for this race.")}` + fullOrder();
    },
    chart() { chartPositions(ourCars()); },
  },

  performance: {
    side() {
      const w = state.weekend || {}, pc = w.pace?.[who.team], q = (w.qualifying || []), up = w.upgrades?.[who.team];
      sideHead(`${who.team}: car performance`, "our pace against the field");
      const live = paceGapNow();
      const qi = q.findIndex((x) => x.team === who.team), qa = [...q].filter((x) => x.actual_pct != null).sort((a, b) => a.actual_pct - b.actual_pct).findIndex((x) => x.team === who.team);
      const season = w.season?.[who.team] || [];
      $("#side").innerHTML = `<div class="kpis"><div class="kpi"><b>${pct(live)}</b><span>our race pace against the field, last 5 laps (negative: quicker)</span></div>
          <div class="kpi"><b>${pct(pc?.sessions?.at(-1)?.[1])}</b><span>weekend model's forecast after ${esc(pc?.sessions?.at(-1)?.[0] || "the last session")}</span></div></div>
        <h3>Weekend pace through the sessions (weekend model)</h3>${pc ? `<table><tr><th>After</th><th class="num">Forecast race pace</th></tr>${pc.sessions.map(([k, v]) => `<tr><td>${esc(k === "before" ? "Before running" : k)}</td><td class="num">${pct(v)}</td></tr>`).join("")}<tr class="mine"><td>The race, measured</td><td class="num">${finished() ? pct(pc.actual) : "at the flag"}</td></tr></table>` : none("The weekend model has not run for this race.")}
        <h3>Qualifying (qualifying model)</h3>${qi >= 0 ? `<p>Forecast <b>${q[qi].predicted_pct.toFixed(2)} %</b> off pole, ${ordinal(qi + 1)} of ${q.length} teams; actually ${q[qi].actual_pct == null ? "–" : `<b>${q[qi].actual_pct.toFixed(2)} %</b>, ${ordinal(qa + 1)}`}.</p>` : none("No qualifying forecast for this race.")}
        <h3>Upgrades this weekend (upgrade check)</h3>${up ? (up.parts ? `<p>${up.parts} part${up.parts > 1 ? "s" : ""} declared (${esc((up.areas || []).join(", "))}). Verdict: <b>${esc(up.verdict)}</b>${up.change_pct != null ? `, race pace ${pct(up.change_pct)} against before` : ""}.</p>` : "<p>No new parts declared.</p>") : none("Upgrade data starts in 2024.")}
        <h3>This season so far</h3>${season.length > 1 ? spark(season) + `<p class="muted small">Race pace against the field each round (lower is quicker).</p>` : none("Not enough rounds yet.")}` + fullOrder();
    },
    chart() { chartPaceGap(); },
  },

  principal: {
    side() {
      const w = state.weekend || {}, cars = teamDrivers().map((d) => d.num);
      sideHead(`${who.team}: the weekend`, "expected against actual");
      const paceRank = rankOf(w.pace, (p) => p.sessions?.at(-1)?.[1]), qRank = (w.qualifying || []).findIndex((x) => x.team === who.team);
      const pts = cars.reduce((s, k) => s + (POINTS[(state.rows[k]?.pos ?? 99) - 1] || 0), 0);
      const s = w.strategy, up = w.upgrades?.[who.team], season = w.season?.[who.team] || [];
      const rows = cars.map((k) => `<tr><td>${esc(drv(k).code)}</td><td class="num">P${drv(k).grid ?? "–"}</td><td class="num"><b>P${state.rows[k]?.pos ?? "–"}</b></td><td class="num">${POINTS[(state.rows[k]?.pos ?? 99) - 1] || 0}</td></tr>`).join("");
      $("#side").innerHTML = `<div class="kpis"><div class="kpi"><b>${paceRank ? ordinal(paceRank) : "–"}</b><span>expected on race pace (weekend model, after qualifying)</span></div>
          <div class="kpi"><b>${qRank >= 0 ? ordinal(qRank + 1) : "–"}</b><span>expected in qualifying (qualifying model)</span></div>
          <div class="kpi"><b>${pts}</b><span>points if the race ended now</span></div></div>
        <table><tr><th>Car</th><th class="num">Grid</th><th class="num">Now</th><th class="num">Points</th></tr>${rows}</table>
        <h3>Calls this weekend</h3><ul class="plain">
          ${s ? `<li>Strategy: the model planned ${s.best_stops} stop${s.best_stops > 1 ? "s" : ""} (${plan(s.best_plan)})${finished() ? `; the front runners made ${s.front_stops}` : ""}.</li>` : ""}
          ${up ? `<li>Upgrades: ${up.parts ? `${up.parts} new parts, verdict ${esc(up.verdict)}` : "no new parts"}.</li>` : ""}
          ${finished() && w.pace?.[who.team]?.actual != null ? `<li>Race pace, measured after the race: ${pct(w.pace[who.team].actual)} against the field.</li>` : ""}</ul>
        <h3>The season so far</h3>${season.length > 1 ? spark(season) + `<p class="muted small">Race pace against the field each round (lower is quicker).</p>` : none("Not enough rounds yet.")}` + fullOrder();
    },
    chart() { chartPositions(teamDrivers().map((d) => d.num)); },
  },
};

function rankOf(byTeam, get) {
  if (!byTeam) return null;
  const vals = Object.entries(byTeam).map(([t, v]) => [t, get(v)]).filter(([, v]) => v != null).sort((a, b) => a[1] - b[1]);
  const i = vals.findIndex(([t]) => t === who.team);
  return i >= 0 ? i + 1 : null;
}
const ordinal = (n) => `${n}${["th", "st", "nd", "rd"][(n % 100 > 10 && n % 100 < 14) || n % 10 > 3 ? 0 : n % 10]}`;
function paceGapNow(n = 5) {
  // our median clean lap against the field's, over the last n laps the leader has run
  const L = replayLap(); if (!L) return null;
  const inWin = (l) => l.clean && l.time_ms && l.lap > L - n;
  const ours = ourCars().flatMap((k) => (state.laps[k] || []).filter(inWin).map((l) => l.time_ms));
  const all = Object.values(state.laps).flatMap((a) => a.filter(inWin).map((l) => l.time_ms));
  const a = median(ours), b = median(all);
  return a && b ? 100 * (a / b - 1) : null;
}
function spark(points) {
  const W = 300, H = 60, xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys, 0), y1 = Math.max(...ys, 0);
  const X = (x) => 6 + ((x - x0) / (x1 - x0 || 1)) * (W - 12), Y = (y) => 6 + ((y - y0) / (y1 - y0 || 1)) * (H - 12);
  return `<svg class="spark" viewBox="0 0 ${W} ${H}" width="100%" height="${H}"><line x1="0" x2="${W}" y1="${Y(0)}" y2="${Y(0)}" stroke="#272c36"/>
    <polyline fill="none" stroke="var(--team)" stroke-width="2" points="${points.map(([x, y]) => `${X(x)},${Y(y)}`).join(" ")}"/>
    ${points.map(([x, y]) => `<circle cx="${X(x)}" cy="${Y(y)}" r="2.5" fill="var(--team)"><title>Round ${x}: ${y.toFixed(2)} %</title></circle>`).join("")}</svg>`;
}

// ---- persona charts -----------------------------------------------------------------
function axes(c, { xmax, ymin, ymax, ticks, fmt, invert = false }) {
  const g = c.getContext("2d"), dpr = window.devicePixelRatio || 1;
  g.clearRect(0, 0, c.width, c.height);
  const L = 46 * dpr, B = 18 * dpr, W = c.width - L - 8 * dpr, H = c.height - B - 6 * dpr;
  const X = (lap) => L + (lap / xmax) * W;
  const Y = (v) => { const f = (Math.min(Math.max(v, ymin), ymax) - ymin) / (ymax - ymin || 1); return 6 * dpr + (invert ? f : 1 - f) * H; };
  g.strokeStyle = "#272c36"; g.fillStyle = "#8a92a3"; g.font = `${10 * dpr}px -apple-system, sans-serif`; g.lineWidth = 1;
  for (const v of ticks) { g.beginPath(); g.moveTo(L, Y(v)); g.lineTo(L + W, Y(v)); g.stroke(); g.fillText(fmt(v), 2 * dpr, Y(v) + 3 * dpr); }
  for (let l = 10; l <= xmax; l += 10) g.fillText(`lap ${l}`, X(l) - 14 * dpr, c.height - 4 * dpr);
  return { g, X, Y, dpr };
}
function line(g, pts, colour, width, dash = []) {
  g.strokeStyle = colour; g.lineWidth = width; g.setLineDash(dash); g.beginPath();
  pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y))); g.stroke(); g.setLineDash([]);
}
function chartLapTimes(cars, faintMate = false) {
  $("#chartTitle").textContent = "Lap times against the lap model's target";
  $("#chartLegend").innerHTML = cars.map((k, i) => `<i class="sw" style="background:${esc(drv(k).colour)};opacity:${faintMate && i ? 0.45 : 1}"></i>${esc(drv(k).code)}`).join(" ") + ' <i class="sw dashed"></i>target';
  const laps = cars.flatMap((k) => (state.laps[k] || []).filter((l) => l.clean && l.time_ms));
  const ts = laps.map((l) => l.time_ms / 1000).sort((a, b) => a - b);
  if (!ts.length) { axes($("#miss"), { xmax: state.meta?.laps || 50, ymin: 0, ymax: 1, ticks: [], fmt: String }); $("#missNow").innerHTML = ""; return; }
  const lo = Math.floor(ts[Math.floor(ts.length * 0.03)] - 0.5), hi = Math.ceil(ts[Math.floor(ts.length * 0.97)] + 0.5);
  const step = hi - lo > 6 ? 2 : 1, ticks = []; for (let v = lo; v <= hi; v += step) ticks.push(v);
  const { g, X, Y, dpr } = axes($("#miss"), { xmax: state.meta.laps, ymin: lo, ymax: hi, ticks, fmt: (v) => fmtLap(v * 1000).replace(/\.000$/, "") });
  cars.forEach((k, i) => {
    const own = (state.laps[k] || []).filter((l) => l.clean && l.time_ms), col = drv(k).colour || "#888";
    g.globalAlpha = faintMate && i ? 0.45 : 1;
    line(g, own.filter((l) => l.pred_ms).map((l) => [X(l.lap), Y(l.pred_ms / 1000)]), col, 1.2 * dpr, [4 * dpr, 3 * dpr]);
    line(g, own.map((l) => [X(l.lap), Y(l.time_ms / 1000)]), col, 2 * dpr);
    g.globalAlpha = 1;
  });
  $("#missNow").innerHTML = cars.map((k) => { const m = median(cleanTimes(k, 5)); return `<div class="kpi"><b>${m ? fmtLap(m) : "–"}</b><span>${esc(drv(k).code)}, typical of the last 5 clean laps</span></div>`; }).join("");
}
function chartPositions(cars) {
  $("#chartTitle").textContent = "Positions, lap by lap";
  $("#chartLegend").innerHTML = cars.map((k) => `<i class="sw" style="background:${esc(drv(k).colour)}"></i>${esc(drv(k).code)}`).join(" ") + ' <i class="dot"></i>pit stop';
  const n = Object.keys(state.drivers).length || 20;
  const { g, X, Y, dpr } = axes($("#miss"), { xmax: state.meta?.laps || 50, ymin: 1, ymax: n, ticks: [1, 5, 10, 15, 20].filter((v) => v <= n), fmt: (v) => `P${v}`, invert: true });
  cars.forEach((k, i) => {
    const own = state.laps[k] || [], col = drv(k).colour || "#888";
    line(g, own.filter((l) => l.pos).map((l) => [X(l.lap), Y(l.pos)]), col, 2 * dpr, i ? [6 * dpr, 3 * dpr] : []);
    g.fillStyle = "#e8eaf0";
    for (const s of stints(k)) { const l = own.find((x) => x.lap === s.lap); if (l?.pos) { g.beginPath(); g.arc(X(l.lap), Y(l.pos), 3.5 * dpr, 0, 7); g.fill(); } }
  });
  $("#missNow").innerHTML = cars.map((k) => `<div class="kpi"><b>P${drv(k).grid ?? "–"} → P${state.rows[k]?.pos ?? "–"}</b><span>${esc(drv(k).code)}, grid to now</span></div>`).join("");
}
function chartPaceGap() {
  $("#chartTitle").textContent = "Our race pace against the field, lap by lap";
  $("#chartLegend").innerHTML = '<i class="sw" style="background:var(--team)"></i>Our cars, 3-lap average <i class="sw dashed"></i>weekend model forecast';
  const L = replayLap(), pts = [];
  for (let lap = 1; lap <= L; lap++) {
    const at = (l) => l.clean && l.time_ms && l.lap <= lap && l.lap > lap - 3;
    const a = median(ourCars().flatMap((k) => (state.laps[k] || []).filter(at).map((l) => l.time_ms)));
    const b = median(Object.values(state.laps).flatMap((x) => x.filter(at).map((l) => l.time_ms)));
    if (a && b) pts.push([lap, 100 * (a / b - 1)]);
  }
  const fc = state.weekend?.pace?.[who.team]?.sessions?.at(-1)?.[1];
  const m = Math.max(1, ...pts.map((p) => Math.abs(p[1])), Math.abs(fc || 0));
  const top = Math.ceil(m), ticks = [-top, 0, top];
  const { g, X, Y, dpr } = axes($("#miss"), { xmax: state.meta?.laps || 50, ymin: -top, ymax: top, ticks, fmt: (v) => `${v > 0 ? "+" : ""}${v} %`, invert: true });
  if (fc != null) line(g, [[X(0), Y(fc)], [X(state.meta.laps), Y(fc)]], "#8a92a3", 1.2 * dpr, [4 * dpr, 3 * dpr]);
  line(g, pts.map(([x, y]) => [X(x), Y(y)]), getComputedStyle(document.documentElement).getPropertyValue("--team") || "#e10600", 2 * dpr);
  const now = paceGapNow();
  $("#missNow").innerHTML = `<div class="kpi"><b>${pct(now)}</b><span>last 5 laps (negative: quicker, shown higher)</span></div><div class="kpi"><b>${pct(fc)}</b><span>forecast after ${esc(state.weekend?.pace?.[who.team]?.sessions?.at(-1)?.[0] || "the last session")}</span></div>`;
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
    const r = await askAgent(JSON.stringify({ messages: chat, event: $("#race").value, lap: replayLap() || undefined, ...askingAs() }));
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
