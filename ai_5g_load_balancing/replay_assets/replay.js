"use strict";

const data = JSON.parse(document.getElementById("replay-data").textContent);
const $ = id => document.getElementById(id);
const palette = getComputedStyle(document.documentElement);
const color = name => palette.getPropertyValue(name).trim();
const cases = {
  xn: {name: "Xn", color: color("--xn"), delay: data.delays.xn.xn_delay_ms},
  n2: {name: "N2", color: color("--n2"), delay: data.delays.n2.n2_delay_ms},
  slow_xn: {name: "Slow Xn", color: color("--slow"), delay: data.delays.slow_xn.xn_delay_ms},
};
const cellColors = [color("--xn"), color("--n2")];
const failure = color("--failure");
const current = color("--current");
const muted = color("--muted");
const ink = color("--ink");
const grid = color("--grid");
const routeNames = {boundary: "Cell boundary", coverage_gap: "Coverage gap"};
const profileNames = {pedestrian: "Pedestrian", vehicular: "Vehicular"};
const reasons = {
  handover_interruption: "Handover interruption",
  radio_link_failure: "Radio link failure",
  no_coverage: "No coverage",
};
const actors = {source: "Source cell", target: "Target cell", amf: "AMF"};
const formatTime = seconds => `${seconds.toFixed(2)} s`;
const cellName = id => id === null ? "Disconnected" : `Cell ${id}`;
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));
const caseViews = {};
let scenario;
let selected = "xn";
let playhead = 0;
let animation = null;
let lastFrame = 0;
const cellColor = id => cellColors[data.cells.findIndex(entry => entry[0] === id) % cellColors.length] || muted;

for (const [id] of data.cells) {
  const legend = document.createElement("span");
  const swatch = document.createElement("i");
  swatch.className = "cell-swatch";
  swatch.style.backgroundColor = cellColor(id);
  legend.append(swatch, cellName(id));
  $("cell-legend").append(legend);
}

function option(text, value) {
  const node = document.createElement("option");
  node.textContent = text;
  node.value = value;
  return node;
}

for (const [key, label] of Object.entries(cases)) {
  const card = document.createElement("article");
  card.dataset.policy = key;
  card.className = "case";
  card.innerHTML = `
    <button class="case-select" type="button" aria-pressed="false">
      <strong></strong><span></span>
    </button>
    <canvas class="map" role="img"></canvas>
    <div class="case-status"><strong></strong><span></span></div>
    <dl><div><dt>Preparation</dt><dd></dd></div><div><dt>Outage</dt><dd></dd></div>
      <div><dt>Timeouts</dt><dd></dd></div></dl>`;
  const button = card.querySelector("button");
  button.querySelector("strong").textContent = label.name;
  button.querySelector("span").textContent = `${label.delay} ms / hop`;
  button.addEventListener("click", () => { selected = key; render(); });
  const map = card.querySelector("canvas");
  map.setAttribute("aria-label", `UE route and serving cell for ${label.name}`);
  caseViews[key] = {button, map, status: card.querySelector(".case-status strong"),
                    cell: card.querySelector(".case-status span"), stats: card.querySelectorAll("dd")};
  $("comparison").append(card);
}

function canvas(idOrElement) {
  const element = typeof idOrElement === "string" ? $(idOrElement) : idOrElement;
  const {width, height} = element.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (element.width !== pixelWidth) element.width = pixelWidth;
  if (element.height !== pixelHeight) element.height = pixelHeight;
  const ctx = element.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = "11px ui-monospace, monospace";
  ctx.textBaseline = "middle";
  return {ctx, width, height};
}

function line(ctx, x1, y1, x2, y2, stroke, weight = 1) {
  ctx.beginPath();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = weight;
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function label(ctx, text, x, y, fill = muted, align = "left") {
  ctx.fillStyle = fill;
  ctx.textAlign = align;
  ctx.fillText(text, x, y);
}

function dot(ctx, x, y, radius, fill) {
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
}

function stateAt(segments, index) {
  let low = 0;
  let high = segments.length;
  while (low + 1 < high) {
    const middle = Math.floor((low + high) / 2);
    if (segments[middle][0] <= index) low = middle;
    else high = middle;
  }
  return segments[low];
}

function drawMap(view, key, index, state) {
  const {ctx, width, height} = canvas(view.map);
  const [ueX, ueY] = scenario.positions[index];
  const gap = scenario.route === "coverage_gap";
  const top = gap ? 130 : 42;
  const bottom = gap ? 5 : -2;
  const scale = Math.min((width - 28) / 104, (height - 29) / (top - bottom));
  const px = x => width / 2 + (x - 60) * scale;
  const py = y => height / 2 + ((top + bottom) / 2 - y) * scale;
  const [_, serving, , outage] = state;
  for (let x = 10; x <= 110; x += 10) line(ctx, px(x), 0, px(x), height, grid);
  for (let y = 0; y <= top; y += 10) line(ctx, 0, py(y), width, py(y), grid);

  ctx.beginPath();
  ctx.strokeStyle = "#618080";
  ctx.lineWidth = 2;
  const path = data.routes[scenario.route] || scenario.positions;
  const [startX, startY] = path[0];
  ctx.moveTo(px(startX), py(startY));
  for (let slot = 1; slot < path.length; slot++) {
    const [x, y] = path[slot];
    ctx.lineTo(px(x), py(y));
  }
  ctx.stroke();
  if (serving !== null && !outage) {
    const cell = data.cells.find(entry => entry[0] === serving);
    if (cell) {
      ctx.setLineDash([3, 4]);
      line(ctx, px(ueX), py(ueY), px(cell[1]), py(cell[2]), cases[key].color, 2);
      ctx.setLineDash([]);
    }
  }
  for (const [id, x, y] of data.cells) {
    const fill = cellColor(id);
    dot(ctx, px(x), py(y), 6, fill);
    dot(ctx, px(x), py(y), 2, color("--canvas"));
    label(ctx, cellName(id), px(x), Math.min(height - 8, py(y) + 17), fill, "center");
  }
  dot(ctx, px(ueX), py(ueY), 8, color("--canvas"));
  dot(ctx, px(ueX), py(ueY), 5, outage ? failure : current);
  label(ctx, "UE", px(ueX), Math.max(10, py(ueY) - 13), ink, "center");
}

function describeEvent(event) {
  if (event.message) return event.message.toLowerCase().replace(/^./, c => c.toUpperCase());
  return ({
    preparation_started: "Preparation started", prepared: "Target admitted UE",
    radio_switched: "Radio switched", followup_started: "Radio service resumed",
    timed_out: "Signaling timed out", rejected: "Target rejected handover",
    cancelled: "Transaction cancelled", unavailable: "Xn route unavailable",
    path_switch_acknowledged: "Path switch acknowledged", handover_notified: "Handover notified",
  })[event.event] || event.event;
}

function drawTimeline(run, now) {
  const {ctx, width, height} = canvas("timeline");
  const lanes = {source: 43, amf: 84, target: 125};
  const left = 91;
  const right = width - 18;
  const windowSize = Number($("window").value);
  const start = clamp(now - windowSize * .37, 0, Math.max(0, duration() - windowSize));
  const end = start + windowSize;
  const x = t => left + (t - start) * (right - left) / windowSize;
  const axis = height - 23;
  for (const [actor, y] of Object.entries(lanes)) {
    label(ctx, actors[actor], 10, y);
    line(ctx, left, y, right, y, grid);
  }
  const ticks = width > 445 ? 4 : 2;
  for (let i = 0; i <= ticks; i++) {
    const tick = start + i * windowSize / ticks;
    line(ctx, x(tick), 24, x(tick), axis - 9, grid);
    label(ctx, formatTime(tick), x(tick), axis + 9, muted, i === 0 ? "left" : i === ticks ? "right" : "center");
  }
  for (const [index, segment] of run.segments.entries()) {
    if (!segment[3]) continue;
    const from = Math.max(start, segment[0] * data.dt);
    const to = Math.min(end, (run.segments[index + 1]?.[0] ?? scenario.positions.length) * data.dt);
    if (from >= to) continue;
    ctx.fillStyle = failure;
    ctx.globalAlpha = .52;
    ctx.fillRect(x(from), axis - 10, Math.max(1, x(to) - x(from)), 4);
    ctx.globalAlpha = 1;
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, 17, right - left, axis - 27);
  ctx.clip();
  const outstanding = new Map();
  for (const event of run.events) {
    const key = `${event.transaction}/${event.message}`;
    if (event.time_s > end) break;
    if (event.event === "message_sent") outstanding.set(key, event);
    if (event.event === "timed_out" && event.time_s >= start) {
      const xx = x(event.time_s);
      line(ctx, xx - 4, 17, xx + 4, 25, failure, 2);
      line(ctx, xx - 4, 25, xx + 4, 17, failure, 2);
    }
    if (event.event === "message_lost" && event.time_s >= start) {
      dot(ctx, x(event.time_s), lanes[event.sender], 4, failure);
    }
    if (event.event !== "message_delivered" || event.time_s < start || !outstanding.has(key)) continue;
    const sent = outstanding.get(key);
    const a = x(sent.time_s);
    const b = x(event.time_s);
    const ya = lanes[event.sender];
    const yb = lanes[event.recipient];
    const tint = event.interface === "N2" ? cases.n2.color : cases.xn.color;
    ctx.globalAlpha = event.time_s <= now + 1e-8 ? 1 : .35;
    line(ctx, a, ya, b, yb, tint, 1.7);
    const direction = Math.atan2(yb - ya, b - a);
    for (const angle of [direction - .55, direction + .55]) {
      line(ctx, b, yb, b - 7 * Math.cos(angle), yb - 7 * Math.sin(angle), tint, 1.7);
    }
    ctx.globalAlpha = 1;
    if (sent.time_s <= now && now < event.time_s) {
      const progress = (now - sent.time_s) / (event.time_s - sent.time_s);
      dot(ctx, x(now), ya + (yb - ya) * progress, 3.5, tint);
    }
  }
  line(ctx, x(now), 16, x(now), axis - 11, current, 1.5);
  ctx.restore();
}

function drawService(now) {
  const {ctx, width, height} = canvas("service");
  const left = 52;
  const right = width - 18;
  const top = 14;
  const bottom = height - 69;
  const maxRate = scenario.maxRate;
  const x = t => left + (right - left) * t / (duration() || 1);
  const y = r => bottom - (bottom - top) * r / maxRate;
  for (const rate of [0, maxRate / 2, maxRate]) {
    line(ctx, left, y(rate), right, y(rate), grid);
    label(ctx, rate.toFixed(1), left - 8, y(rate), muted, "right");
  }
  for (let i = 0; i <= 4; i++) {
    const t = duration() * i / 4;
    label(ctx, `${t.toFixed(1)} s`, x(t), height - 10, muted, i === 0 ? "left" : i === 4 ? "right" : "center");
  }
  const keys = Object.keys(cases);
  for (const key of [...keys.filter(candidate => candidate !== selected), selected]) {
    const strip = bottom + 12 + keys.indexOf(key) * 13;
    const segments = scenario.cases[key].segments;
    label(ctx, cases[key].name, left - 6, strip + 3, cases[key].color, "right");
    ctx.beginPath();
    ctx.lineWidth = key === selected ? 2 : 1;
    ctx.globalAlpha = key === selected ? 1 : .49;
    ctx.strokeStyle = cases[key].color;
    ctx.moveTo(left, y(segments[0][2]));
    for (const [index, [slot, serving, rate, outage]] of segments.entries()) {
      const start = x(slot * data.dt);
      const end = x((segments[index + 1]?.[0] ?? scenario.positions.length - 1) * data.dt);
      ctx.lineTo(start, y(rate));
      ctx.lineTo(end, y(rate));
      ctx.fillStyle = outage || serving === null ? failure : cellColor(serving);
      ctx.fillRect(start, strip, Math.max(0, end - start), 6);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }
  line(ctx, x(now), top - 4, x(now), height - 22, current, 1.5);
}

const duration = () => (scenario.positions.length - 1) * data.dt;
const firstEvent = () => scenario.cases[selected].events[0]?.time_s
  ?? Object.values(scenario.cases).find(run => run.events.length)?.events[0].time_s;

function render() {
  const index = clamp(Math.floor(playhead / data.dt + 1e-8), 0, scenario.positions.length - 1);
  $("scrub").value = index;
  $("clock").textContent = `${playhead.toFixed(2)} / ${formatTime(duration())}`;
  $("scrub").setAttribute("aria-valuetext", formatTime(playhead));
  for (const [key, view] of Object.entries(caseViews)) {
    const run = scenario.cases[key];
    const state = stateAt(run.segments, index);
    const [, serving, rate, outage] = state;
    view.button.setAttribute("aria-pressed", String(key === selected));
    view.status.textContent = outage ? (reasons[outage] || outage) : cellName(serving);
    view.status.dataset.outage = String(Boolean(outage));
    view.cell.textContent = `${rate.toFixed(2)} Mbit/s`;
    view.stats[0].textContent = run.stats.preparation === null ? "—" : `${Math.round(run.stats.preparation * 1000)} ms`;
    view.stats[1].textContent = formatTime(run.stats.outage);
    view.stats[2].textContent = run.stats.timeouts;
    drawMap(view, key, index, state);
  }
  const run = scenario.cases[selected];
  const latest = run.events.findLast(event => event.time_s <= playhead + 1e-8);
  $("signal-context").textContent = `${cases[selected].name} · ${run.stats.handovers} handover${run.stats.handovers === 1 ? "" : "s"} · final ${cellName(run.stats.finalCell).toLowerCase()}`;
  $("event-title").textContent = latest ? describeEvent(latest)
    : run.events.length ? "Awaiting first signaling event" : "No handover signaling on this route";
  $("event-detail").textContent = latest
    ? [formatTime(latest.time_s), latest.interface, latest.sender && `${actors[latest.sender]} → ${actors[latest.recipient]}`, latest.message && latest.event.replace("message_", "")].filter(Boolean).join(" · ")
    : run.events.length ? `First event at ${formatTime(run.events[0].time_s)}` : "Radio recovery is visible in the service chart.";
  $("previous").disabled = !run.events.some(event => event.time_s < playhead - 1e-8);
  $("next").disabled = !run.events.some(event => event.time_s > playhead + 1e-8);
  $("jump").disabled = firstEvent() === undefined;
  drawTimeline(run, playhead);
  drawService(playhead);
}

function setTime(time) {
  playhead = clamp(time, 0, duration());
  render();
}

function stop() {
  if (animation !== null) cancelAnimationFrame(animation);
  animation = null;
  $("play").textContent = "Play";
}

function animate(timestamp) {
  const delta = Math.min(.1, (timestamp - lastFrame) / 1000) * Number($("speed").value);
  lastFrame = timestamp;
  setTime(playhead + delta);
  if (playhead >= duration()) stop();
  else animation = requestAnimationFrame(animate);
}

function switchScenario() {
  stop();
  const options = data.scenarios.filter(row => row.route === $("route").value);
  const saved = $("profile").value;
  $("profile").replaceChildren(...options.map(row =>
    option(`${profileNames[row.profile] || row.profile} · ${row.speed} m/s`, row.profile)));
  if (options.some(row => row.profile === saved)) $("profile").value = saved;
  else if (options.some(row => row.profile === "vehicular")) $("profile").value = "vehicular";
  scenario = options.find(row => row.profile === $("profile").value);
  scenario.maxRate = Object.values(scenario.cases).reduce(
    (max, run) => run.segments.reduce((peak, segment) => Math.max(peak, segment[2]), max), 1);
  $("scrub").max = scenario.positions.length - 1;
  $("play").disabled = duration() === 0;
  setTime(firstEvent() ?? 0);
}

$("route").replaceChildren(...Array.from(new Set(data.scenarios.map(row => row.route)),
                                        route => option(routeNames[route] || route, route)));
$("route").addEventListener("change", switchScenario);
$("profile").addEventListener("change", switchScenario);
$("window").addEventListener("change", render);
$("scrub").addEventListener("input", () => { stop(); setTime(Number($("scrub").value) * data.dt); });
$("jump").addEventListener("click", () => { stop(); setTime(firstEvent() ?? 0); });
$("play").addEventListener("click", () => {
  if (animation !== null) { stop(); return; }
  if (playhead >= duration()) setTime(0);
  lastFrame = performance.now();
  $("play").textContent = "Pause";
  animation = requestAnimationFrame(animate);
});
for (const [id, direction] of [["previous", -1], ["next", 1]]) {
  $(id).addEventListener("click", () => {
    stop();
    const events = scenario.cases[selected].events;
    const match = direction === 1 ? events.find(event => event.time_s > playhead + 1e-8)
      : events.findLast(event => event.time_s < playhead - 1e-8);
    if (match) setTime(match.time_s);
  });
}
$("service").addEventListener("click", event => {
  stop();
  const rect = $("service").getBoundingClientRect();
  setTime(duration() * clamp((event.clientX - rect.left - 52) / (rect.width - 70), 0, 1));
});
switchScenario();
const observer = new ResizeObserver(render);
for (const element of document.querySelectorAll("canvas")) observer.observe(element);
