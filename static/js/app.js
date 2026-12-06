"use strict";
const $ = (s) => document.querySelector(s);
let flowChart = null, flowChart2 = null, utilChart = null, forecastChart = null;
const ACCENT = "#1f7aec", ACCENT_FILL = "rgba(31,122,236,.12)", INK = "#0f172a";
const CHART_ANIM = { duration: 700, easing: "easeOutQuart" };

/* ---------- sidebar toggle: rail on desktop, off-canvas on mobile ---------- */
$("#sidebar-toggle").addEventListener("click", () => {
  if (window.matchMedia("(max-width: 860px)").matches) {
    document.body.classList.toggle("nav-open");
  } else {
    document.body.classList.toggle("nav-collapsed");
  }
});
$("#nav-backdrop").addEventListener("click", () => document.body.classList.remove("nav-open"));

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $("#view-" + btn.dataset.view).classList.add("active");
    document.body.classList.remove("nav-open");
    refresh();
  });
});

async function getJSON(url) { const r = await fetch(url); return r.json(); }

/* Animated number counter: eases from the last shown value to the new one. */
function animateNumber(el, to, suffix = "") {
  if (!el) return;
  const from = parseInt(el.dataset.v || "0", 10);
  el.dataset.v = to;
  if (from === to) { el.textContent = to + suffix; return; }
  const t0 = performance.now(), dur = 650;
  (function step(t) {
    const p = Math.min(1, (t - t0) / dur);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = Math.round(from + (to - from) * eased) + suffix;
    if (p < 1) requestAnimationFrame(step);
  })(t0);
}

function slotHTML(s) {
  const cls = s.occupied ? "occupied" : "free";
  const detail = s.occupied ? (s.plate ? "Plate " + s.plate : "Track " + s.track_id) : "Available";
  return `<div class="slot ${cls}">${s.slot_id}<small>${detail}</small></div>`;
}

function renderOverview(o) {
  animateNumber($("#stat-free"), o.free_slots, " / " + o.total_slots);
  animateNumber($("#stat-counted"), o.vehicles_counted);
  $("#stat-congestion").textContent = o.congestion_level;
  animateNumber($("#stat-events"), o.active_events);
}

async function refreshOverview() { renderOverview(await getJSON("/api/overview")); }

async function refreshSlots() {
  const slots = await getJSON("/api/slots");
  const html = slots.map(slotHTML).join("");
  $("#slot-map").innerHTML = html;
  $("#slot-map-overview").innerHTML = html;
  const occ = slots.filter((s) => s.occupied).length;
  if (window.Chart) {
    const data = [slots.length - occ, occ];
    if (utilChart) { utilChart.data.datasets[0].data = data; utilChart.update(); }
    else utilChart = new Chart($("#util-chart"), { type: "bar",
      data: { labels: ["Free", "Occupied"], datasets: [{ data, backgroundColor: ["#16a34a", "#dc2626"] }] },
      options: { animation: CHART_ANIM, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } } } });
  }
}

async function refreshFlow() {
  const flow = await getJSON("/api/flow");
  const labels = flow.map((_, i) => i + 1);
  const data = flow.map((f) => f.vehicles);
  if (!window.Chart) return;
  const cfg = { type: "line", data: { labels, datasets: [{ label: "Vehicles in view", data,
    borderColor: ACCENT, backgroundColor: ACCENT_FILL, fill: true, tension: .3, pointRadius: 0 }] },
    options: { animation: CHART_ANIM, scales: { y: { beginAtZero: true } } } };
  if (flowChart) { flowChart.data.labels = labels; flowChart.data.datasets[0].data = data; flowChart.update(); }
  else flowChart = new Chart($("#flow-chart"), cfg);
  if (flowChart2) { flowChart2.data.labels = labels; flowChart2.data.datasets[0].data = data; flowChart2.update(); }
  else flowChart2 = new Chart($("#flow-chart-2"), cfg);
}

async function refreshCounts() {
  const cls = $("#filter-class").value, dir = $("#filter-direction").value;
  const rows = await getJSON(`/api/counts?class_name=${encodeURIComponent(cls)}&direction=${encodeURIComponent(dir)}`);
  $("#counts-table tbody").innerHTML = rows.map((r) =>
    `<tr><td>${r.class_name}</td><td>${r.direction}</td><td>${r.n}</td></tr>`).join("");
}

async function refreshPlates() {
  const q = $("#plate-search").value.trim();
  const rows = await getJSON("/api/plates?q=" + encodeURIComponent(q));
  $("#plates-empty").style.display = rows.length ? "none" : "block";
  $("#plates-table tbody").innerHTML = rows.map((r) =>
    `<tr><td>${r.plate}</td><td>${r.track_id}</td><td>${r.confidence}</td>` +
    `<td>${r.uncertain ? '<span class="badge uncertain">Uncertain</span>' : '<span class="badge">Read</span>'}</td></tr>`).join("");
}

async function refreshEvents() {
  const sev = $("#filter-severity").value;
  const rows = await getJSON("/api/events?severity=" + encodeURIComponent(sev));
  $("#events-empty").style.display = rows.length ? "none" : "block";
  $("#event-list").innerHTML = rows.map((e) =>
    `<li class="${e.severity}"><strong>${e.type.replaceAll("_", " ")}</strong> — ${e.detail}` +
    ` <span class="badge">${e.severity}</span></li>`).join("");
}

async function refreshForecast() {
  const f = await getJSON("/api/forecast");
  const el = $("#forecast-metrics");
  if (!f.actual) { el.textContent = f.message || "No forecast available yet."; return; }
  el.textContent = `Source: ${f.source}. LSTM MAE ${f.mae}, RMSE ${f.rmse}. ` +
    `Persistence baseline MAE ${f.baseline_mae}, RMSE ${f.baseline_rmse}.`;
  if (!window.Chart) return;
  const labels = f.actual.map((_, i) => i + 1);
  if (forecastChart) forecastChart.destroy();
  forecastChart = new Chart($("#forecast-chart"), { type: "line",
    data: { labels, datasets: [
      { label: "Actual", data: f.actual, borderColor: INK, pointRadius: 0, tension: .3 },
      { label: "Predicted", data: f.predicted, borderColor: ACCENT, pointRadius: 0, tension: .3 }] },
    options: { animation: CHART_ANIM } });
}

async function refreshIntersection() {
  const d = await getJSON("/api/intersection");
  $("#signal-state").textContent = d.signal ? d.signal.state : "not recorded";
  animateNumber($("#signal-violations"), d.violations.length);
  const rows = Object.keys(d.queues).map((a) =>
    `<tr><td>${a}</td><td>${d.queues[a]}</td><td>${d.recommended_green_s[a] ?? "–"}</td></tr>`).join("");
  $("#queue-table tbody").innerHTML = rows;
  $("#intersection-note").textContent = d.note;
  $("#violations-empty").style.display = d.violations.length ? "none" : "block";
  $("#violation-list").innerHTML = d.violations.map((e) =>
    `<li class="high"><strong>Red-light violation</strong> — ${e.detail}</li>`).join("");
}

async function refreshSigns() {
  const q = $("#sign-search").value.trim();
  const rows = await getJSON("/api/signs?q=" + encodeURIComponent(q));
  $("#signs-empty").style.display = rows.length ? "none" : "block";
  $("#signs-table tbody").innerHTML = rows.map((r) =>
    `<tr><td>${r.label}</td><td>${r.confidence}</td>` +
    `<td>${r.uncertain ? '<span class="badge uncertain">Uncertain</span>' : '<span class="badge">Read</span>'}</td>` +
    `<td>${r.scene || ""}</td></tr>`).join("");
}

function refresh() {
  refreshOverview(); refreshSlots(); refreshFlow();
  refreshCounts(); refreshPlates(); refreshEvents(); refreshForecast();
  refreshIntersection(); refreshSigns();
}
$("#plate-search").addEventListener("input", refreshPlates);
$("#filter-class").addEventListener("change", refreshCounts);
$("#filter-direction").addEventListener("change", refreshCounts);
$("#filter-severity").addEventListener("change", refreshEvents);
$("#sign-search").addEventListener("input", refreshSigns);
refresh();
setInterval(refreshOverview, 5000);
setInterval(refreshSlots, 5000);
setInterval(refreshFlow, 5000);

/* Live stats over the WebSocket endpoint; polling above stays as fallback. */
function connectWS() {
  try {
    const proto = location.protocol === "https:" ? "wss://" : "ws://";
    const ws = new WebSocket(proto + location.host + "/ws/stats");
    ws.onmessage = (m) => { try { renderOverview(JSON.parse(m.data)); } catch (e) { /* keep polling */ } };
    ws.onclose = () => setTimeout(connectWS, 4000);
    ws.onerror = () => ws.close();
  } catch (e) { /* WebSocket unavailable; polling covers it */ }
}
connectWS();
