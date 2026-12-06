"use strict";
const $ = (s) => document.querySelector(s);
let flowChart = null, flowChart2 = null, utilChart = null, forecastChart = null;

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $("#view-" + btn.dataset.view).classList.add("active");
    refresh();
  });
});

async function getJSON(url) { const r = await fetch(url); return r.json(); }

function slotHTML(s) {
  const cls = s.occupied ? "occupied" : "free";
  const detail = s.occupied ? (s.plate ? "Plate " + s.plate : "Track " + s.track_id) : "Available";
  return `<div class="slot ${cls}">${s.slot_id}<small>${detail}</small></div>`;
}

async function refreshOverview() {
  const o = await getJSON("/api/overview");
  $("#stat-free").textContent = o.free_slots + " / " + o.total_slots;
  $("#stat-counted").textContent = o.vehicles_counted;
  $("#stat-congestion").textContent = o.congestion_level;
  $("#stat-events").textContent = o.active_events;
}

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
      options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { stepSize: 1 } } } } });
  }
}

async function refreshFlow() {
  const flow = await getJSON("/api/flow");
  const labels = flow.map((_, i) => i + 1);
  const data = flow.map((f) => f.vehicles);
  if (!window.Chart) return;
  const cfg = { type: "line", data: { labels, datasets: [{ label: "Vehicles in view", data,
    borderColor: "#0e7c66", backgroundColor: "rgba(14,124,102,.12)", fill: true, tension: .3, pointRadius: 0 }] },
    options: { scales: { y: { beginAtZero: true } } } };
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
      { label: "Actual", data: f.actual, borderColor: "#17222b", pointRadius: 0, tension: .3 },
      { label: "Predicted", data: f.predicted, borderColor: "#0e7c66", pointRadius: 0, tension: .3 }] } });
}

async function refreshIntersection() {
  const d = await getJSON("/api/intersection");
  $("#signal-state").textContent = d.signal ? d.signal.state : "not recorded";
  $("#signal-violations").textContent = d.violations.length;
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
