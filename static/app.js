const trackCanvas = document.getElementById("trackCanvas");
const tCtx = trackCanvas.getContext("2d");

const brainCanvas = document.getElementById("brainCanvas");
const bCtx = brainCanvas.getContext("2d");

const histCanvas = document.getElementById("weightHistCanvas");
const hCtx = histCanvas.getContext("2d");

let trackData = null;
let lastState = null;
let currentMode = "single";
let mapTool = "inspect"; // "inspect" | "obstacle" | "ice"
let drawingTrack = false;
let isMouseDrawing = false;
let customPoints = [];
let batchPollTimer = null;

// Human controls state
const humanKeys = { up: false, down: false, left: false, right: false, brake: false };

// ============================================================================
// WebSocket setup (started at bottom of file after all charts & constants init)
// ============================================================================
const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
let ws = null;
let receivedValidTick = false;

function drawCanvasBanner(title, subtitle) {
  tCtx.clearRect(0, 0, trackCanvas.width, trackCanvas.height);
  tCtx.fillStyle = "#080d18";
  tCtx.fillRect(0, 0, trackCanvas.width, trackCanvas.height);
  tCtx.fillStyle = "#f59e0b";
  tCtx.font = "bold 18px Inter, Segoe UI, sans-serif";
  tCtx.textAlign = "center";
  tCtx.fillText(title, trackCanvas.width / 2, trackCanvas.height / 2 - 12);
  tCtx.fillStyle = "#cbd5e1";
  tCtx.font = "13px Inter, Segoe UI, sans-serif";
  tCtx.fillText(subtitle, trackCanvas.width / 2, trackCanvas.height / 2 + 16);
}

function connectWS() {
  if (window.location.protocol === "file:") {
    drawCanvasBanner(
      "Отвори приложението през локалния сървър",
      "Стартирай uvicorn server:app --reload и отвори http://127.0.0.1:8000"
    );
    return;
  }

  ws = new WebSocket(`${wsProtocol}//${window.location.host}/ws`);
  ws.onopen = () => showToast("Свързан с NeuroEvolution сървъра");
  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "init" || msg.type === "track_update") {
        trackData = msg.track;
        const trafficBtn = document.getElementById("btn-traffic");
        if (trafficBtn && trackData) {
          trafficBtn.classList.toggle("active", Boolean(trackData.traffic_enabled));
        }
      }
      if (msg.data) {
        if (!msg.data.pop_a) {
          drawCanvasBanner(
            "Старият Python сървър все още работи!",
            "Натисни Ctrl+C в терминала и пусни отново: uvicorn server:app --reload"
          );
          showToast("Рестартирай uvicorn сървъра в терминала!");
          return;
        }
        receivedValidTick = true;
        lastState = msg.data;
        currentMode = msg.data.mode;
        renderTrack(msg.data);
        renderBrain(msg.data.inspected_brain, msg.data.inspected_meta);
        updateHUD(msg.data, msg.paused, msg.speed);
      }
    } catch (err) {
      console.error("WS message error:", err);
      showToast(`JS грешка: ${err.message}`);
    }
  };
  ws.onclose = () => {
    if (!receivedValidTick) {
      drawCanvasBanner(
        "Свързване със сървъра...",
        "Увери се, че работи: uvicorn server:app --reload (http://127.0.0.1:8000)"
      );
    }
    setTimeout(connectWS, 1500);
  };
}

function sendAction(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
  }
}

function showToast(text) {
  const el = document.getElementById("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 2600);
}

// ============================================================================
// Charts (Chart.js)
// ============================================================================
const baseChartOpts = {
  responsive: true,
  maintainAspectRatio: false,
  animation: false,
  plugins: {
    legend: { labels: { color: "#cbd5e1", font: { size: 10 }, boxWidth: 12 } },
  },
  scales: {
    x: { ticks: { color: "#64748b", maxTicksLimit: 10, font: { size: 10 } }, grid: { color: "#141d30" } },
    y: { ticks: { color: "#64748b", font: { size: 10 } }, grid: { color: "#141d30" } },
  },
};

const hasChart = typeof Chart !== "undefined";

const fitnessChart = hasChart ? new Chart(document.getElementById("fitnessChart").getContext("2d"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      { label: "Pop A Best", data: [], borderColor: "#00f5d4", backgroundColor: "rgba(0,245,212,0.1)", borderWidth: 2, tension: 0.25, pointRadius: 1.5 },
      { label: "Pop A Mean", data: [], borderColor: "#38bdf8", borderWidth: 1.5, borderDash: [4, 4], tension: 0.25, pointRadius: 0 },
      { label: "Pop B Best", data: [], borderColor: "#e879f9", backgroundColor: "rgba(232,121,249,0.08)", borderWidth: 2, tension: 0.25, pointRadius: 1.5, hidden: true },
      { label: "Pop B Mean", data: [], borderColor: "#f59e0b", borderWidth: 1.5, borderDash: [4, 4], tension: 0.25, pointRadius: 0, hidden: true },
    ],
  },
  options: baseChartOpts,
}) : null;

const diversityChart = hasChart ? new Chart(document.getElementById("diversityChart").getContext("2d"), {
  type: "line",
  data: {
    labels: [],
    datasets: [
      { label: "Diversity A", data: [], borderColor: "#a78bfa", borderWidth: 2, tension: 0.25, pointRadius: 0, yAxisID: "y" },
      { label: "Оцелели A (%)", data: [], borderColor: "#10b981", borderWidth: 1.8, tension: 0.25, pointRadius: 0, yAxisID: "y1" },
      { label: "Diversity B", data: [], borderColor: "#e879f9", borderWidth: 1.5, borderDash: [3, 3], tension: 0.25, pointRadius: 0, yAxisID: "y", hidden: true },
    ],
  },
  options: {
    ...baseChartOpts,
    scales: {
      x: baseChartOpts.scales.x,
      y: { type: "linear", position: "left", ticks: { color: "#a78bfa", font: { size: 10 } }, grid: { color: "#141d30" } },
      y1: { type: "linear", position: "right", min: 0, max: 100, ticks: { color: "#10b981", font: { size: 10 } }, grid: { drawOnChartArea: false } },
    },
  },
}) : null;

const batchChart = hasChart ? new Chart(document.getElementById("batchChart").getContext("2d"), {
  type: "line",
  data: { labels: [], datasets: [] },
  options: baseChartOpts,
}) : null;

const ARCH_NAMES = {
  mlp_4: "4 Неврона",
  mlp_12: "12 Неврона",
  mlp_24: "24 Неврона",
  deep_12_8: "Deep 12→8",
  rnn_8: "RNN 8 (Памет)",
  neat: "NEAT",
  custom: "Зареден AI",
};

function archLabel(arch) {
  return ARCH_NAMES[arch] || arch;
}

function quickSetArch(popTag, arch) {
  const key = popTag === "B" ? "pop_b" : "pop_a";
  const cfgSelect = document.getElementById(popTag === "B" ? "cfg-arch-b" : "cfg-arch-a");
  if (cfgSelect) cfgSelect.value = arch;
  const topSelect = document.getElementById(popTag === "B" ? "top-arch-b" : "top-arch-a");
  if (topSelect) topSelect.value = arch;
  sendAction({ action: "configure", config: { [key]: { arch } } });
  showToast(`Популация ${popTag} → ${archLabel(arch)}`);
}

// ============================================================================
// UI Controls & Actions
// ============================================================================
function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab-content").forEach((c) => c.classList.toggle("active", c.id === `tab-${tabName}`));
}

function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  sendAction({ action: "set_mode", mode });
  if (mode === "human") {
    showToast("Режим Човек vs AI: карай с WASD / Стрелки + Space за ръчна!");
  } else if (mode === "dual") {
    showToast("Дуел Арена: Популация A (Циан) vs Популация B (Магента)");
  }
}

function setSpeed(speed) {
  document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.speed) === speed));
  sendAction({ action: "set_speed", speed });
}

function togglePause() { sendAction({ action: "toggle_pause" }); }
function resetSim() { sendAction({ action: "reset" }); }

function changeTrack(preset) {
  const keepBrains = document.getElementById("keepBrainsCheck").checked;
  if (preset !== "random") {
    document.getElementById("trackSelect").value = preset;
  }
  sendAction({ action: "set_track", preset, keep_brains: keepBrains });
  showToast(keepBrains ? "Нова писта (шампионите са прехвърлени!)" : "Заредена нова писта");
}

function setMapTool(tool) {
  mapTool = tool;
  document.querySelectorAll(".tool-btn").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
  const hints = {
    inspect: "Кликни кола на пистата за инспекция на мозъка ѝ",
    obstacle: "Кликни върху пистата, за да поставиш препятствие (конус)",
    ice: "Кликни върху пистата, за да добавиш хлъзгава ледена зона",
  };
  document.getElementById("track-status-hint").textContent = hints[tool] || "";
}

function toggleTraffic() { sendAction({ action: "toggle_traffic" }); }
function clearHazards() { sendAction({ action: "clear_hazards" }); showToast("Препятствията са изчистени"); }

function followLeader(popTag) {
  if (!lastState) return;
  const leader = lastState.cars.find((c) => c.pop === popTag && c.is_leader);
  if (leader) {
    sendAction({ action: "select_car", car_id: leader.id });
    showToast(`Инспектираш Лидер ${popTag}`);
  } else {
    sendAction({ action: "select_car", car_id: null });
  }
}

function applyLabConfig() {
  const cfg = {
    physics_mode: document.getElementById("cfg-physics").value,
    ray_count: Number(document.getElementById("cfg-rays").value),
    sensor_noise: Number(document.getElementById("cfg-noise").value) / 100.0,
    pop_a: {
      arch: document.getElementById("cfg-arch-a").value,
      activation: document.getElementById("cfg-act-a").value,
      selection: document.getElementById("cfg-sel-a").value,
      population_size: Number(document.getElementById("cfg-pop-a").value),
      adaptive_mutation: document.getElementById("cfg-adapt-a").checked,
    },
    pop_b: {
      arch: document.getElementById("cfg-arch-b").value,
      activation: document.getElementById("cfg-act-b").value,
      selection: document.getElementById("cfg-sel-b").value,
      population_size: Number(document.getElementById("cfg-pop-b").value),
      adaptive_mutation: document.getElementById("cfg-adapt-b").checked,
    },
  };
  sendAction({ action: "configure", config: cfg });
  showToast("Конфигурацията е приложена!");
}

function runGeneralizationTest() {
  const noise = Math.max(0.06, Number(document.getElementById("cfg-noise").value) / 100.0);
  sendAction({ action: "run_generalization", noise });
  showToast("Тествам шампиона на 3 невиждани писти...");
}

// Save / Load Champion Brain JSON
function exportBrain(popTag) {
  window.location.href = `/api/brain/export/${popTag}`;
}

function triggerImportBrain() {
  document.getElementById("brainFileInput").click();
}

async function handleImportBrain(event) {
  const file = event.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const json = JSON.parse(text);
    const res = await fetch("/api/brain/import/A", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(json),
    });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || "Грешка при зареждане");
    showToast(`Зареден мозък (${out.type.toUpperCase()}, ${out.params} парам.)!`);
  } catch (err) {
    showToast(`Грешка: ${err.message}`);
  } finally {
    event.target.value = "";
  }
}

// ============================================================================
// Custom Track Drawing & Interactive Canvas Click
// ============================================================================
function getCanvasPos(e) {
  const rect = trackCanvas.getBoundingClientRect();
  return {
    x: ((e.clientX - rect.left) / rect.width) * trackCanvas.width,
    y: ((e.clientY - rect.top) / rect.height) * trackCanvas.height,
  };
}

function toggleDrawTrack() {
  drawingTrack = !drawingTrack;
  customPoints = [];
  isMouseDrawing = false;
  document.getElementById("btn-draw-track").classList.toggle("active", drawingTrack);
  document.getElementById("draw-banner").style.display = drawingTrack ? "flex" : "none";
}

function cancelDrawTrack() {
  drawingTrack = false;
  customPoints = [];
  isMouseDrawing = false;
  document.getElementById("btn-draw-track").classList.remove("active");
  document.getElementById("draw-banner").style.display = "none";
}

function finishDrawTrack() {
  if (customPoints.length < 6) {
    showToast("Нарисувай по-дълга затворена форма!");
    return;
  }
  const keepBrains = document.getElementById("keepBrainsCheck").checked;
  sendAction({ action: "set_track", preset: "custom", custom_points: customPoints, keep_brains: keepBrains });
  cancelDrawTrack();
  showToast("Потребителската писта е създадена!");
}

trackCanvas.addEventListener("mousedown", (e) => {
  const pos = getCanvasPos(e);
  if (drawingTrack) {
    isMouseDrawing = true;
    customPoints = [[pos.x, pos.y]];
    return;
  }
  if (mapTool === "obstacle") {
    sendAction({ action: "add_obstacle", x: pos.x, y: pos.y });
  } else if (mapTool === "ice") {
    sendAction({ action: "add_ice", x: pos.x, y: pos.y });
  } else if (mapTool === "inspect" && lastState) {
    let best = null;
    let bestD = 26;
    for (const c of lastState.cars) {
      const d = Math.hypot(c.x - pos.x, c.y - pos.y);
      if (d < bestD) {
        bestD = d;
        best = c;
      }
    }
    if (best) {
      sendAction({ action: "select_car", car_id: best.id });
      showToast(`Избрана кола: ${best.id}`);
    }
  }
});

trackCanvas.addEventListener("mousemove", (e) => {
  if (!drawingTrack || !isMouseDrawing) return;
  const pos = getCanvasPos(e);
  const last = customPoints[customPoints.length - 1];
  if (!last || Math.hypot(pos.x - last[0], pos.y - last[1]) > 22) {
    customPoints.push([pos.x, pos.y]);
  }
});

window.addEventListener("mouseup", () => {
  if (drawingTrack && isMouseDrawing) {
    isMouseDrawing = false;
    if (customPoints.length >= 8) {
      finishDrawTrack();
    }
  }
});

// ============================================================================
// Human Keyboard Controls
// ============================================================================
function handleKey(e, isDown) {
  if (currentMode !== "human") return;
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  const code = e.code;
  let changed = false;
  if (code === "KeyW" || code === "ArrowUp") { humanKeys.up = isDown; changed = true; }
  if (code === "KeyS" || code === "ArrowDown") { humanKeys.down = isDown; changed = true; }
  if (code === "KeyA" || code === "ArrowLeft") { humanKeys.left = isDown; changed = true; }
  if (code === "KeyD" || code === "ArrowRight") { humanKeys.right = isDown; changed = true; }
  if (code === "Space") { humanKeys.brake = isDown; changed = true; }
  if (changed) {
    e.preventDefault();
    sendAction({ action: "human_input", ...humanKeys });
  }
}
window.addEventListener("keydown", (e) => handleKey(e, true));
window.addEventListener("keyup", (e) => handleKey(e, false));

// ============================================================================
// HUD & Analytics Update
// ============================================================================
function updateHUD(data, paused, speed) {
  const popA = data.pop_a;
  const popB = data.pop_b;
  const isDual = data.mode === "dual" && popB;

  const nameA = archLabel(popA.arch);
  const nameB = isDual ? archLabel(popB.arch) : "";

  document.querySelectorAll("[data-mode]").forEach((b) => b.classList.toggle("active", b.dataset.mode === data.mode));
  document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.speed) === speed));
  document.getElementById("btn-pause").textContent = paused ? "Продължи" : "Пауза";

  // Sync topbar quick-arch controls & lab dropdowns
  document.getElementById("quick-arch-single").style.display = isDual ? "none" : "inline-flex";
  document.getElementById("quick-arch-dual").style.display = isDual ? "inline-flex" : "none";
  document.querySelectorAll(".quick-arch-btn").forEach((b) => b.classList.toggle("active", b.dataset.arch === popA.arch));
  const topA = document.getElementById("top-arch-a");
  const topB = document.getElementById("top-arch-b");
  const cfgA = document.getElementById("cfg-arch-a");
  const cfgB = document.getElementById("cfg-arch-b");
  if (topA && topA.value !== popA.arch && ARCH_NAMES[popA.arch]) topA.value = popA.arch;
  if (cfgA && cfgA.value !== popA.arch && ARCH_NAMES[popA.arch]) cfgA.value = popA.arch;
  if (isDual) {
    if (topB && topB.value !== popB.arch && ARCH_NAMES[popB.arch]) topB.value = popB.arch;
    if (cfgB && cfgB.value !== popB.arch && ARCH_NAMES[popB.arch]) cfgB.value = popB.arch;
  }

  // On-canvas top-right color legend (always shows exact arch + params!)
  document.getElementById("tl-text-a").textContent = `A: ${nameA} (${popA.param_count} парам.)`;
  document.getElementById("tl-row-b").style.display = isDual ? "flex" : "none";
  if (isDual) {
    document.getElementById("tl-text-b").textContent = `B: ${nameB} (${popB.param_count} парам.)`;
  }
  document.getElementById("tl-row-h").style.display = data.mode === "human" ? "flex" : "none";

  // HUD labels & values
  document.getElementById("hud-gen").textContent = popA.generation;
  document.getElementById("hud-alive").textContent = isDual
    ? `A:${popA.alive_count} · B:${popB.alive_count}`
    : `${popA.alive_count}/${popA.population_size}`;
  document.getElementById("hud-label-a").textContent = `A · ${nameA.toUpperCase()}`;
  document.getElementById("hud-progress-a").textContent = `${popA.leader_lap_pct}%`;

  document.getElementById("hud-b-wrap").style.display = isDual ? "flex" : "none";
  document.getElementById("btn-follow-a").textContent = `Лидер A (${nameA})`;
  document.getElementById("btn-follow-b").style.display = isDual ? "inline-block" : "none";
  document.getElementById("kpi-grid-b").style.display = isDual ? "grid" : "none";
  document.getElementById("kpi-title-a").textContent = `A · ${nameA} (Best)`;
  if (isDual) {
    document.getElementById("hud-label-b").textContent = `B · ${nameB.toUpperCase()}`;
    document.getElementById("hud-progress-b").textContent = `${popB.leader_lap_pct}%`;
    document.getElementById("btn-follow-b").textContent = `Лидер B (${nameB})`;
    document.getElementById("kpi-title-b").textContent = `B · ${nameB} (Best)`;
  }

  const bestLap = popA.best_lap_sec;
  document.getElementById("hud-best-lap").textContent = bestLap ? `${bestLap.toFixed(2)}s` : "—";
  document.getElementById("hud-conv").textContent = popA.convergence_gen ? `G#${popA.convergence_gen}` : "—";

  const shockWrap = document.getElementById("hud-shock-wrap");
  if (popA.mut_scale > 1.1) {
    shockWrap.style.display = "flex";
    document.getElementById("hud-mut").textContent = `⚡ ${popA.mut_scale}x`;
  } else {
    shockWrap.style.display = "none";
  }

  // Human HUD
  const humanHudEl = document.getElementById("human-hud");
  if (data.human_hud) {
    humanHudEl.style.display = "flex";
    document.getElementById("hh-speed").innerHTML = `${data.human_hud.speed} <small>km/h</small>`;
    document.getElementById("hh-drift").textContent = `${data.human_hud.drift}%${data.human_hud.on_ice ? " ❄️" : ""}`;
    document.getElementById("hh-time").textContent = `${data.human_hud.current_sec.toFixed(2)}s`;
    document.getElementById("hh-best").textContent = data.human_hud.best_lap_sec ? `${data.human_hud.best_lap_sec.toFixed(2)}s` : "—";
    document.getElementById("hh-ai-best").textContent = data.human_hud.ai_best_sec ? `${data.human_hud.ai_best_sec.toFixed(2)}s` : "—";
  } else {
    humanHudEl.style.display = "none";
  }

  // KPIs
  if (popA.latest_stats) {
    const s = popA.latest_stats;
    document.getElementById("kpi-best-a").textContent = s.best_fitness.toFixed(0);
    document.getElementById("kpi-mean-a").textContent = `${s.mean_fitness.toFixed(0)} ± ${s.std_fitness.toFixed(0)}`;
    document.getElementById("kpi-surv-a").textContent = `${s.survival_rate}% · ${s.species_count} sp`;
  }
  if (isDual && popB.latest_stats) {
    const s = popB.latest_stats;
    document.getElementById("kpi-best-b").textContent = s.best_fitness.toFixed(0);
    document.getElementById("kpi-mean-b").textContent = `${s.mean_fitness.toFixed(0)} ± ${s.std_fitness.toFixed(0)}`;
    document.getElementById("kpi-surv-b").textContent = `${s.survival_rate}% · ${s.species_count} sp`;
  }

  // Update Charts with clear architecture names
  const histA = popA.history || [];
  const histB = isDual ? (popB.history || []) : [];
  if (fitnessChart && diversityChart) {
    fitnessChart.data.datasets[0].label = `A: ${nameA} (Best)`;
    fitnessChart.data.datasets[1].label = `A: ${nameA} (Mean)`;
    if (isDual) {
      fitnessChart.data.datasets[2].label = `B: ${nameB} (Best)`;
      fitnessChart.data.datasets[3].label = `B: ${nameB} (Mean)`;
    }
    diversityChart.data.datasets[0].label = `Diversity A (${nameA})`;
    diversityChart.data.datasets[1].label = `Оцелели A (%)`;
    if (isDual) {
      diversityChart.data.datasets[2].label = `Diversity B (${nameB})`;
    }

    if (histA.length > 0) {
      fitnessChart.data.labels = histA.map((h) => `G${h.generation}`);
      fitnessChart.data.datasets[0].data = histA.map((h) => h.best_fitness);
      fitnessChart.data.datasets[1].data = histA.map((h) => h.mean_fitness);
      fitnessChart.data.datasets[2].hidden = !isDual;
      fitnessChart.data.datasets[3].hidden = !isDual;
      if (isDual) {
        fitnessChart.data.datasets[2].data = histB.map((h) => h.best_fitness);
        fitnessChart.data.datasets[3].data = histB.map((h) => h.mean_fitness);
      }
      fitnessChart.update();

      diversityChart.data.labels = histA.map((h) => `G${h.generation}`);
      diversityChart.data.datasets[0].data = histA.map((h) => h.diversity);
      diversityChart.data.datasets[1].data = histA.map((h) => h.survival_rate);
      diversityChart.data.datasets[2].hidden = !isDual;
      if (isDual) {
        diversityChart.data.datasets[2].data = histB.map((h) => h.diversity);
      }
      diversityChart.update();
    }
  }

  // Generalization Test Result
  if (data.generalization) {
    renderGeneralizationResult(data.generalization);
  }

  // Live Event Log feed
  if (data.recent_logs && data.recent_logs.length > 0) {
    const logBox = document.getElementById("live-log-box");
    if (logBox) {
      logBox.innerHTML = data.recent_logs
        .slice()
        .reverse()
        .map((e) => `<div class="log-line"><span class="log-time">${e.time}</span><span class="log-cat ${e.category}">[${e.category}]</span><span>${e.message}</span></div>`)
        .join("");
    }
  }
}

function renderGeneralizationResult(g) {
  const box = document.getElementById("gen-test-output");
  const blocks = [];
  for (const [label, obj, cls] of [
    ["Популация A", g.pop_a, "cyan"],
    ["Популация B", g.pop_b, "magenta"],
  ]) {
    if (!obj) continue;
    const rows = obj.details
      .map((d) => `<li>${d.track}: <strong>${d.clean_pct}%</strong> чисто / <strong>${d.noisy_pct}%</strong> шум${d.clean_sec ? ` (${d.clean_sec}s)` : ""}</li>`)
      .join("");
    blocks.push(`
      <div style="margin-bottom:6px">
        <strong class="${cls}">${label} (${obj.arch}, ${obj.params} парам.)</strong> —
        Средно: <strong>${obj.avg_clean_pct}%</strong> чисто · <strong>${obj.avg_noisy_pct}%</strong> при ${Math.round(g.noise * 100)}% шум
        <ul style="margin:3px 0 0 16px;color:#94a3b8">${rows}</ul>
      </div>
    `);
  }
  box.innerHTML = blocks.join("") || "Няма резултати.";
}

// ============================================================================
// 2D Track Canvas Renderer
// ============================================================================
function renderTrack(data) {
  tCtx.clearRect(0, 0, trackCanvas.width, trackCanvas.height);

  // Subtle dark engineering grid
  tCtx.strokeStyle = "rgba(30, 41, 59, 0.35)";
  tCtx.lineWidth = 1;
  for (let x = 0; x < trackCanvas.width; x += 40) {
    tCtx.beginPath(); tCtx.moveTo(x, 0); tCtx.lineTo(x, trackCanvas.height); tCtx.stroke();
  }
  for (let y = 0; y < trackCanvas.height; y += 40) {
    tCtx.beginPath(); tCtx.moveTo(0, y); tCtx.lineTo(trackCanvas.width, y); tCtx.stroke();
  }

  if (trackData) {
    // Asphalt fill
    tCtx.beginPath();
    trackData.outer.forEach(([x, y], i) => (i === 0 ? tCtx.moveTo(x, y) : tCtx.lineTo(x, y)));
    tCtx.closePath();
    trackData.inner.slice().reverse().forEach(([x, y], i) => (i === 0 ? tCtx.moveTo(x, y) : tCtx.lineTo(x, y)));
    tCtx.closePath();
    tCtx.fillStyle = "#111827";
    tCtx.fill("evenodd");

    // Ice / wet slippery zones
    for (const iz of trackData.ice_zones || []) {
      const grad = tCtx.createRadialGradient(iz.x, iz.y, 4, iz.x, iz.y, iz.radius);
      grad.addColorStop(0, "rgba(56, 189, 248, 0.42)");
      grad.addColorStop(0.75, "rgba(125, 211, 252, 0.22)");
      grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
      tCtx.beginPath();
      tCtx.arc(iz.x, iz.y, iz.radius, 0, Math.PI * 2);
      tCtx.fillStyle = grad;
      tCtx.fill();
      tCtx.strokeStyle = "rgba(186, 230, 253, 0.55)";
      tCtx.lineWidth = 1.2;
      tCtx.setLineDash([4, 4]);
      tCtx.stroke();
      tCtx.setLineDash([]);
    }

    // Centerline dashed markings
    tCtx.beginPath();
    trackData.center.forEach(([x, y], i) => (i === 0 ? tCtx.moveTo(x, y) : tCtx.lineTo(x, y)));
    tCtx.closePath();
    tCtx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    tCtx.setLineDash([7, 9]);
    tCtx.lineWidth = 1.4;
    tCtx.stroke();
    tCtx.setLineDash([]);

    // Skid marks (drift tracks)
    if (document.getElementById("chk-skids").checked && data.skids) {
      tCtx.strokeStyle = "rgba(2, 6, 23, 0.65)";
      tCtx.lineWidth = 2.4;
      tCtx.beginPath();
      for (const [x1, y1, x2, y2] of data.skids) {
        tCtx.moveTo(x1, y1);
        tCtx.lineTo(x2, y2);
      }
      tCtx.stroke();
    }

    // Crash Heatmap
    if (document.getElementById("chk-heatmap").checked && data.crash_points) {
      for (const [cx, cy] of data.crash_points) {
        const g = tCtx.createRadialGradient(cx, cy, 1, cx, cy, 15);
        g.addColorStop(0, "rgba(244, 63, 94, 0.28)");
        g.addColorStop(1, "rgba(244, 63, 94, 0.0)");
        tCtx.fillStyle = g;
        tCtx.beginPath();
        tCtx.arc(cx, cy, 15, 0, Math.PI * 2);
        tCtx.fill();
      }
    }

    // Champion Speed-Colored Racing Line
    if (document.getElementById("chk-racing-line").checked && data.pop_a.racing_line.length > 2) {
      const rl = data.pop_a.racing_line;
      tCtx.lineWidth = 2.5;
      for (let i = 1; i < rl.length; i++) {
        const [x0, y0] = rl[i - 1];
        const [x1, y1, , spd, brk] = rl[i];
        if (Math.hypot(x1 - x0, y1 - y0) > 45) continue;
        const t = Math.min(1, spd / 6.0);
        tCtx.strokeStyle = brk > 0.45
          ? "rgba(244, 63, 94, 0.72)"
          : `rgba(${Math.round(245 * (1 - t))}, ${Math.round(158 + 87 * t)}, ${Math.round(40 + 172 * t)}, 0.65)`;
        tCtx.beginPath();
        tCtx.moveTo(x0, y0);
        tCtx.lineTo(x1, y1);
        tCtx.stroke();
      }
    }

    // F1 Apex Kerbs
    const nPts = trackData.outer.length;
    for (const curb of trackData.curbs || []) {
      const arr = curb.side === "inner" ? trackData.inner : trackData.outer;
      const p0 = arr[curb.idx % nPts];
      const p1 = arr[(curb.idx + 1) % nPts];
      tCtx.strokeStyle = curb.idx % 2 === 0 ? "#ef4444" : "#f8fafc";
      tCtx.lineWidth = 4.5;
      tCtx.beginPath();
      tCtx.moveTo(p0[0], p0[1]);
      tCtx.lineTo(p1[0], p1[1]);
      tCtx.stroke();
    }

    // Track Walls
    [trackData.outer, trackData.inner].forEach((wall) => {
      tCtx.beginPath();
      wall.forEach(([x, y], i) => (i === 0 ? tCtx.moveTo(x, y) : tCtx.lineTo(x, y)));
      tCtx.closePath();
      tCtx.strokeStyle = "#38bdf8";
      tCtx.lineWidth = 2.2;
      tCtx.stroke();
    });

    // Checkered Start-Finish Line
    const o0 = trackData.outer[0];
    const i0 = trackData.inner[0];
    tCtx.strokeStyle = "#f8fafc";
    tCtx.lineWidth = 4;
    tCtx.beginPath(); tCtx.moveTo(o0[0], o0[1]); tCtx.lineTo(i0[0], i0[1]); tCtx.stroke();
    tCtx.strokeStyle = "#0f172a";
    tCtx.setLineDash([5, 5]);
    tCtx.lineWidth = 4;
    tCtx.beginPath(); tCtx.moveTo(o0[0], o0[1]); tCtx.lineTo(i0[0], i0[1]); tCtx.stroke();
    tCtx.setLineDash([]);

    // Obstacles / Traffic Cones
    for (const obs of trackData.obstacles || []) {
      tCtx.beginPath();
      tCtx.arc(obs.x, obs.y, obs.radius, 0, Math.PI * 2);
      tCtx.fillStyle = "#f97316";
      tCtx.fill();
      tCtx.strokeStyle = "#fff7ed";
      tCtx.lineWidth = 2;
      tCtx.stroke();
      tCtx.beginPath();
      tCtx.arc(obs.x, obs.y, obs.radius * 0.4, 0, Math.PI * 2);
      tCtx.fillStyle = "#ffffff";
      tCtx.fill();
    }
  }

  // Moving Traffic Cars
  for (const tc of data.traffic || []) {
    tCtx.save();
    tCtx.translate(tc.x, tc.y);
    tCtx.rotate(tc.angle);
    tCtx.fillStyle = "#475569";
    tCtx.strokeStyle = "#f59e0b";
    tCtx.lineWidth = 1.5;
    tCtx.beginPath();
    tCtx.roundRect(-12, -6.5, 24, 13, 3);
    tCtx.fill();
    tCtx.stroke();
    // Roof hazard stripe
    tCtx.fillStyle = "#f59e0b";
    tCtx.fillRect(-3, -4, 6, 8);
    tCtx.restore();
  }

  // Ghost Replay Car
  if (document.getElementById("chk-ghost").checked && data.ghost) {
    tCtx.save();
    tCtx.translate(data.ghost.x, data.ghost.y);
    tCtx.rotate(data.ghost.angle);
    tCtx.fillStyle = "rgba(255, 255, 255, 0.22)";
    tCtx.strokeStyle = "rgba(255, 255, 255, 0.65)";
    tCtx.setLineDash([3, 2]);
    tCtx.lineWidth = 1.2;
    tCtx.beginPath();
    tCtx.roundRect(-10, -5.5, 20, 11, 3);
    tCtx.fill();
    tCtx.stroke();
    tCtx.restore();
  }

  // Draw Cars (non-special first, then leaders/inspected/human on top)
  const specials = [];
  for (const car of data.cars) {
    if (car.is_leader || car.is_inspected || car.is_human) {
      specials.push(car);
    } else {
      drawCar(car);
    }
  }

  const showRays = document.getElementById("chk-rays").checked;
  for (const car of specials) {
    if (showRays && car.rays && car.rays.length > 0 && (car.is_inspected || (car.is_leader && car.alive))) {
      for (const [rx, ry, hitType] of car.rays) {
        const isObs = hitType === 2;
        tCtx.beginPath();
        tCtx.moveTo(car.x, car.y);
        tCtx.lineTo(rx, ry);
        tCtx.strokeStyle = isObs
          ? "rgba(249, 115, 22, 0.72)"
          : car.pop === "B"
            ? "rgba(232, 121, 249, 0.35)"
            : "rgba(0, 245, 212, 0.38)";
        tCtx.lineWidth = isObs ? 1.8 : 1.2;
        tCtx.stroke();

        tCtx.beginPath();
        tCtx.arc(rx, ry, isObs ? 3.5 : 2.4, 0, Math.PI * 2);
        tCtx.fillStyle = isObs ? "#f97316" : "#f43f5e";
        tCtx.fill();
      }
    }
    drawCar(car);
  }

  // Custom track drawing preview
  if (drawingTrack && customPoints.length > 1) {
    tCtx.beginPath();
    customPoints.forEach(([x, y], i) => (i === 0 ? tCtx.moveTo(x, y) : tCtx.lineTo(x, y)));
    tCtx.strokeStyle = "#00f5d4";
    tCtx.lineWidth = 4;
    tCtx.setLineDash([8, 6]);
    tCtx.stroke();
    tCtx.setLineDash([]);
  }
}

function drawCar(car) {
  tCtx.save();
  tCtx.translate(car.x, car.y);
  tCtx.rotate(car.angle);

  let bodyColor = "rgba(148, 163, 184, 0.30)";
  let glow = null;
  if (car.is_human) {
    bodyColor = "#fbbf24";
    glow = "#fbbf24";
  } else if (car.is_leader || car.is_inspected) {
    bodyColor = car.pop === "B" ? "#e879f9" : "#00f5d4";
    glow = bodyColor;
  } else if (car.alive) {
    bodyColor = car.pop === "B" ? "rgba(232, 121, 249, 0.36)" : "rgba(56, 189, 248, 0.32)";
  } else {
    bodyColor = "rgba(244, 63, 94, 0.14)";
  }

  if (glow) {
    tCtx.shadowColor = glow;
    tCtx.shadowBlur = 12;
  }

  tCtx.fillStyle = bodyColor;
  tCtx.beginPath();
  tCtx.roundRect(-10, -5.5, 20, 11, 3);
  tCtx.fill();

  // Highlight ring on inspected car
  if (car.is_inspected && !car.is_human) {
    tCtx.shadowBlur = 0;
    tCtx.strokeStyle = "#ffffff";
    tCtx.lineWidth = 1.4;
    tCtx.stroke();
  }

  // Headlights & brake lights on active special cars
  if (car.alive && (car.is_leader || car.is_inspected || car.is_human)) {
    tCtx.shadowBlur = 0;
    tCtx.fillStyle = "#fef9c3";
    tCtx.fillRect(8.5, -4, 2, 2.2);
    tCtx.fillRect(8.5, 1.8, 2, 2.2);
    if (car.brake > 0.45) {
      tCtx.fillStyle = "#ff1e42";
      tCtx.fillRect(-10.5, -4.5, 2.2, 3);
      tCtx.fillRect(-10.5, 1.5, 2.2, 3);
    }
  }

  tCtx.restore();

  // Crisp micro-tag above leader or human car for instant identification
  if (car.alive && (car.is_leader || car.is_human)) {
    tCtx.save();
    tCtx.font = "bold 9.5px ui-monospace, monospace";
    tCtx.textAlign = "center";
    const tag = car.is_human ? "ТИ" : car.pop;
    tCtx.fillStyle = car.is_human ? "#fbbf24" : (car.pop === "B" ? "#e879f9" : "#00f5d4");
    tCtx.fillText(tag, car.x, car.y - 11);
    tCtx.restore();
  }
}

// ============================================================================
// Live Brain Visualizer (MLP / Deep MLP / Elman RNN / NEAT Topology)
// ============================================================================
function renderBrain(brain, meta) {
  if (!brain) return;

  // Update telemetry strip
  if (meta) {
    const titleEl = document.getElementById("brain-title");
    titleEl.textContent = `Мозък: ${meta.id}${meta.on_ice ? " ❄️" : ""}`;
    const typeLabel = brain.type === "neat"
      ? `NEAT · Sp#${meta.species_id} · ${brain.hidden_count} hid · ${brain.param_count} парам.`
      : `${brain.type.toUpperCase()} (${brain.layers.join("-")}) · ${brain.param_count} парам.`;
    document.getElementById("brain-badge").textContent = typeLabel;

    document.getElementById("tel-steer").textContent = meta.steering.toFixed(2);
    const steerBar = document.getElementById("bar-steer");
    const steerPct = Math.abs(meta.steering) * 50;
    steerBar.style.left = meta.steering >= 0 ? "50%" : `${50 - steerPct}%`;
    steerBar.style.width = `${steerPct}%`;

    const tPct = Math.round(meta.throttle * 100);
    const bPct = Math.round(meta.brake * 100);
    const dPct = Math.round(meta.drift * 100);
    document.getElementById("tel-throt").textContent = `${tPct}%`;
    document.getElementById("bar-throt").style.width = `${tPct}%`;
    document.getElementById("tel-brake").textContent = `${bPct}%`;
    document.getElementById("bar-brake").style.width = `${bPct}%`;
    document.getElementById("tel-drift").textContent = `${dPct}%`;
    document.getElementById("bar-drift").style.width = `${dPct}%`;
  }

  bCtx.clearRect(0, 0, brainCanvas.width, brainCanvas.height);

  if (brain.type === "neat") {
    renderNEATBrain(brain);
  } else {
    renderMLPBrain(brain);
  }

  if (brain.weight_hist) {
    renderWeightHistogram(brain.weight_hist);
  }
}

function renderMLPBrain(brain) {
  const layers = brain.layers;
  const numLayers = layers.length;
  const padX = 72;
  const usableW = brainCanvas.width - padX * 2;
  const coords = [];

  for (let l = 0; l < numLayers; l++) {
    const x = padX + (l / Math.max(1, numLayers - 1)) * usableW;
    const count = layers[l];
    const padY = 18;
    const usableH = brainCanvas.height - padY * 2;
    const layerCoords = [];
    for (let i = 0; i < count; i++) {
      const y = count === 1 ? brainCanvas.height / 2 : padY + (i / (count - 1)) * usableH;
      layerCoords.push({ x, y });
    }
    coords.push(layerCoords);
  }

  // Draw feedforward synapses
  for (let l = 0; l < brain.weights.length; l++) {
    const W = brain.weights[l];
    for (let i = 0; i < W.length; i++) {
      for (let j = 0; j < W[i].length; j++) {
        drawSynapse(coords[l][i], coords[l + 1][j], W[i][j]);
      }
    }
  }

  // Draw Elman RNN recurrent self/cross loops on hidden layer 1
  if (brain.recurrent && brain.w_rec && coords.length > 1) {
    const hNodes = coords[1];
    for (let i = 0; i < hNodes.length; i++) {
      const wSelf = brain.w_rec[i][i];
      const n = hNodes[i];
      bCtx.beginPath();
      bCtx.arc(n.x + 11, n.y - 6, 8, -Math.PI * 0.8, Math.PI * 0.7);
      bCtx.strokeStyle = `rgba(167, 139, 250, ${0.35 + Math.min(0.65, Math.abs(wSelf) * 0.6)})`;
      bCtx.lineWidth = 1.3;
      bCtx.stroke();
    }
  }

  // Draw neurons
  for (let l = 0; l < numLayers; l++) {
    const acts = brain.activations[l] || [];
    const count = layers[l];
    const radius = count > 14 ? 4.5 : count > 9 ? 6.5 : 8.5;
    coords[l].forEach((pos, idx) => {
      let label = null;
      let align = null;
      if (l === 0) { label = (brain.input_labels || [])[idx]; align = "left"; }
      if (l === numLayers - 1) { label = (brain.output_labels || [])[idx]; align = "right"; }
      drawNeuron(pos, acts[idx] || 0, label, align, radius);
    });
  }
}

function renderNEATBrain(brain) {
  const padX = 72;
  const usableW = brainCanvas.width - padX * 2;
  const padY = 18;
  const usableH = brainCanvas.height - padY * 2;

  // Group nodes by quantized layer depth
  const byLayer = new Map();
  for (const n of brain.nodes) {
    const key = n.type === "input" ? 0 : n.type === "output" ? 1 : Math.round(n.layer * 100) / 100;
    if (!byLayer.has(key)) byLayer.set(key, []);
    byLayer.get(key).push(n);
  }

  const posMap = new Map();
  for (const [layerVal, list] of byLayer.entries()) {
    const x = padX + layerVal * usableW;
    list.forEach((n, idx) => {
      const y = list.length === 1 ? brainCanvas.height / 2 : padY + (idx / (list.length - 1)) * usableH;
      posMap.set(n.id, { x, y, node: n });
    });
  }

  // Draw enabled NEAT connections
  for (const e of brain.edges) {
    const p1 = posMap.get(e.in);
    const p2 = posMap.get(e.out);
    if (p1 && p2) {
      drawSynapse(p1, p2, e.weight);
    }
  }

  // Draw NEAT nodes
  let inIdx = 0;
  let outIdx = 0;
  for (const n of brain.nodes) {
    const p = posMap.get(n.id);
    if (!p) continue;
    let label = null;
    let align = null;
    if (n.type === "input") { label = (brain.input_labels || [])[inIdx++]; align = "left"; }
    if (n.type === "output") { label = (brain.output_labels || [])[outIdx++]; align = "right"; }
    const radius = n.type === "hidden" ? 7.5 : 8.5;
    drawNeuron(p, n.activation, label, align, radius, n.type === "hidden");
  }
}

function drawSynapse(p1, p2, weight) {
  const absW = Math.min(1.6, Math.abs(weight));
  bCtx.beginPath();
  bCtx.moveTo(p1.x, p1.y);
  bCtx.lineTo(p2.x, p2.y);
  bCtx.strokeStyle = weight >= 0
    ? `rgba(16, 185, 129, ${0.12 + absW * 0.42})`
    : `rgba(244, 63, 94, ${0.12 + absW * 0.42})`;
  bCtx.lineWidth = 0.5 + absW * 1.25;
  bCtx.stroke();
}

function drawNeuron(pos, activation, label, align, radius = 8, isEvolvedHidden = false) {
  const intensity = Math.min(1, Math.abs(activation));
  bCtx.beginPath();
  bCtx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
  bCtx.fillStyle = activation >= 0
    ? `rgba(0, 245, 212, ${0.18 + intensity * 0.82})`
    : `rgba(245, 158, 11, ${0.18 + intensity * 0.82})`;
  bCtx.fill();
  bCtx.strokeStyle = isEvolvedHidden ? "#e879f9" : "#cbd5e1";
  bCtx.lineWidth = isEvolvedHidden ? 1.6 : 1.1;
  bCtx.stroke();

  if (label) {
    bCtx.fillStyle = "#94a3b8";
    bCtx.font = "10.5px Inter, sans-serif";
    bCtx.textAlign = align === "left" ? "right" : "left";
    const offset = align === "left" ? -12 : 12;
    bCtx.fillText(label, pos.x + offset, pos.y + 3.5);
  }
}

function renderWeightHistogram(hist) {
  document.getElementById("weight-stats-tag").textContent = `μ=${hist.mean.toFixed(2)} · σ=${hist.std.toFixed(2)}`;
  hCtx.clearRect(0, 0, histCanvas.width, histCanvas.height);
  const counts = hist.counts || [];
  const maxC = Math.max(1, ...counts);
  const w = histCanvas.width / Math.max(1, counts.length);
  counts.forEach((c, i) => {
    const h = (c / maxC) * (histCanvas.height - 16);
    const isPos = i >= counts.length / 2;
    hCtx.fillStyle = isPos ? "rgba(16, 185, 129, 0.72)" : "rgba(244, 63, 94, 0.72)";
    hCtx.fillRect(i * w + 3, histCanvas.height - 12 - h, w - 6, h);
  });
  hCtx.fillStyle = "#64748b";
  hCtx.font = "9.5px ui-monospace, monospace";
  hCtx.fillText("-3.0", 4, histCanvas.height - 2);
  hCtx.fillText("0.0", histCanvas.width / 2 - 10, histCanvas.height - 2);
  hCtx.fillText("+3.0", histCanvas.width - 28, histCanvas.height - 2);
}

// ============================================================================
// Multi-Seed Batch Scientific Experiment Runner
// ============================================================================
async function startBatchExperiment() {
  const archs = Array.from(document.querySelectorAll(".batch-arch:checked")).map((el) => el.value);
  if (archs.length === 0) {
    showToast("Избери поне 1 архитектура!");
    return;
  }
  const config = {
    archs,
    seeds: Number(document.getElementById("batch-seeds").value),
    generations: Number(document.getElementById("batch-gens").value),
    population_size: Number(document.getElementById("batch-pop").value),
    train_track: document.getElementById("batch-train").value,
    test_track: document.getElementById("batch-test").value,
    sensor_noise: Number(document.getElementById("batch-noise").value),
    physics_mode: document.getElementById("cfg-physics").value,
  };
  const res = await fetch("/api/experiments/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  const data = await res.json();
  if (!data.started) {
    showToast("Вече тече експеримент.");
    return;
  }
  document.getElementById("btn-start-batch").disabled = true;
  document.getElementById("btn-cancel-batch").style.display = "inline-block";
  document.getElementById("btn-batch-csv").style.display = "none";
  pollBatchStatus();
}

async function cancelBatchExperiment() {
  await fetch("/api/experiments/cancel", { method: "POST" });
  showToast("Прекъсване на експеримента...");
}

async function pollBatchStatus() {
  clearTimeout(batchPollTimer);
  const res = await fetch("/api/experiments/status");
  const st = await res.json();

  document.getElementById("batch-progress-fill").style.width = `${st.progress}%`;
  document.getElementById("batch-status-text").textContent =
    `${st.status_text} (${st.completed_runs}/${st.total_runs} · ${st.progress}%)`;

  if (st.running) {
    batchPollTimer = setTimeout(pollBatchStatus, 450);
  } else {
    document.getElementById("btn-start-batch").disabled = false;
    document.getElementById("btn-cancel-batch").style.display = "none";
    if (st.summary && st.summary.length > 0) {
      document.getElementById("btn-batch-csv").style.display = "inline-block";
      renderBatchResults(st);
      showToast("Batch експериментът завърши!");
    }
  }
}

function renderBatchResults(st) {
  document.getElementById("batch-results-area").style.display = "block";
  const tbody = document.querySelector("#batch-table tbody");
  tbody.innerHTML = st.summary
    .map((r) => `
      <tr>
        <td><strong>${r.label}</strong></td>
        <td>${r.avg_params}</td>
        <td>${r.mean_best_fit} ± ${r.ci95_fit}</td>
        <td>${r.convergence_rate_pct}%${r.mean_conv_gen ? ` (G${r.mean_conv_gen})` : ""}</td>
        <td>${r.gen_clean_pct}% / ${r.gen_noisy_pct}%</td>
      </tr>
    `)
    .join("");

  if (batchChart) {
    const palette = ["#00f5d4", "#e879f9", "#f59e0b", "#38bdf8", "#10b981", "#f43f5e"];
    const keys = Object.keys(st.curves);
    const maxLen = Math.max(0, ...keys.map((k) => st.curves[k].mean.length));
    batchChart.data.labels = Array.from({ length: maxLen }, (_, i) => `G${i + 1}`);
    batchChart.data.datasets = keys.map((k, idx) => ({
      label: st.curves[k].label,
      data: st.curves[k].mean,
      borderColor: palette[idx % palette.length],
      borderWidth: 2,
      tension: 0.25,
      pointRadius: 1.5,
    }));
    batchChart.update();
  }
}

// Start WebSocket connection after all constants and charts are ready
connectWS();
