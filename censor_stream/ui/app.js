"use strict";
const $ = (id) => document.getElementById(id);
const data = {
  devices: null,
  session: { phase: "idle", elapsed: 0, detections: 0, latency: null, levels: [] },
  source: "system",
  tab: "live",
  filtered: true,
  example: null,
  busy: false,
  fileBusy: false,
};
const api = () => window.pywebview.api;
function icon(name) {
  return '<svg class="icon" aria-hidden="true"><use href="icons.svg#' + name + '"></use></svg>';
}
function error(id, message) {
  $(id).textContent = message || "";
  $(id).hidden = !message;
}
function selectTab(tab) {
  data.tab = tab;
  for (const item of ["live", "media"]) {
    const active = item === tab;
    $(item).hidden = !active;
    $("nav-" + item).classList.toggle("selected", active);
    if (active) $("nav-" + item).setAttribute("aria-current", "page");
    else $("nav-" + item).removeAttribute("aria-current");
  }
  if (tab === "live") {
    $("player-slot").querySelector("video,audio")?.pause();
    draw();
  }
}
function showHelp(driver) {
  $("dialog-title").textContent = driver ? "Connect desktop audio" : "Using Profanity Sensor";
  $("dialog-copy").innerHTML = driver
    ? "<p>VB-CABLE sends the Windows playback mix through the filter before it reaches your headphones.</p><p>Download the Windows driver, run its installer as administrator, then restart your PC and reopen the filter.</p><p>The microphone and media player work independently of VB-CABLE.</p>"
    : "<p><strong>Live filter</strong> mutes English keywords in desktop or microphone audio. Select a playback device and start the filter. Headphones are best for microphone monitoring.</p><p><strong>Media player</strong> reads ahead in local audio and video files. Select a file and press Play.</p><p>Closing this window stops the live filter and restores its desktop audio route.</p>";
  $("driver").hidden = !driver;
  $("dialog").showModal();
}
function updateControls() {
  const s = data.session,
    d = data.devices;
  const active = s.phase !== "idle";
  const needsDriver = d && data.source === "system" && !d.cable;
  $("sources").disabled = active || data.busy || !d;
  $("device").disabled = active || data.busy || !d?.outputs.length;
  const btn = $("start");
  btn.disabled =
    data.busy ||
    !d ||
    s.phase === "stopping" ||
    (s.phase === "idle" && (!d.outputs.length || (data.source === "mic" && !d.mic)));
  btn.classList.toggle("stop", active);
  const label =
    s.phase === "stopping"
      ? "Stopping…"
      : active
        ? "Stop filter"
        : needsDriver
          ? "Set up desktop audio"
          : "Start filter";
  btn.innerHTML = icon(active ? "square" : needsDriver ? "sliders-horizontal" : "play") + label;
  if (d) {
    const msg = !d.outputs.length
      ? "Connect a playback device and reopen the app."
      : needsDriver
        ? "VB-CABLE is required for desktop audio."
        : data.source === "mic"
          ? d.mic
            ? "Use headphones for microphone monitoring."
            : "Connect a microphone and reopen the app."
          : "Audio from apps using Windows default playback is routed here.";
    $("route-note").innerHTML =
      '<i class="note-dot ' + (needsDriver ? "" : "ready") + '"></i><span>' + msg + "</span>";
  }
  $("phase").innerHTML =
    "<i></i>" +
    ({ idle: "Standby", running: "Filtering", starting: "Starting", stopping: "Stopping" }[s.phase] ||
      "Standby");
  $("phase").classList.toggle("active", s.phase === "running");
  $("count").textContent = String(s.detections);
  $("latency").textContent = s.latency ?? "—";
  const t = s.elapsed,
    minutes = Math.floor(t / 60);
  $("elapsed").textContent = String(minutes).padStart(2, "0") + ":" + String(t % 60).padStart(2, "0");
  const live = s.phase === "running" || s.levels.length > 0;
  $("signal-mode").innerHTML =
    "<i></i>" + (live ? (active ? "Live input" : "Last session") : "Example signal");
  $("signal-legend").textContent = live ? "Input amplitude" : "Signal";
  $("mute-key").hidden = live;
  document.querySelector(".scope-switch").hidden = live;
  $("wave").setAttribute(
    "aria-label",
    live
      ? "Measured input amplitude over the last four seconds"
      : "Example recording shown as " +
          (data.filtered ? "filtered audio with silence over the detected word" : "original input"),
  );
}
function draw() {
  if (data.tab !== "live" || !data.example) return;
  const c = $("wave"),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w || !h) return;
  const scale = window.devicePixelRatio || 1;
  if (c.width !== Math.round(w * scale) || c.height !== Math.round(h * scale)) {
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const ex = data.example,
    levels = data.session.levels;
  const live = data.session.phase === "running" || levels.length > 0;
  const left = 3,
    right = w - 3,
    top = 17,
    bottom = h - 29,
    middle = (top + bottom) / 2,
    width = right - left;
  ctx.strokeStyle = "#314b3d";
  ctx.lineWidth = 0.65;
  ctx.setLineDash([2, 4]);
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = top + ((bottom - top) * i) / 4;
    ctx.moveTo(left, y);
    ctx.lineTo(right, y);
  }
  for (let i = 0; i <= 8; i++) {
    const x = left + (width * i) / 8;
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
  }
  ctx.stroke();
  ctx.setLineDash([]);
  const n = live ? Math.max(40, Math.floor(width / 3.5)) : ex.peaks.length;
  const peaks = live ? Array(n).fill(0) : ex.peaks;
  if (live && levels.length) {
    const origin = levels[levels.length - 1][0] - 4;
    for (const [t, p] of levels) {
      const i = Math.floor(((t - origin) * n) / 4);
      if (i >= 0 && i < n) peaks[i] = Math.max(peaks[i], p);
    }
  }
  const x0 = left + (width * ex.start) / n,
    x1 = left + (width * ex.end) / n;
  if (!live) {
    ctx.fillStyle = "rgba(214,170,104,.105)";
    ctx.fillRect(x0, top, x1 - x0, bottom - top);
    ctx.strokeStyle = "#ab895a";
    ctx.setLineDash([3, 4]);
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.moveTo(x0, top);
    ctx.lineTo(x0, bottom);
    ctx.moveTo(x1, top);
    ctx.lineTo(x1, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const step = width / n,
    amp = (bottom - top) * 0.44;
  ctx.lineCap = "round";
  ctx.lineWidth = Math.max(1, step * 0.57);
  for (let i = 0; i < n; i++) {
    const x = left + (i + 0.5) * step,
      peak = Math.min(1, Math.pow(peaks[i] || 0, 0.65));
    const y = Math.max(0.65, peak * amp);
    const muted = !live && i >= ex.start && i < ex.end;
    ctx.strokeStyle = muted ? (data.filtered ? "#4a513b" : "#e2b87e") : "#bceca2";
    ctx.beginPath();
    ctx.moveTo(x, middle - y);
    ctx.lineTo(x, middle + y);
    ctx.stroke();
    if (muted && data.filtered) {
      ctx.strokeStyle = "#f3c27c";
      ctx.beginPath();
      ctx.moveTo(x, middle - 0.8);
      ctx.lineTo(x, middle + 0.8);
      ctx.stroke();
    }
  }
  if (!live) {
    const label = data.filtered ? "MUTED" : "DETECTED";
    ctx.font = "10px Consolas, monospace";
    const tw = ctx.measureText(label).width;
    const x = (x0 + x1) / 2;
    ctx.fillStyle = "#233428";
    ctx.fillRect(x - tw / 2 - 5, top - 8, tw + 10, 15);
    ctx.fillStyle = "#eac58e";
    ctx.textAlign = "center";
    ctx.fillText(label, x, top + 3);
  }
  ctx.font = "11px Consolas, monospace";
  ctx.fillStyle = "#adbdac";
  for (let i = 0; i <= 4; i++) {
    const t = live ? (i === 4 ? "Now" : String(i - 4) + " s") : ((i * ex.seconds) / 4).toFixed(1) + " s";
    ctx.textAlign = i === 0 ? "left" : i === 4 ? "right" : "center";
    ctx.fillText(t, left + (width * i) / 4, h - 8);
  }
}
function exampleView(filtered) {
  data.filtered = filtered;
  for (const [id, on] of [
    ["raw", !filtered],
    ["filtered", filtered],
  ]) {
    $(id).classList.toggle("chosen", on);
    $(id).setAttribute("aria-pressed", String(on));
  }
  updateControls();
  draw();
}
function loadFile(file) {
  if (!file) return;
  const slot = $("player-slot");
  const old = slot.querySelector("video,audio");
  if (old) {
    old.pause();
    old.removeAttribute("src");
    old.load();
  }
  slot.replaceChildren();
  $("empty-stage").hidden = true;
  $("media-details").hidden = false;
  error("media-error", "");
  const media = document.createElement(file.kind === "video" ? "video" : "audio");
  if (file.kind === "video") media.poster = new URL("poster.jpg", file.url).href;
  media.controls = true;
  media.preload = "none";
  media.setAttribute("aria-label", file.name);
  if (file.kind === "audio") {
    const art = document.createElement("div");
    art.className = "audio-art";
    art.innerHTML = '<span class="file-emblem">' + icon("file-audio") + "</span>";
    slot.append(art);
  }
  for (const [event, label] of [
    ["play", "Preparing playback…"],
    ["waiting", "Preparing playback…"],
    ["playing", "Playing"],
    ["pause", "Paused"],
    ["ended", "Finished"],
  ]) {
    media.addEventListener(event, () => {
      if (slot.contains(media)) $("player-status").textContent = label;
    });
  }
  media.addEventListener("error", () => {
    if (slot.contains(media) && media.getAttribute("src")) {
      error(
        "media-error",
        "Playback could not start. Check that the local model is available and try opening the file again.",
      );
      $("player-status").textContent = "Playback error";
    }
  });
  media.src = file.url;
  slot.append(media);
  $("file-name").textContent = file.name;
  $("player-status").textContent = "Ready to play";
}
async function poll() {
  if (!window.pywebview?.api) return;
  try {
    const previousError = data.session.error;
    data.session = await api().state();
    if (data.session.error && data.session.error !== previousError) error("live-error", data.session.error);
    updateControls();
    draw();
  } finally {
    window.setTimeout(poll, 240);
  }
}
$("nav-live").onclick = () => selectTab("live");
$("nav-media").onclick = () => selectTab("media");
$("raw").onclick = () => exampleView(false);
$("filtered").onclick = () => exampleView(true);
$("help").onclick = () => showHelp(false);
$("dismiss").onclick = $("done").onclick = () => $("dialog").close();
$("driver").onclick = () => api().driver_website();
document.querySelectorAll('input[name="source"]').forEach(
  (el) =>
    (el.onchange = () => {
      data.source = el.value;
      error("live-error", "");
      updateControls();
    }),
);
$("start").onclick = async () => {
  if (data.session.phase === "idle" && data.source === "system" && !data.devices.cable) {
    showHelp(true);
    return;
  }
  data.busy = true;
  error("live-error", "");
  updateControls();
  try {
    if (data.session.phase === "idle") await api().start_filter(data.source, Number($("device").value));
    else await api().stop_filter();
    data.session = await api().state();
  } catch (e) {
    error("live-error", e.message || String(e));
  } finally {
    data.busy = false;
    updateControls();
    draw();
  }
};
$("open-file").onclick = async () => {
  if (data.fileBusy) return;
  data.fileBusy = true;
  $("open-file").disabled = true;
  error("media-error", "");
  try {
    loadFile(await api().choose_media());
  } catch (e) {
    error("media-error", e.message || String(e));
  } finally {
    data.fileBusy = false;
    $("open-file").disabled = false;
  }
};
// Keep dropped files inside the native file picker workflow.
for (const event of ["dragover", "drop"]) document.addEventListener(event, (e) => e.preventDefault());
fetch("example.json")
  .then((r) => r.json())
  .then((ex) => {
    data.example = ex;
    draw();
  });
new ResizeObserver(draw).observe($("scope"));
async function init() {
  try {
    const initial = await api().bootstrap();
    data.devices = initial.devices;
    const dev = $("device");
    dev.replaceChildren();
    for (const o of data.devices.outputs)
      dev.add(new Option(o.name, o.id, false, o.id === data.devices.preferred));
    if (!dev.options.length) dev.add(new Option("No playback device", ""));
    selectTab(initial.tab);
    loadFile(initial.media);
    if (initial.error) error("media-error", initial.error);
    updateControls();
    poll();
  } catch (e) {
    error("live-error", e.message || String(e));
  }
}
if (window.pywebview?.api) init();
else window.addEventListener("pywebviewready", init, { once: true });
