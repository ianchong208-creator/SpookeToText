"use strict";

/* ---------- elements ---------- */

const el = {
  model: document.getElementById("model"),
  language: document.getElementById("language"),
  singlish: document.getElementById("singlish"),
  singlishState: document.getElementById("singlish-state"),
  record: document.getElementById("record"),
  timer: document.getElementById("timer"),
  hint: document.getElementById("hint"),
  wave: document.getElementById("wave"),
  chromeNote: document.getElementById("chrome-note"),
  engine: document.getElementById("engine"),
  file: document.getElementById("file"),
  dropzone: document.getElementById("dropzone"),
  alert: document.getElementById("alert"),
  result: document.getElementById("result"),
  telemetry: document.getElementById("telemetry"),
  summary: document.getElementById("summary"),
  summaryText: document.getElementById("summary-text"),
  summaryActions: document.getElementById("summary-actions"),
  summaryTopics: document.getElementById("summary-topics"),
  summarize: document.getElementById("summarize"),
  qaForm: document.getElementById("qa-form"),
  qaInput: document.getElementById("qa-input"),
  qaAsk: document.getElementById("qa-ask"),
  qaResult: document.getElementById("qa-result"),
  qaText: document.getElementById("qa-text"),
  qaSources: document.getElementById("qa-sources"),
  qaMeta: document.getElementById("qa-meta"),
  qaCount: document.getElementById("qa-count"),
  history: document.getElementById("history"),
  historyCount: document.getElementById("history-count"),
  historyMore: document.getElementById("history-more"),
  search: document.getElementById("search"),
  copy: document.getElementById("copy"),
  download: document.getElementById("download"),
  status: document.getElementById("status"),
  statusText: document.getElementById("status-text"),
};

const DEFAULT_HINT = "press record to start";
const MIME_CANDIDATES = [
  "audio/webm;codecs=opus",
  "audio/webm",
  "audio/ogg;codecs=opus",
  "audio/mp4",
];

const BARS = 56;
const WAVE_COLORS = { idle: "#2b2b31", active: "#f2f2f3", rec: "#ff453a", busy: "#5c5c66" };

// Survives reloads on this origin (127.0.0.1 and localhost keep separate stores).
const STORE = {
  model: "stt.model",
  language: "stt.language",
  singlish: "stt.singlish",
};

const HISTORY_PAGE = 20;

let recorder = null;
let chunks = [];
let stream = null;
let audioCtx = null;
let analyser = null;
let levelBuffer = null;
let rafId = 0;
let timerId = 0;
let startedAt = 0;
let busy = false;
let recording = false;
let lastText = "";
let currentId = null;
let historyOffset = 0;
let historyTotal = 0;
let searchQuery = "";
let searchTimer = 0;
let qaBusy = false;
let indexInfo = null;

/* ---------- waveform ---------- */

const waveCtx = el.wave.getContext("2d");
const levels = new Float32Array(BARS);
let waveWidth = 0;
let waveHeight = 0;
let shiftAcc = 0;
let lastFrame = 0;
let smoothed = 0;

function sizeWave() {
  const dpr = window.devicePixelRatio || 1;
  const rect = el.wave.getBoundingClientRect();
  waveWidth = rect.width;
  waveHeight = rect.height;
  el.wave.width = Math.max(1, Math.round(rect.width * dpr));
  el.wave.height = Math.max(1, Math.round(rect.height * dpr));
  waveCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function sampleLevel() {
  if (!analyser || !levelBuffer) return 0;
  analyser.getByteTimeDomainData(levelBuffer);
  let sum = 0;
  for (let i = 0; i < levelBuffer.length; i += 1) {
    const v = (levelBuffer[i] - 128) / 128;
    sum += v * v;
  }
  return Math.min(1, Math.sqrt(sum / levelBuffer.length) * 5.5);
}

function drawWave(now) {
  const w = waveWidth;
  const h = waveHeight;
  if (!w || !h) return;

  waveCtx.clearRect(0, 0, w, h);

  const gap = 3;
  const barW = Math.max(1.5, (w - gap * (BARS - 1)) / BARS);
  const mid = h / 2;
  const color = recording ? WAVE_COLORS.rec : busy ? WAVE_COLORS.busy : WAVE_COLORS.active;

  for (let i = 0; i < BARS; i += 1) {
    const level = levels[i];
    // idle ticks stay visible as a baseline ruler
    const barH = level > 0.01 ? Math.max(2, level * (h - 6)) : 2;
    const x = i * (barW + gap);
    const y = mid - barH / 2;

    waveCtx.fillStyle = level > 0.01 ? color : WAVE_COLORS.idle;
    waveCtx.globalAlpha = level > 0.01 ? 0.55 + level * 0.45 : 1;
    waveCtx.beginPath();
    waveCtx.roundRect
      ? waveCtx.roundRect(x, y, barW, barH, Math.min(1.5, barW / 2))
      : waveCtx.rect(x, y, barW, barH);
    waveCtx.fill();
  }
  waveCtx.globalAlpha = 1;
  void now;
}

function frame(now) {
  const dt = lastFrame ? Math.min(120, now - lastFrame) : 16;
  lastFrame = now;
  shiftAcc += dt;

  let target = 0;
  if (recording) target = sampleLevel();
  else if (busy) target = 0.1 + 0.06 * Math.sin(now / 240);

  smoothed += (target - smoothed) * 0.3;

  if (shiftAcc >= 42) {
    shiftAcc = 0;
    levels.copyWithin(0, 1);
    levels[BARS - 1] = smoothed;
  }

  drawWave(now);
  rafId = requestAnimationFrame(frame);
}

function startWave() {
  if (rafId) return;
  rafId = requestAnimationFrame(frame);
}

/* ---------- helpers ---------- */

function loadSetting(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null; // storage disabled (private mode, blocked cookies)
  }
}

function saveSetting(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    /* nothing we can do; the page still works for this session */
  }
}

function hasOption(select, value) {
  return Array.from(select.options).some((option) => option.value === value);
}

function showAlert(message) {
  el.alert.textContent = message;
  el.alert.hidden = false;
}

function hideAlert() {
  el.alert.hidden = true;
  el.alert.textContent = "";
}

function setHint(text) {
  el.hint.textContent = text;
}

function formatTime(ms) {
  const total = Math.floor(ms / 1000);
  const mins = String(Math.floor(total / 60)).padStart(2, "0");
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function formatStamp(seconds) {
  const total = Math.max(0, seconds);
  const mins = String(Math.floor(total / 60)).padStart(2, "0");
  const secs = (total % 60).toFixed(1).padStart(4, "0");
  return `${mins}:${secs}`;
}

function formatClock(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const mins = Math.floor(total / 60);
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

function pickMime() {
  if (typeof MediaRecorder === "undefined") return "";
  for (const type of MIME_CANDIDATES) {
    if (MediaRecorder.isTypeSupported(type)) return type;
  }
  return "";
}

function extensionFor(mime) {
  if (/ogg/.test(mime)) return "ogg";
  if (/mp4|m4a|aac/.test(mime)) return "m4a";
  if (/wav/.test(mime)) return "wav";
  return "webm";
}

async function flashButton(button, text) {
  const original = button.textContent;
  button.textContent = text;
  setTimeout(() => {
    button.textContent = original;
  }, 1200);
}

/* ---------- server status ---------- */

async function checkServer() {
  try {
    const res = await fetch("/api/info", { cache: "no-store" });
    if (!res.ok) throw new Error();
    const data = await res.json();
    const onGpu = data.device === "cuda";
    const backend = `${data.device} · ${data.compute_type}`;

    el.statusText.textContent = backend;
    el.status.className = `status ${onGpu ? "ok" : "warn"}`;
    el.engine.textContent = backend;
    el.chromeNote.textContent = onGpu ? "local · gpu ready" : "local · cpu";
    setIndexStatus(data.index);

    if (onGpu) {
      el.status.title = "";
    } else {
      const why = data.device_override === "cpu"
        ? "GPU disabled via STT_DEVICE=cpu"
        : data.cuda_error
          ? `GPU unavailable — ${data.cuda_error}`
          : "No CUDA device detected, transcribing on the CPU";
      el.status.title = why;
      console.warn(`[spooketotext] ${why}`);
    }
  } catch {
    el.statusText.textContent = "offline";
    el.status.className = "status err";
    el.engine.textContent = "—";
    el.chromeNote.textContent = "local · server offline";
    showAlert("Can't reach the backend. Start it with: uvicorn main:app --reload");
  }
}

/* ---------- recording ---------- */

function setRecordingUI(on) {
  recording = on;
  el.record.classList.toggle("recording", on);
  el.record.title = on ? "Stop recording" : "Start recording";
  el.record.setAttribute("aria-label", on ? "Stop recording" : "Start recording");
  setHint(on ? "recording — press to stop" : DEFAULT_HINT);
  if (!on) el.timer.textContent = "00:00";
}

function tickTimer() {
  el.timer.textContent = formatTime(Date.now() - startedAt);
}

function teardownAudio() {
  clearInterval(timerId);
  timerId = 0;
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
  if (audioCtx) {
    audioCtx.close().catch(() => {});
    audioCtx = null;
  }
  analyser = null;
  levelBuffer = null;
}

async function startRecording() {
  if (busy) return;
  hideAlert();

  if (!window.isSecureContext) {
    showAlert("Microphone access needs a secure context. Open the app via http://127.0.0.1 or http://localhost.");
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true },
    });
  } catch (err) {
    if (err && (err.name === "NotAllowedError" || err.name === "SecurityError")) {
      showAlert("Microphone permission was denied. Allow mic access in your browser and try again.");
    } else if (err && err.name === "NotFoundError") {
      showAlert("No microphone was found. Connect one and try again.");
    } else {
      showAlert(`Could not start the microphone: ${err.message || err}`);
    }
    return;
  }

  clearAnswer();
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(stream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  levelBuffer = new Uint8Array(analyser.fftSize);
  source.connect(analyser);

  const mime = pickMime();
  recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
  chunks = [];

  recorder.ondataavailable = (event) => {
    if (event.data && event.data.size > 0) chunks.push(event.data);
  };

  recorder.onstop = () => {
    const type = recorder.mimeType || mime || "audio/webm";
    const blob = new Blob(chunks, { type });
    chunks = [];
    teardownAudio();
    setRecordingUI(false);
    if (blob.size === 0) {
      showAlert("No audio was captured. Check your microphone and try again.");
      return;
    }
    transcribeBlob(blob, `recording.${extensionFor(type)}`);
  };

  recorder.start(250);
  startedAt = Date.now();
  setRecordingUI(true);
  timerId = setInterval(tickTimer, 250);
}

function stopRecording() {
  if (recorder && recorder.state !== "inactive") {
    recorder.stop();
  }
}

/* ---------- transcription ---------- */

function setBusy(on) {
  busy = on;
  el.record.disabled = on;
  if (on) {
    setHint("transcribing…");
    el.result.classList.add("placeholder");
  } else if (!recording) {
    setHint(DEFAULT_HINT);
  }
}

async function transcribeBlob(blob, filename) {
  setBusy(true);
  hideAlert();
  el.telemetry.textContent = "";

  const form = new FormData();
  form.append("file", blob, filename);
  form.append("model", el.model.value);
  const language = el.language.value;
  if (language && language !== "auto") form.append("language", language);
  if (el.singlish.checked) form.append("singlish", "true");

  const started = performance.now();
  try {
    const res = await fetch("/api/transcribe", { method: "POST", body: form });
    if (!res.ok) {
      let message = `Server error (${res.status})`;
      try {
        const data = await res.json();
        if (data && data.detail) {
          message = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        }
      } catch {
        /* non-JSON error body */
      }
      throw new Error(message);
    }
    const data = await res.json();
    renderTranscript(data, (performance.now() - started) / 1000);
    await loadHistory();
  } catch (err) {
    showAlert(err.message || "Transcription failed. Is the server running?");
  } finally {
    setBusy(false);
  }
}

function renderTranscript(data, elapsed) {
  const previousId = currentId;
  lastText = (data.text || "").trim();
  currentId = typeof data.id === "number" ? data.id : null;
  if (currentId !== previousId) clearAnswer();
  el.qaAsk.disabled = currentId === null;
  const hasText = lastText.length > 0;
  const segments = Array.isArray(data.segments) ? data.segments : [];

  el.result.textContent = "";
  el.result.classList.toggle("placeholder", !hasText);

  if (!hasText) {
    el.result.textContent = "no speech detected in this audio";
  } else if (segments.length) {
    const fragment = document.createDocumentFragment();
    for (const seg of segments) {
      const row = document.createElement("div");
      row.className = "seg";
      row.dataset.start = String(seg.start || 0);

      const stamp = document.createElement("span");
      stamp.className = "ts";
      stamp.textContent = formatStamp(seg.start || 0);

      const text = document.createElement("p");
      text.textContent = seg.text;

      row.append(stamp, text);
      fragment.append(row);
    }
    el.result.append(fragment);
  } else {
    el.result.textContent = lastText;
  }

  el.copy.disabled = !hasText;
  el.download.disabled = !hasText;
  el.summarize.disabled = !hasText || currentId === null;

  const parts = [];
  if (hasText) {
    const words = lastText.split(/\s+/).filter(Boolean).length;
    parts.push(`${words} words`);
  }
  if (data.duration && elapsed > 0.05) {
    parts.push(`${(data.duration / elapsed).toFixed(1)}× realtime`);
  }
  if (typeof data.duration === "number") parts.push(`${data.duration.toFixed(1)}s audio`);
  if (data.language) {
    const confidence =
      typeof data.language_probability === "number"
        ? ` ${Math.round(data.language_probability * 100)}%`
        : "";
    parts.push(`${data.language}${confidence}`);
  }
  if (data.model) parts.push(data.model);
  if (data.singlish) parts.push("singlish");
  if (data.device) parts.push(`${data.device}/${data.compute_type || ""}`.replace(/\/$/, ""));

  el.telemetry.textContent = parts.join("  ·  ");

  if (data.summary && typeof data.summary === "object") {
    renderSummary(data.summary);
  } else {
    el.summary.hidden = true;
  }

  if (data.qa && typeof data.qa === "object" && typeof data.qa.answer === "string") {
    renderAnswer(data.qa);
    if (typeof data.qa.question === "string") el.qaInput.value = data.qa.question;
  } else {
    clearAnswer();
  }

  markActiveRow(currentId);
}

function renderSummary(summary) {
  const text = typeof summary.summary === "string" ? summary.summary.trim() : "";
  if (!text) {
    el.summary.hidden = true;
    return;
  }

  el.summaryText.textContent = text;

  const actions = Array.isArray(summary.actions) ? summary.actions : [];
  el.summaryActions.replaceChildren(
    ...actions.map((action) => {
      const item = document.createElement("li");
      item.textContent = action;
      return item;
    })
  );
  el.summaryActions.hidden = actions.length === 0;

  const topics = Array.isArray(summary.topics) ? summary.topics : [];
  el.summaryTopics.textContent = topics.join("  ·  ");
  el.summary.hidden = false;
}

function syncSinglish() {
  const on = el.singlish.checked;
  el.singlishState.textContent = on ? "on" : "off";
  // Singlish mode always transcribes as English, so the picker is locked.
  el.language.disabled = on;
  el.language.title = on ? "Singlish mode transcribes as English" : "";
}

function restoreSettings() {
  const model = loadSetting(STORE.model);
  if (model && hasOption(el.model, model)) el.model.value = model;
  const language = loadSetting(STORE.language);
  if (language && hasOption(el.language, language)) el.language.value = language;
  el.singlish.checked = loadSetting(STORE.singlish) === "1";
  syncSinglish();
}

/* ---------- history ---------- */

function formatWhen(iso) {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const today = new Date();
  if (date.toDateString() === today.toDateString()) {
    return date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
  }
  return date.toLocaleDateString(undefined, { day: "2-digit", month: "short" });
}

function historyRow(item) {
  const row = document.createElement("div");
  row.className = "row";
  row.dataset.id = String(item.id);
  if (item.id === currentId) row.classList.add("active");

  const open = document.createElement("button");
  open.type = "button";
  open.className = "row-open";
  open.dataset.id = String(item.id);
  open.title = item.title || "open transcript";

  const time = document.createElement("span");
  time.className = "row-time";
  time.textContent = formatWhen(item.created_at);

  const title = document.createElement("span");
  title.className = "row-title";
  title.textContent = item.title || "untitled";

  const meta = document.createElement("span");
  meta.className = "row-meta";
  const bits = [item.language, item.model].filter(Boolean);
  if (item.has_summary) bits.push("ai");
  meta.textContent = bits.join(" · ");

  open.append(time, title, meta);

  const summaryText =
    item.summary && typeof item.summary === "object" && typeof item.summary.summary === "string"
      ? item.summary.summary.trim()
      : "";
  if (summaryText) {
    const preview = document.createElement("span");
    preview.className = "row-summary";
    preview.textContent = summaryText;
    preview.title = summaryText;
    open.append(preview);
  }

  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "row-del";
  remove.dataset.id = String(item.id);
  remove.title = "Delete transcript";
  remove.setAttribute("aria-label", "Delete transcript");
  remove.textContent = "×";

  row.append(open, remove);
  return row;
}

function markActiveRow(id) {
  for (const row of el.history.children) {
    row.classList.toggle("active", Number(row.dataset.id) === id);
  }
}

async function loadHistory({ append = false } = {}) {
  const params = new URLSearchParams({
    limit: String(HISTORY_PAGE),
    offset: String(append ? historyOffset : 0),
  });
  if (searchQuery) params.set("q", searchQuery);

  try {
    const res = await fetch(`/api/transcripts?${params}`, { cache: "no-store" });
    if (!res.ok) throw new Error();
    const data = await res.json();
    historyTotal = data.total || 0;
    historyOffset = (append ? historyOffset : 0) + data.items.length;

    const rows = data.items.map(historyRow);
    if (append) {
      el.history.append(...rows);
    } else {
      el.history.replaceChildren(...rows);
      if (!rows.length) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = searchQuery
          ? `no saved transcripts match “${searchQuery}”`
          : "no saved transcripts yet";
        el.history.replaceChildren(empty);
      }
    }

    el.historyCount.textContent = historyTotal ? `· ${historyTotal}` : "";
    el.historyMore.hidden = historyOffset >= historyTotal;
  } catch {
    el.historyCount.textContent = "";
    el.historyMore.hidden = true;
  }
}

async function openTranscript(id, { scroll = true } = {}) {
  try {
    const res = await fetch(`/api/transcripts/${id}`, { cache: "no-store" });
    if (!res.ok) throw new Error(`Server error (${res.status})`);
    const data = await res.json();
    hideAlert();
    renderTranscript(data, 0);
    if (scroll) el.result.scrollIntoView({ block: "center", behavior: "smooth" });
  } catch (err) {
    showAlert(err.message || "Could not load that transcript.");
  }
}

async function deleteTranscript(id) {
  try {
    const res = await fetch(`/api/transcripts/${id}`, { method: "DELETE" });
    if (!res.ok) throw new Error(`Server error (${res.status})`);
  } catch (err) {
    showAlert(err.message || "Could not delete that transcript.");
    return;
  }

  if (id === currentId) {
    currentId = null;
    el.summarize.disabled = true;
    el.qaAsk.disabled = true;
    clearAnswer();
  }
  await loadHistory();
}

async function summarizeCurrent() {
  if (currentId === null) return;
  const label = "summarize";
  el.summarize.disabled = true;
  el.summarize.textContent = "summarizing…";

  try {
    const res = await fetch(`/api/transcripts/${currentId}/summary`, { method: "POST" });
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = data && data.detail ? data.detail : `Server error (${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    renderSummary(data.summary);
    await loadHistory();
  } catch (err) {
    showAlert(err.message || "Could not summarise this transcript.");
  } finally {
    el.summarize.textContent = label;
    el.summarize.disabled = !lastText || currentId === null;
  }
}

/* ---------- semantic questions ---------- */

function setIndexStatus(index) {
  if (!index) return;
  indexInfo = index;
  if (index.transcripts > 0 && index.pending > 0) {
    el.qaCount.textContent = `· indexing ${index.indexed}/${index.transcripts}`;
  } else {
    el.qaCount.textContent = "";
  }
}

function clearAnswer() {
  el.qaResult.hidden = true;
  el.qaText.textContent = "";
  el.qaSources.replaceChildren();
  el.qaMeta.textContent = "";
  el.qaInput.value = "";
}

function renderAnswer(data) {
  const answer = typeof data.answer === "string" ? data.answer.trim() : "";
  el.qaText.textContent = answer || "the model returned no answer";

  const sources = Array.isArray(data.sources) ? data.sources : [];
  const fragment = document.createDocumentFragment();
  sources.forEach((source, i) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "qa-source";
    button.dataset.id = String(source.transcript_id);
    button.dataset.start = String(source.start || 0);

    const number = document.createElement("span");
    number.className = "qa-source-n";
    number.textContent = `[${i + 1}]`;

    const when = document.createElement("span");
    when.className = "qa-source-when";
    when.textContent = `${formatClock(source.start)}–${formatClock(source.end)}`;

    const title = document.createElement("span");
    title.className = "qa-source-title";
    title.textContent = source.title || "untitled";

    button.append(number, when, title);
    fragment.append(button);
  });
  el.qaSources.replaceChildren(fragment);

  const bits = [data.model, data.embed_model].filter(Boolean);
  if (sources.length) {
    const passages = sources.length === 1 ? "passage" : "passages";
    bits.push(`${sources.length} ${passages}`);
  }
  el.qaMeta.textContent = bits.join("  ·  ");
  el.qaResult.hidden = false;

  if (data.index) setIndexStatus(data.index);
}

async function askQuestion(event) {
  event.preventDefault();
  const question = el.qaInput.value.trim();
  if (!question || qaBusy) return;
  if (currentId === null) {
    showAlert("Record or open a transcript before asking a question.");
    return;
  }

  const askedId = currentId;
  qaBusy = true;
  el.qaAsk.disabled = true;
  el.qaAsk.textContent = "thinking…";
  hideAlert();

  try {
    const res = await fetch("/api/qa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, transcript_id: askedId }),
    });
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const detail = data && data.detail ? data.detail : `Server error (${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    if (currentId !== askedId) return; // a new recording or transcript replaced it
    renderAnswer(data);
  } catch (err) {
    if (currentId === askedId) {
      showAlert(err.message || "Could not answer that question.");
      setIndexStatus(indexInfo);
    }
  } finally {
    qaBusy = false;
    el.qaAsk.disabled = currentId === null;
    el.qaAsk.textContent = "ask";
  }
}

function focusSegment(start) {
  const rows = el.result.querySelectorAll(".seg");
  let best = null;
  let bestDelta = Infinity;
  for (const row of rows) {
    const value = Number(row.dataset.start);
    const delta = Number.isFinite(value) ? Math.abs(value - start) : Infinity;
    if (delta < bestDelta) {
      best = row;
      bestDelta = delta;
    }
  }
  if (!best) return;
  best.classList.add("flash");
  best.scrollIntoView({ block: "center", behavior: "smooth" });
  setTimeout(() => best.classList.remove("flash"), 1800);
}

/* ---------- actions ---------- */

async function copyTranscript() {
  if (!lastText) return;
  try {
    await navigator.clipboard.writeText(lastText);
  } catch {
    const area = document.createElement("textarea");
    area.value = lastText;
    document.body.appendChild(area);
    area.select();
    document.execCommand("copy");
    area.remove();
  }
  flashButton(el.copy, "copied");
}

function downloadTranscript() {
  if (!lastText) return;
  const blob = new Blob([lastText], { type: "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
  link.href = url;
  link.download = `transcript-${stamp}.txt`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
  flashButton(el.download, "saved");
}

/* ---------- wiring ---------- */

el.record.addEventListener("click", () => {
  if (recorder && recorder.state === "recording") stopRecording();
  else startRecording();
});

el.file.addEventListener("change", () => {
  const file = el.file.files && el.file.files[0];
  if (file) transcribeBlob(file, file.name);
  el.file.value = "";
});

["dragenter", "dragover"].forEach((type) => {
  el.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    el.dropzone.classList.add("drag");
  });
});

["dragleave", "drop"].forEach((type) => {
  el.dropzone.addEventListener(type, (event) => {
    event.preventDefault();
    el.dropzone.classList.remove("drag");
  });
});

el.dropzone.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files && event.dataTransfer.files[0];
  if (file) transcribeBlob(file, file.name);
});

el.copy.addEventListener("click", copyTranscript);
el.download.addEventListener("click", downloadTranscript);
el.summarize.addEventListener("click", summarizeCurrent);

el.model.addEventListener("change", () => saveSetting(STORE.model, el.model.value));
el.language.addEventListener("change", () => saveSetting(STORE.language, el.language.value));
el.singlish.addEventListener("change", () => {
  syncSinglish();
  saveSetting(STORE.singlish, el.singlish.checked ? "1" : "0");
});

el.history.addEventListener("click", (event) => {
  const remove = event.target.closest(".row-del");
  if (remove) {
    deleteTranscript(Number(remove.dataset.id));
    return;
  }
  const open = event.target.closest(".row-open");
  if (open) openTranscript(Number(open.dataset.id));
});

el.historyMore.addEventListener("click", () => loadHistory({ append: true }));

el.qaForm.addEventListener("submit", askQuestion);

el.qaSources.addEventListener("click", (event) => {
  const source = event.target.closest(".qa-source");
  if (!source) return;
  const id = Number(source.dataset.id);
  const start = Number(source.dataset.start);
  openTranscript(id).then(() => focusSegment(start));
});

el.search.addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    searchQuery = el.search.value.trim();
    loadHistory();
  }, 250);
});

if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
  el.record.disabled = true;
  showAlert("This browser can't record audio. Try Chrome, Edge, or Firefox.");
}

if (typeof ResizeObserver === "function") {
  new ResizeObserver(sizeWave).observe(el.wave);
}
window.addEventListener("resize", sizeWave);

sizeWave();
startWave();
restoreSettings();
checkServer();

loadHistory().then(() => {
  const newest = el.history.querySelector(".row-open");
  if (newest) openTranscript(Number(newest.dataset.id), { scroll: false });
});
