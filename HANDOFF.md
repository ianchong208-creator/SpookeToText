# Handoff — 2026-11-29

State of SpookeToText after today's session: what changed, what was verified, what is still open, and how to run it.

## What the app is

A local speech-to-text web app: FastAPI backend (`main.py`) + static frontend (`static/`), transcribing with `faster-whisper` on the local machine. Audio never leaves the computer. See `README.md` for the feature overview and `DESIGN.md` before touching colours, type or spacing.

## Changes made today

### 1. Settings and transcript survive a page refresh

**Problem reported:** refreshing the page reset the model, the language and the transcribed text to their defaults.

**Fix — `static/app.js` only:**

- Added a `STORE` map of `localStorage` keys: `stt.model`, `stt.language`, `stt.transcript`.
- `loadSetting(key)` / `saveSetting(key, value)` wrap storage access in `try/catch`, so private windows or blocked storage degrade to the old behaviour instead of throwing.
- `restoreSettings()` reads both selects and only applies a value that still exists as an option (`hasOption()`), so a removed language or model cannot leave the UI blank.
- `el.model` / `el.language` `change` handlers write the new value immediately.
- `renderTranscript(data, elapsed, persist = true)` now calls `saveTranscript()` at the end, storing a trimmed payload (`text`, `segments`, language + probability, duration, model, device, compute type) plus the elapsed seconds used for the realtime factor.
- `restoreTranscript()` parses that entry on load and re-renders it through the normal `renderTranscript(..., persist = false)` path, so timestamps, the telemetry line and the copy/download buttons come back. Corrupt or stale JSON is ignored.
- Both restore functions run at startup, after `sizeWave()` / `startWave()` and before `checkServer()`.

**Why it looked broken at first:** it wasn't running at all. The server log showed refreshes as `GET / → 304` followed by `GET /api/info` and **no request for `app.js`** — Chrome was reusing a heuristically cached script, so the new code never executed. Chrome only revalidates static files if the response tells it to.

### 2. Static assets now revalidate (cache-busting)

**`main.py`:** added the `_revalidate_assets` HTTP middleware right after `app = FastAPI(...)`:

- `/api/*` → `Cache-Control: no-store`
- `GET` / `HEAD` for everything else → `Cache-Control: no-cache`

**`static/index.html`:** versioned the asset URLs, `style.css?v=2` and `app.js?v=2`, to invalidate copies already stranded in browser caches. Bump the query string whenever those files change.

After this, a normal refresh picks up new JS/CSS; a hard refresh is still worth doing once on an already-open tab.

### 3. Diagnostics for uploads

**`main.py`:**

- New env flag `STT_DEBUG_UPLOADS=<dir>` (off by default). When set, every received file is written to that directory with a timestamped name so microphone/decoding problems can be reproduced offline.
- Every transcription request is logged: filename, size, model, requested language (`auto` when omitted).
- `.debug-uploads/` added to `.gitignore` — never commit captured audio.

The running dev server was started with this flag pointing at `.debug-uploads/`. Restart without the variable to disable captures.

## Verification performed

Server-side pipeline checked with real audio on the CUDA/float16 backend:

| Input | Result |
| --- | --- |
| `jfk.wav` (11 s English) | detected `en` 0.958, correct transcript |
| same clip re-encoded to webm/opus (48 kHz stereo) | detected `en` 0.958, identical text |
| Windows SAPI TTS, 3 short English clips (3.5–4.5 s) | detected `en` 0.99–1.00, correct text |
| English clipped to 1 % amplitude (−40 dB) | still `en` 0.849, correct text |
| 4 s low-level noise | no speech, no hallucinated text |

`node --check static/app.js` passes; `python -m py_compile main.py` passes.

## The "auto-detect always returns Malay" report

**Conclusion: not an app bug.** The two recordings captured from the browser were decoded and re-transcribed offline. Both are 2.7 s of real audio (48 kHz mono Opus, peak 0.25–0.50, not silence) and both transcribe to:

> `Hai, nama saya iyan`

which is Malay for "Hi, my name is Iyan". Language detection reported `ms` 0.79, with `en` second at 0.27 — i.e. the model correctly identified Malay speech that reached the server. Earlier in the same session a 56-second upload was also detected as `ms` with 0.91 confidence.

So the microphone/input device is not capturing the English the user believes it is. Things to check on the user's side:

1. Which input device the browser is actually using (Windows sound settings and the site permission); a webcam array, headset or virtual/loopback device may be selected instead of the intended microphone.
2. Whether another application or media is playing into that input.
3. Record a known English sentence and confirm the telemetry line reads `en`.

Workaround that works today: choose **english** in the language dropdown; forcing the language bypasses detection and transcribes correctly.

## Current state

- Server was run as `.venv\Scripts\python.exe main.py` on <http://127.0.0.1:8000>, CUDA + float16, models cached in `models/`.
- `small` weights were downloaded during testing, `base` was already present.
- `.debug-uploads/` holds the two Malay recordings used for the diagnosis (git-ignored, safe to delete).
- Nothing depends on the server process; stop it with Ctrl+C / by ending the Python process.

## Follow-ups worth doing

- Only if the wrong-device theory is disproved: add loudness normalisation before transcription and relax language detection (e.g. `language_detection_segments`) for very short clips.
- Optionally surface the detected language and its confidence more prominently in the UI so a mismatch is obvious immediately.
- Optionally add a "delete saved transcript" action, since the last transcript now persists.
- If uploads are captured again for debugging, delete `.debug-uploads/` afterwards to avoid keeping private recordings.

## How to run

```powershell
cd "C:\Personal Projects\SpookeToText"
.venv\Scripts\activate
uvicorn main:app --reload      # or: python main.py
```

Optional environment variables:

- `STT_DEVICE=cuda` / `cpu` — force or disable the GPU.
- `STT_DEBUG_UPLOADS=<dir>` — save copies of received audio.
