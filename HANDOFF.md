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

## Session 2 — transcript history, search, and AI summaries

Built on top of the persistence work above. This replaces the `localStorage`
transcript (settings still use `localStorage`) with a real server-side history.

### New files

- `store.py` — SQLite store at `data/transcripts.db`, FTS5 index over title and
  text, triggers to keep the index in sync, WAL mode, and one connection guarded
  by a lock because FastAPI runs synchronous endpoints in a thread pool. Search
  input is tokenised and quoted before it reaches FTS5, so `-`, `*`, `AND` and
  quotes from a user cannot break the query. `make_title()` derives the list
  label from the first words of the transcript.
- `llm.py` — summarisation over any OpenAI-compatible `/chat/completions`
  endpoint (default: local Ollama at `http://127.0.0.1:11434/v1`, model
  `qwen2.5:7b`). `urllib` is used instead of adding a dependency. Errors are
  `LLMError` with messages written for the user (missing endpoint, 404 → likely
  an unpulled model, timeout, malformed reply). The prompt asks for strict JSON
  in the transcript's own language and forbids invented facts; the parser
  tolerates code fences and stray prose.
- `glossary.txt` — one term per line, passed to faster-whisper as `hotwords`.

### Backend changes (`main.py`)

- `STORE = store.Store(BASE_DIR / "data" / "transcripts.db")` at import time.
- `glossary()` re-reads `glossary.txt` when its mtime changes and returns a
  comma-joined hotword string; `_transcribe()` passes it to
  `model.transcribe(..., hotwords=...)`.
- `/api/transcribe` saves each non-empty result and returns its `id`. A failed
  save is logged and the request still succeeds.
- New endpoints: `GET /api/transcripts` (search + paging), `GET
  /api/transcripts/{id}`, `DELETE /api/transcripts/{id}`, `POST
  /api/transcripts/{id}/summary` (cached unless `refresh=true`).
- `/api/info` reports `glossary_terms` and the LLM config.

### Frontend changes

- `static/index.html`: `summarize` button, summary panel under the telemetry
  line, history section with search field, list, count and "load more".
- `static/app.js`: history rendering with delegation, debounced search (250 ms),
  open/delete, active-row highlight, `renderSummary()`, `summarizeCurrent()`,
  and startup that opens the newest saved transcript without scrolling.
  `localStorage` now only remembers model and language.
- `static/style.css`: history rows, summary block, search underline — all built
  from existing tokens, no gradients, no red, mono for machine data.
- Asset version bumped to `?v=3`.

### Verified

- `store.Store` round-trip in a temp directory: insert, edit-title FTS search,
  segments JSON, delete.
- Full API flow against a stub OpenAI-compatible server (port 11499): transcribe
  → saved with `id`, list/search, summarise (JSON parsed into summary, actions,
  topics), re-read stored record, delete → 404 afterwards.
- Failure path with the stub stopped: `503` with the "start Ollama" message.
- Glossary reload: empty file → 0 terms, logged at load.
- `node --check static/app.js`, `py_compile main.py store.py llm.py` pass.

### Not done / decisions

- No semantic (embedding) search yet; FTS5 only. That is the next step in the
  agreed build order, after a real Ollama install.
- Deterministic "tidy" post-processing was skipped on purpose: Whisper already
  punctuates, and the LLM rewrite (when configured) covers real cleanup.
- Ollama is **not installed** on this machine, so summaries could only be
  verified against the stub. Install with `winget install Ollama.Ollama`, then
  `ollama pull qwen2.5:7b`.

## Session 3 — real Ollama summaries

Ollama is now installed and summaries run against a real local model.

- Installed Ollama 0.40.19 with `winget install Ollama.Ollama` (not on `PATH`;
  use `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`).
- Pulled `qwen2.5:3b` (1.9 GB) instead of the originally planned 7B: the 3B is
  smaller and the GPU was already sharing ~7 GB with Whisper. Default model in
  `llm.py` and `README.md` changed to `qwen2.5:3b`.
- Both models run fully on the GPU (RTX 3070, 8 GB) via Ollama, alongside
  faster-whisper `large-v3`.

### Results on real transcripts

| Transcript | First call | Cached | Result |
| --- | --- | --- | --- |
| JFK, 11 s English | 92 s (model load) | ~0.5 s | correct summary |
| 7.9 s English ("new PC") | ~4.8 s | ~0.5 s | correct summary |
| 2.7 s Malay ("Hai, nama saya iyan") | — | — | Malay summary |

The 92 s first call is the 3B model loading into VRAM; later calls take a few
seconds. If cold starts become annoying, keep the model resident with
`OLLAMA_KEEP_ALIVE=30m` (Ollama's own env var) or preload it with
`ollama run qwen2.5:3b ""` before using the app.

### Malay-language fix

The 3B ignored the prompt's "use the transcript's language" instruction and
answered in English for a Malay transcript. `llm.py` now has a `LANGUAGES` map
and `summarize(text, language=None)` appends an explicit
"Write the summary, every action item and every topic in Malay" instruction
(JSON keys stay English). `main.py` passes `record.get("language")` through.
Retested: the Malay clip's summary, actions and topics now come back in Malay,
and the English transcripts are unchanged.

### Caveat on language detection

Language ID is unreliable on very short clips: a 7.9 s English recording was
detected as `ms` at 0.899 yet transcribed correctly in English. Forcing
**english** in the dropdown avoids this. This is a Whisper limitation, not an
app bug.

### Decisions

- Deterministic "tidy" cleanup stays skipped; the LLM covers cleanup.
- The language instruction is appended to the system prompt rather than
  relying on the transcript alone, because small models default to English.

## Current state

- Server was run as `.venv\Scripts\python.exe main.py` on <http://127.0.0.1:8000>, CUDA + float16, models cached in `models/`.
- `tiny`, `base` and `small` weights are now present after testing; `large-v3` may also have been downloaded.
- History database at `data/transcripts.db` (git-ignored). Test records were deleted after verification; older rows from earlier sessions remain.
- Ollama is installed and `qwen2.5:3b` is pulled; the app talks to it on port 11434.
- `.debug-uploads/` holds the browser recordings used for the language diagnosis (git-ignored, safe to delete).
- Nothing depends on the server process; stop it with Ctrl+C / by ending the Python process.

## Follow-ups worth doing

- Next step in the build order: embeddings + semantic search over saved transcripts, with timestamp citations. Ollama can serve embeddings locally too (`nomic-embed-text`).
- Optional: keep the 3B model warm (`OLLAMA_KEEP_ALIVE=30m` or a preload) to hide the ~90 s first-call load.
- Only if the wrong-device theory is disproved: add loudness normalisation before transcription and relax language detection (e.g. `language_detection_segments`) for very short clips.
- Consider a short note in the UI when `STT_LLM_URL` is unreachable, rather than only after the first click.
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
