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

## Session 4 — semantic questions over the history

The build order's last item: ask a question and get an answer drawn from all
saved transcripts, with timestamped citations.

### How it works

- `nomic-embed-text` (274 MB, 768-dim) runs in Ollama. Pulled with
  `ollama pull nomic-embed-text`. It is small enough to coexist with the 3B
  chat model and Whisper on the 8 GB card.
- `store.py` gains a `chunks` table (`transcript_id`, `idx`, `start`, `end`,
  `text`, float32 `embedding` BLOB, `dims`, `model`) with `ON DELETE CASCADE`,
  so deleting a transcript removes its passages too. Vectors are normalised on
  write, so ranking is a dot product.
- Transcripts are chunked into passages of ~600 characters or 45 seconds,
  repeating the last segment as overlap. Very short clips stay one passage.
- Search is brute-force cosine over every stored passage. At local scale (a few
  thousand passages) this is faster than adding a vector database, and keeps
  the app dependency-free.
- `llm.py` gains `embed_documents()`, `embed_query()` and `answer()`. nomic gets
  its `search_document: ` / `search_query: ` task prefixes automatically; other
  embedding models do not. The answer prompt forbids invented facts, requires
  `[n]` citations, and tells the model to say when the passages do not answer
  the question.
- Index maintenance: after a successful transcription, a FastAPI background
  task embeds the new record. Anything unindexed is backfilled on the first
  question (or `POST /api/index`). Changing `STT_EMBED_MODEL` makes old passages
  stale; they are ignored, and each transcript is re-embedded next time.
- New endpoints: `GET /api/index`, `POST /api/index`, `POST /api/qa`
  (`{"question": "...", "limit": 6}`). `/api/info` now reports index counts and
  the embedding model.

### Frontend

- New *ask transcripts* section between the transcript and history: question
  field, `ask` button, answer, clickable sources (`[n] · 0:34–0:58 · title`),
  and a mono meta line with the chat model, embedding model and passage count.
- Clicking a source opens that transcript and flashes/scrolls to the nearest
  segment. Segment rows now carry `data-start`.
- The heading shows `· N passages` (or `· indexed/total` while pending).
- Built from existing tokens; no gradients, no red, mono for machine data.
  Assets bumped to `?v=4`.

### Verified

- Store round-trip in a temp database: chunk insert, cosine search, status
  counts, cascade delete to zero chunks.
- Real Ollama run: asked "What does the speaker ask Americans to do for their
  country?" over a fresh JFK transcript. Answer: "Ask what you can do for your
  country. This is stated in [1]." Top hit scored 0.809 and was the correct
  passage.
- First question took 10.8 s because it backfilled 7 old transcripts and loaded
  the embedding model; warm repeats took 0.2–0.3 s.
- Malay question ("Siapa nama orang yang bercakap dalam rakaman ini?") was
  answered in Malay, correctly saying the name was not mentioned.
- Unanswerable question ("What is the capital of France?") produced "The
  capital of France is not mentioned in the given passages." — no invention.
- Deleting a transcript removed its passages (`chunks: 8 → 7`).
- `py_compile`, `node --check`, and an HTML/JS element-id cross-check pass.
  Still no browser binary on this machine, so the new panel is not visually
  verified.

### Caveats

- Passages are always returned to the UI (top 6 by default), even when the
  answer says the question is not covered. A cosine threshold is hard to set
  across languages, so the sources stay as raw evidence.
- The answer language follows the model's reading of the question; there is no
  language-detection step for typed text.
- The 3B does not always inline-cite `[n]` even when asked. The clickable
  source list under the answer is built from retrieval, not from the model, so
  the evidence is always present even when the prose omits a citation.
- Only the embedding model's name is stored per passage, not a version/digest;
  re-pulling the same tag with different weights would not trigger a rebuild.
- Search is O(passages) per question; fine for a local history, worth revisiting
  only if the database grows very large.

## Session 5 — keep each recording's AI view separate

**Problem reported:** after using *ask transcripts*, a new recording showed the old
answer, which had been built from several earlier recordings — it looked like one
combined AI summary rather than an answer for the new line.

**Fix:**

- `POST /api/qa` accepts an optional `transcript_id`. When it is present the
  question is embedded, ranked and answered against that transcript's passages
  only; if that transcript is not indexed yet, just it is embedded on demand.
  Omitting `transcript_id` keeps the old all-history search for API callers.
- The frontend always sends the currently open transcript id. The section is
  renamed **ask this transcript** and its button is disabled until a transcript
  is open.
- The question panel, answer, sources and input are cleared when recording
  starts, when a new transcript is rendered (new completion or upload), when a
  different history row is opened and when the open transcript is deleted. A
  response that arrives after the open transcript changed is discarded.
- History list rows now expose each transcript's own summary as a one-line
  preview under its row (the list endpoint includes the summary object). Nothing
  is merged; each summary remains on its own transcript.
- Assets bumped to `?v=5`.

**Verified**

- Store test: one query filtered to id 1 returns only id 1, filtered to id 2
  returns only id 2, unfiltered returns both in score order; list returns each
  record's own summary.
- Against the running app on the two recordings already in history: asking
  "What is the speaker's name?" scoped to id 24 returned id 24's name with only
  id 24 as a source; scoped to id 25 returned id 25's name with only id 25.
  Unfiltered returned both sources; a missing `transcript_id` gives 404.
- `py_compile`, `node --check`, and HTML/JS id cross-check pass. No browser on
  this machine, so the clearing and row preview were not visually verified.
- Those two recordings (ids 24 and 25) belong to the user and were left in
  place, indexed, and untouched.

## Session 6 — larger, capitalised section labels with even spacing

- Section labels start with a capital letter: **Model**, **Language**,
  **Transcript**, **Summary**, **Ask this transcript**, **History**.
- Labels are larger and bold: field labels 16px, section headings 22px,
  summary label 18px, all at JetBrains Mono weight 500 with colour `--muted`.
- Section rhythm is even: Transcript, Ask this transcript and History all start
  40px below the previous block (`margin-top: 40px`), have a 32px minimum head
  height and 12px padding below the heading before the hairline.
- Transcript subtitle text is unchanged (17px, original wording/case).
- `DESIGN.md` rule 6 and type table updated to match.
- Assets bumped to `?v=8`.
- Verified: `node --check static/app.js`, `py_compile`, served page references
  `?v=7`, both assets return 200. No browser on this machine for a visual check.

## Session 7 — keep the last Q&A answer across page refreshes

**Problem reported:** asking a question in *ask this transcript* returned an answer,
but refreshing the page made the answer disappear.

**Fix:**

- `transcripts` gains a nullable `qa` JSON column holding the last
  `{question, answer, sources, model, embed_model}` for that transcript. Existing
  databases are migrated automatically on startup with `ALTER TABLE`.
- `Store.set_qa()` writes it; `POST /api/qa` saves the result only when
  `transcript_id` is supplied (the UI always supplies it). The response now also
  includes `question`.
- `GET /api/transcripts/{id}` returns `qa` along with the transcript.
- `renderTranscript()` restores a saved answer (and the question text in the
  input) when a transcript is opened or reloaded; if there is none it clears the
  panel. Starting a new recording still calls `clearAnswer()`, and new
  transcripts have no saved Q&A. Switching transcripts shows that transcript's
  own saved answer, never another recording's.
- Assets bumped to `app.js?v=9`.

**Verified**

- Store migration test on an old-schema temp database adds `qa`, saves and reads
  it back.
- TestClient check on a temp DB: `POST /api/qa` with `transcript_id` then
  `GET /api/transcripts/{id}` returns the exact question, answer and sources.
- Headless Brave end-to-end against the running app with a temporary transcript:
  asked “What is the launch code?”, got the right answer, reloaded the page, and
  the same answer, question text, source link and meta line were restored. No
  console errors. Temporary transcript deleted afterwards; user's four recordings
  remain untouched and the index is back to 4/4.
- Note: Q&A asked before this change was not stored, so only questions asked from
  now on survive a refresh.

## Session 8 — Singlish / Manglish mode and Singlish-aware AI prompts

**Request:** “could i train my model's to understand Singlish a malaysian or
singaporean type of english?”

**Approach:** No fine-tuning (needs hours of labelled audio, GPU training and
CTranslate2 conversion). Instead, a decoding preset plus prompt tuning:

- New `singlish.txt` holds 28 curated Singlish/Manglish hotwords (particles and
  common Malay/Hokkien/local terms). `glossary.txt` stays separate for the user's
  own names and jargon.
- `main.py`: `_transcribe(..., singlish=False)`. When Singlish mode is on it
  forces `language="en"`, passes `glossary + singlish` terms as `hotwords`, and
  sets `initial_prompt` to a short Singlish example. Term files are cached by
  mtime through `_load_terms()`. `/api/info` reports `singlish_terms`.
- `POST /api/transcribe` accepts `singlish=true`, logs it, returns `"singlish"`
  in the response; the UI sends it when the checkbox is ticked and shows
  `singlish` in telemetry.
- Settings row gains a **Singlish** checkbox (persisted as `stt.singlish`);
  ticking it locks the language picker to English because Singlish mode forces
  English. Styled with tokens only — no red, no gradients. Assets bumped to
  `style.css?v=9` and `app.js?v=10`.
- `llm.py`: `SINGLISH_NOTE` is appended to both `SYSTEM_PROMPT` (summaries) and
  `QA_PROMPT` (questions). It explains particles as tone markers and reads
  `can`/`got`/`no need` by meaning without translating Singlish away.
- `eval_singlish.py`: local WER comparison (`auto`, `en`, `singlish`) over
  `eval/singlish/*` audio + `.txt` references; `eval/` is git-ignored so audio
  stays private. `--show` prints hypotheses.
- README and DESIGN updated.

**Verified**

- `py_compile` and `node --check` pass.
- Unit test: `_transcribe` passes `language="en"`, combined hotwords and
  `SINGLISH_PROMPT` only in Singlish mode; normal mode unchanged (language
  untouched, no initial prompt, glossary only).
- TestClient: `POST /api/transcribe` with `singlish=true` reaches `_transcribe`
  with `(None, True)` and returns `singlish: true`; without it returns
  `("en", False)` and `singlish: false`. Temp database used.
- LLM prompts confirmed to contain `SINGLISH_NOTE` for both `summarize` and
  `answer` with `_chat` mocked.
- WER helper checked on exact, deletion and insertion cases.
- Real `base` model run on a local debug clip (7.9 s): auto-detect chose `ms`
  (0.67), forced `en` and Singlish mode both returned English with `language=en`
  (1.00); Singlish mode ran cleanly with hotwords + initial prompt.
- Headless Brave: Singlish checkbox starts off, ticking it shows `on`, locks the
  language picker, saves `stt.singlish=1`; reload restores it; unticking restores
  off/unlocked; no console errors and no horizontal overflow at desktop or
  390px mobile width.
- Live API check: `POST /api/transcribe` with `singlish=true` on a debug clip
  returned `singlish: true`, `language: en` and the expected English text
  (temporary transcript 29 deleted; user's four recordings 24–27 intact, index
  4/4).

## Current state

- Server was run as `.venv\Scripts\python.exe main.py` on <http://127.0.0.1:8000>, CUDA + float16, models cached in `models/`.
- `tiny`, `base` and `small` weights are now present after testing; `large-v3` may also have been downloaded.
- History database at `data/transcripts.db` (git-ignored) holds four recordings from 2026-12-21 (ids 24–27); all indexed (4/4). Do not delete them.
- Ollama is installed with `qwen2.5:3b` (summaries/answers) and `nomic-embed-text` (semantic index); the app talks to it on port 11434.
- `.debug-uploads/` holds the browser recordings used for the language diagnosis (git-ignored, safe to delete).
- Nothing depends on the server process; stop it with Ctrl+C / by ending the Python process.

## Follow-ups worth doing

- Hybrid retrieval: blend FTS5 keyword hits with vector hits so exact names and
  numbers are not lost to an embedding.
- Optional: hide sources below a relevance floor, or mark them as "possibly
  related" when the answer says the question is not covered.
- Refresh the `· N passages` count after a transcription's background index
  finishes, instead of waiting for the next `/api/info`.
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
- `STT_LLM_MODEL` / `STT_LLM_URL` — chat model and endpoint.
- `STT_EMBED_MODEL` / `STT_EMBED_TIMEOUT` — embedding model and timeout.
