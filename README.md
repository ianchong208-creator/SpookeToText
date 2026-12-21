# SpookeToText

A local speech-to-text web app. Record from your microphone (or drop an audio/video file) and get a transcript from [faster-whisper](https://github.com/SYSTRAN/faster-whisper) running on your own machine. No API keys, no cloud transcription.

## Requirements

- Python 3.9+
- A microphone (for recording) — or just upload a file
- Internet on the first run (to download the Whisper model)

## Setup

```powershell
cd "C:\Personal Projects\SpookeToText"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>.

Alternatively: `python main.py`.

## Usage

- **Record**: press the button, speak, press again to stop and transcribe.
- **Upload**: drag a file onto the drop row or browse for one.
- **Model**: `tiny` is fastest, `base` is the default, `large-v3` is the most accurate but needs a lot of RAM (or a GPU).
- **Language**: leave on *auto-detect* or pick a language for better accuracy.
- **Singlish**: tick the *Singlish* box for Singlish/Manglish recordings. It forces English, adds local hotwords and a short Singlish prompt; see [Singlish and Manglish](#singlish-and-manglish).
- **History**: every transcript with speech is saved in a local SQLite database and listed below the transcript. Click a row to reopen it, search the list by any word, delete with `×`. The last transcript is reopened on load. Each recording keeps its own AI summary: when one exists it is saved with that transcript and shown as a preview under its row.
- **Summary**: press `summarize` to have a local LLM produce a summary, action items and topics for the open transcript. See [Summaries](#summaries-with-a-local-llm).
- **Ask**: type a question in *ask this transcript* to ask about the recording you have open. The answer is saved with that transcript, so it survives a page refresh; starting a new recording clears the panel. See [Semantic questions](#semantic-questions).

Transcripts are shown with per-segment timestamps, plus a telemetry line with the measured realtime factor, detected language and the backend that ran the job. They can be copied or downloaded as `.txt`.

## Transcript history

History lives in `data/transcripts.db` (SQLite with FTS5 full-text search), outside `models/`, so deleting cached weights never deletes transcripts. The database is git-ignored and never leaves the machine. Deleting the file resets the history.

## Semantic questions

Ask questions about the open recording — not a mix of old ones. The database holds a passage index per transcript: each transcript is split into passages of roughly 45 seconds (with one segment of overlap), each passage is embedded with [nomic-embed-text](https://ollama.com/library/nomic-embed-text), and a question is answered only from the passages of the currently open transcript.

```powershell
ollama pull nomic-embed-text
```

The index is built automatically: right after each transcription when Ollama is running, and on demand for older transcripts. The first question may take a little longer while it embeds history and loads the model. Retrieved passages are listed under each answer with timestamped, clickable links that jump to that moment in the transcript; the model is asked to cite them as `[1]`, `[2]` when it answers. Answers follow the language of the question.

The latest question, answer and sources for each transcript are saved in the database (`qa` field on the transcript) and restored when that transcript is opened or the page is refreshed. Starting a new recording still clears the panel so an answer never carries over to a new recording, and each transcript keeps its own saved answer. Summaries from the `summarize` button are also stored per transcript and never merged. The API can still search across the whole history when `transcript_id` is omitted.

| Variable | Default | Meaning |
| --- | --- | --- |
| `STT_EMBED_MODEL` | `nomic-embed-text` | Embedding model name |
| `STT_EMBED_TIMEOUT` | `120` | Seconds to wait for embeddings |

`GET /api/index` reports how many transcripts are indexed; `POST /api/index` backfills pending ones. If the embedding model is unavailable, transcription, history and summaries keep working — only asking fails, with a readable error.

## Summaries with a local LLM

Summarisation is optional and talks to any OpenAI-compatible chat endpoint. The default is [Ollama](https://ollama.com) on `http://127.0.0.1:11434/v1`:

```powershell
winget install Ollama.Ollama
ollama pull qwen2.5:3b
```

Then press `summarize`. If nothing is listening you get a readable error in the app instead of a hang. Configure with:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STT_LLM_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible base URL |
| `STT_LLM_MODEL` | `qwen2.5:3b` | Model name passed in the request |
| `STT_LLM_API_KEY` | unset | Bearer token, if the endpoint needs one |
| `STT_LLM_TIMEOUT` | `120` | Seconds to wait for the reply |

The prompt forbids inventing facts, asks for JSON, and keeps the transcript's language. A model that returns prose instead of JSON still produces a usable summary. Summaries are stored with the transcript, so reopening one does not call the model again; `POST …/summary?refresh=true` regenerates it.

Running Ollama and Whisper on the same GPU needs VRAM for both. On a small card, summarise after transcribing, or set `STT_DEVICE=cpu`.

## Glossary

`glossary.txt` holds names, acronyms and jargon Whisper keeps getting wrong, one term per line (`#` comments allowed). Terms are passed to faster-whisper as hotwords and the file is re-read when it changes — no restart needed.

## Singlish and Manglish

Tick **Singlish** in the settings row to transcribe Singaporean or Malaysian English more reliably. It is a decoding preset, not a different model:

- **Forces English** so auto-detect cannot mislabel short clips as Malay or Tagalog.
- **Adds hotwords** from `singlish.txt` (particles such as `lah`, `leh`, `mah`, `sia`, and common loanwords such as `makan`, `tapau`, `paiseh`, `shiok`, `teh tarik`). Your own terms in `glossary.txt` still apply, and both files are re-read when they change.
- **Adds a short Singlish initial prompt** to nudge Whisper towards local spelling and particles.
- **Summaries and Q&A** also carry a Singlish note: particles are read as tone markers, and `can`, `got` and `no need` are interpreted by meaning instead of being “corrected” away.

The setting is remembered in the browser, and the telemetry line shows `singlish` when it was used.

To check whether it actually helps on your own voice, put a few clips with hand-corrected `.txt` references in `eval/singlish/` (git-ignored, stays local) and run:

```powershell
.venv\Scripts\python.exe eval_singlish.py --models base,large-v3
```

It reports word error rate for `auto`, forced `en`, and `singlish` side by side. Use `--show` to print each hypothesis.

This does not fine-tune Whisper. Heavy code-switching (whole sentences in Malay, Mandarin or Cantonese) is still limited by Whisper's single-language decoding; fine-tuning would need hours of labelled Singlish audio, a GPU training run and conversion back to CTranslate2, and is not included.

## How it works

1. The browser records audio with `MediaRecorder` (webm/opus, or mp4/ogg where needed).
2. The audio is POSTed to `/api/transcribe`.
3. `faster-whisper` decodes and transcribes it (PyAV handles the decoding, so no system FFmpeg is required).
4. The transcript is returned as JSON with language, duration, and timed segments.

Models are cached in `models/` and loaded once per process. CUDA is used automatically when available (`float16`), otherwise CPU with `int8`.

## GPU acceleration

An NVIDIA GPU is used automatically when the CUDA 12 runtime libraries are present. `requirements.txt` pulls them in as wheels (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cuda-runtime-cu12`), so the full CUDA Toolkit is not required on Windows.

Check which backend is live via the status line in the header (or `GET /api/info`). An amber dot with `cpu · int8` means it fell back to the CPU — hover it for the reason. `STT_DEVICE=cuda` forces a GPU retry, `STT_DEVICE=cpu` disables CUDA.

## API

| Method | Path             | Description                                              |
| ------ | ---------------- | -------------------------------------------------------- |
| GET    | `/api/info`      | Device, compute type, available models, term counts, LLM config |
| POST   | `/api/transcribe`| `multipart/form-data`: `file`, optional `language`, `model`, `singlish` (`true` for Singlish mode) |
| GET    | `/api/transcripts`| `q`, `limit`, `offset` — newest first, or ranked by FTS  |
| GET    | `/api/transcripts/{id}` | One transcript with segments and summary           |
| DELETE | `/api/transcripts/{id}` | Remove a transcript                                |
| POST   | `/api/transcripts/{id}/summary` | Summarise with the configured LLM (`refresh=true` to redo) |
| GET    | `/api/index`     | Passage index status (`indexed`, `pending`, `chunks`)    |
| POST   | `/api/index`     | Embed any transcripts not yet indexed                   |
| POST   | `/api/qa`        | JSON `{"question": "…", "transcript_id": 1, "limit": 6}` — answer + sources; saved on the transcript when `transcript_id` is given; omit it to search all history |

Example:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/transcribe -F "file=@sample.wav" -F "model=base"
```

## Notes

- The first transcription with a given model downloads its weights into `models/` (roughly 75 MB for `base`, ~1.5 GB for `large-v3`).
- All processing happens locally; audio never leaves the machine.
- Best used on `localhost`, since microphone access requires a secure context.
- The interface follows the rules in [`DESIGN.md`](DESIGN.md) — read it before changing colours, type or spacing.
