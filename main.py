"""Local speech-to-text web app: FastAPI + faster-whisper."""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional


def _register_cuda_dlls() -> list[str]:
    """Make pip-installed CUDA runtime DLLs (``nvidia-*-cu12``) loadable.

    ``ctranslate2.dll`` resolves ``cublas64_12.dll`` / ``cudnn64_9.dll``
    through the Windows loader, which does not search ``site-packages``.
    Both mechanisms are needed: ``os.add_dll_directory`` for the loader and
    ``PATH`` for code paths that use a plain ``ctypes.CDLL``.
    """
    if sys.platform != "win32":
        return []

    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    if spec is None:
        return []

    added: list[str] = []
    for root in spec.submodule_search_locations or []:
        for pkg in ("cublas", "cudnn", "cuda_runtime"):
            for sub in ("bin", "lib"):
                path = Path(root) / pkg / sub
                if not path.is_dir():
                    continue
                try:
                    os.add_dll_directory(str(path))
                except OSError:
                    continue
                os.environ["PATH"] = f"{path}{os.pathsep}{os.environ.get('PATH', '')}"
                added.append(str(path))
    return added


_CUDA_DLL_DIRS = _register_cuda_dlls()

import av
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from faster_whisper import WhisperModel

import llm
import store

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

STORE = store.Store(BASE_DIR / "data" / "transcripts.db")
GLOSSARY_PATH = BASE_DIR / "glossary.txt"
SINGLISH_PATH = BASE_DIR / "singlish.txt"

# Whisper treats initial_prompt as text spoken just before the clip. A short
# Singlish example nudges spelling and particles without changing the model.
SINGLISH_PROMPT = (
    "Okay lah, we go makan first. Wah, so expensive sia. Can lah, no problem."
)

MODEL_CHOICES = ("tiny", "base", "small", "medium", "large-v3")
DEFAULT_MODEL = "base"
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB

# Passages for semantic search: short enough to stay specific, long enough to
# carry context, with one segment of overlap between neighbours.
CHUNK_CHARS = 600
CHUNK_SECONDS = 45.0
_index_lock = threading.Lock()

# STT_DEBUG_UPLOADS=<dir> keeps a copy of every received file, for diagnosing
# microphone/decoding problems. Off unless set.
DEBUG_UPLOAD_DIR = (os.environ.get("STT_DEBUG_UPLOADS") or "").strip()

_term_cache: dict[Path, tuple[float, str, int]] = {}


def _load_terms(path: Path, label: str) -> tuple[str, int]:
    """Return ``(comma_joined_terms, count)`` for a term file, cached by mtime.

    Re-read whenever the file's mtime changes, so adding a term does not need
    a server restart.
    """
    try:
        mtime = path.stat().st_mtime
    except OSError:
        _term_cache.pop(path, None)
        return "", 0
    cached = _term_cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1], cached[2]
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        log.warning("Could not read %s: %s", path, exc)
        return (cached[1], cached[2]) if cached else ("", 0)
    terms = [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    joined = ", ".join(terms)
    _term_cache[path] = (mtime, joined, len(terms))
    log.info("%s loaded: %d term(s)", label, len(terms))
    return joined, len(terms)


def glossary() -> str:
    """Terms from ``glossary.txt``, comma-joined for Whisper's hotwords."""
    return _load_terms(GLOSSARY_PATH, "Glossary")[0]


def glossary_count() -> int:
    return _load_terms(GLOSSARY_PATH, "Glossary")[1]


def singlish_terms() -> str:
    """Singlish/Manglish hotwords, used only when Singlish mode is on."""
    return _load_terms(SINGLISH_PATH, "Singlish terms")[0]


def singlish_count() -> int:
    return _load_terms(SINGLISH_PATH, "Singlish terms")[1]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("stt")

app = FastAPI(title="Speech to Text", version="1.0.0")


@app.middleware("http")
async def _revalidate_assets(request, call_next):
    """Stop browsers from reusing stale JS/CSS after the app is edited.

    StaticFiles only sends ETag/Last-Modified, so Chrome can serve app.js from
    its cache without asking the server, which silently keeps an old build
    running after a refresh.
    """
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    elif request.method in ("GET", "HEAD"):
        response.headers["Cache-Control"] = "no-cache"
    return response


_models: dict[str, WhisperModel] = {}
_model_devices: dict[str, tuple[str, str]] = {}
_model_lock = threading.Lock()

# STT_DEVICE=cuda forces GPU attempts even after a failed warm-up (handy while
# fixing drivers); STT_DEVICE=cpu skips CUDA entirely.
_DEVICE_OVERRIDE = (os.environ.get("STT_DEVICE") or "").strip().lower() or None

_cuda_available: bool | None = None
_cuda_error: str | None = None
_cuda_broken = False  # warm-up failed once: stop retrying unless forced


def _probe_cuda() -> tuple[bool, Optional[str]]:
    """Return ``(available, error)``. Probed once per process, then cached."""
    global _cuda_available, _cuda_error
    if _DEVICE_OVERRIDE == "cpu":
        return False, None
    if _cuda_available is not None:
        return _cuda_available, _cuda_error

    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() < 1:
            _cuda_available = False
            _cuda_error = "ctranslate2 reports no CUDA device"
        else:
            _cuda_available = True
    except Exception as exc:  # missing runtime libraries, broken driver, …
        _cuda_available = False
        _cuda_error = f"{type(exc).__name__}: {exc}"
    return _cuda_available, _cuda_error


def _mark_cuda_broken(exc: Exception) -> None:
    """Record a failed GPU warm-up so /api/info can report it."""
    global _cuda_broken, _cuda_error
    _cuda_broken = True
    _cuda_error = f"{type(exc).__name__}: {exc}"


def _mark_cuda_ok() -> None:
    """Clear a previous failure once the GPU actually runs a decode."""
    global _cuda_broken, _cuda_error
    _cuda_broken = False
    _cuda_error = None


def device_info() -> tuple[str, str]:
    """Pick CUDA + float16 when usable, otherwise CPU + int8."""
    available, _ = _probe_cuda()
    if available and (not _cuda_broken or _DEVICE_OVERRIDE == "cuda"):
        return "cuda", "float16"
    return "cpu", "int8"


def _load_model(size: str) -> WhisperModel:
    if size not in MODEL_CHOICES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model '{size}'. Choose one of: {', '.join(MODEL_CHOICES)}.",
        )
    with _model_lock:
        if size in _models:
            return _models[size]

        device, compute_type = device_info()
        log.info("Loading model '%s' on %s (%s)…", size, device, compute_type)
        model = _build_model(size, device, compute_type)

        if device == "cuda":
            # A CUDA device can exist while the runtime libraries (cuBLAS,
            # cuDNN) are missing. Probe with a second of silence so we only
            # discover that here, once, instead of on every request.
            try:
                _warm_up(model)
            except Exception as exc:
                _mark_cuda_broken(exc)
                log.warning(
                    "CUDA is present but unusable (%s). Falling back to CPU (int8). "
                    "Install the nvidia-cublas-cu12 + nvidia-cudnn-cu12 wheels, or set "
                    "STT_DEVICE=cuda to retry the GPU on the next load.",
                    exc,
                )
                device, compute_type = "cpu", "int8"
                model = _build_model(size, device, compute_type)
            else:
                _mark_cuda_ok()

        _models[size] = model
        _model_devices[size] = (device, compute_type)
        log.info("Model '%s' ready on %s (%s).", size, device, compute_type)
        return model


def _build_model(size: str, device: str, compute_type: str) -> WhisperModel:
    return WhisperModel(
        size,
        device=device,
        compute_type=compute_type,
        download_root=str(MODEL_DIR),
    )


def _warm_up(model: WhisperModel) -> None:
    segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), vad_filter=False, beam_size=1)
    for _ in segments:
        pass


def _decode_audio(data: bytes, sampling_rate: int = 16000) -> np.ndarray:
    """Decode any container PyAV understands into mono float32 PCM at 16 kHz.

    Done here instead of letting faster-whisper decode the upload, because
    recent PyAV releases dropped the ``metadata_errors`` keyword its decoder
    relies on.
    """
    with av.open(io.BytesIO(data), mode="r") as container:
        if not container.streams.audio:
            raise ValueError("The file does not contain an audio stream.")

        resampler = av.audio.resampler.AudioResampler(
            format="s16",
            layout="mono",
            rate=sampling_rate,
        )
        chunks: list[np.ndarray] = []

        def collect(frames):
            for frame in frames:
                chunks.append(frame.to_ndarray().reshape(-1))

        for frame in container.decode(audio=0):
            collect(resampler.resample(frame))
        collect(resampler.resample(None))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _transcribe(
    model: WhisperModel,
    audio: np.ndarray,
    language: Optional[str],
    singlish: bool = False,
):
    if singlish:
        # Singlish is English-based; forcing English avoids auto-detect
        # mislabelling short clips as Malay or Tagalog.
        language = "en"
        hotwords = ", ".join(part for part in (glossary(), singlish_terms()) if part) or None
        initial_prompt = SINGLISH_PROMPT
    else:
        hotwords = glossary() or None
        initial_prompt = None

    segments, info = model.transcribe(
        audio,
        language=language,
        vad_filter=True,
        beam_size=5,
        hotwords=hotwords,
        initial_prompt=initial_prompt,
    )
    collected = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
        if s.text.strip()
    ]
    return collected, info


# ---------- semantic index ----------


def _chunk_transcript(record: dict) -> list[dict]:
    """Split a transcript into overlapping passages for embedding."""
    segments = [
        segment
        for segment in record.get("segments") or []
        if (segment.get("text") or "").strip()
    ]
    duration = float(record.get("duration") or 0)

    if not segments:
        text = (record.get("text") or "").strip()
        if not text:
            return []
        return [{"idx": 0, "start": 0.0, "end": duration, "text": text}]

    chunks: list[dict] = []
    index = 0
    count = len(segments)
    while index < count:
        start = index
        chars = 0
        while index < count:
            chars += len(segments[index]["text"].strip())
            index += 1
            span = float(segments[index - 1].get("end") or 0) - float(
                segments[start].get("start") or 0
            )
            if chars >= CHUNK_CHARS or span >= CHUNK_SECONDS:
                break

        window = segments[start:index]
        chunks.append(
            {
                "idx": len(chunks),
                "start": float(window[0].get("start") or 0),
                "end": float(window[-1].get("end") or 0),
                "text": " ".join(segment["text"].strip() for segment in window),
            }
        )
        # Repeat the last segment as context for the next passage.
        if index < count and len(window) > 1:
            index -= 1
    return chunks


def _index_transcript(transcript_id: int) -> int:
    """Embed and store a transcript's passages. Returns the passage count."""
    with _index_lock:
        record = STORE.get(transcript_id)
        if record is None:
            return 0
        chunks = _chunk_transcript(record)
        if not chunks:
            return 0
        documents = [f"{record['title']}\n{chunk['text']}" for chunk in chunks]
        vectors = llm.embed_documents(documents)
        for chunk, vector in zip(chunks, vectors):
            chunk["embedding"] = vector
        return STORE.replace_chunks(transcript_id, chunks, llm.EMBED_MODEL)


def _index_safely(transcript_id: int) -> None:
    """Background hook: never let an indexing failure affect transcription."""
    try:
        count = _index_transcript(transcript_id)
        if count:
            log.info("Indexed transcript %s (%d passage(s)).", transcript_id, count)
    except Exception as exc:
        log.warning("Could not index transcript %s: %s", transcript_id, exc)


def _ensure_index() -> int:
    """Backfill transcripts that have no passages for the current model."""
    pending = STORE.pending_transcripts(llm.EMBED_MODEL)
    indexed = 0
    for transcript_id in pending:
        if _index_transcript(transcript_id):
            indexed += 1
    if indexed:
        log.info("Indexed %d transcript(s) for semantic search.", indexed)
    return indexed


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/info")
def info():
    device, compute_type = device_info()
    available, error = _probe_cuda()
    return {
        "device": device,
        "compute_type": compute_type,
        "cuda_available": bool(available) and not _cuda_broken,
        "cuda_error": _cuda_error,
        "cuda_dll_dirs": len(_CUDA_DLL_DIRS),
        "device_override": _DEVICE_OVERRIDE,
        "default_model": DEFAULT_MODEL,
        "models": list(MODEL_CHOICES),
        "loaded_models": sorted(_models),
        "glossary_terms": glossary_count(),
        "singlish_terms": singlish_count(),
        "llm": llm.describe(),
        "index": STORE.index_status(llm.EMBED_MODEL),
    }


@app.post("/api/transcribe")
async def transcribe(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: str = Form(DEFAULT_MODEL),
    singlish: bool = Form(False),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 100 MB).")

    lang = (language or "").strip().lower() or None
    if lang in {"auto", "detect"}:
        lang = None

    log.info(
        "Request: %s (%.1f KB), model=%s, language=%s, singlish=%s",
        file.filename or "upload",
        len(data) / 1024,
        model,
        lang or "auto",
        singlish,
    )

    if DEBUG_UPLOAD_DIR:
        try:
            folder = Path(DEBUG_UPLOAD_DIR)
            folder.mkdir(parents=True, exist_ok=True)
            suffix = Path(file.filename or "").suffix or ".bin"
            target = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}{suffix}"
            target.write_bytes(data)
            log.info("Saved a copy of the upload to %s", target)
        except OSError as exc:
            log.warning("Could not save the upload: %s", exc)

    try:
        audio = await run_in_threadpool(_decode_audio, data)
    except Exception as exc:
        log.exception("Audio decoding failed")
        raise HTTPException(status_code=400, detail=f"Could not decode this file as audio: {exc}") from exc
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="No audio could be decoded from this file.")

    loaded = await run_in_threadpool(_load_model, model)

    try:
        segments, result_info = await run_in_threadpool(
            _transcribe, loaded, audio, lang, singlish
        )
    except Exception as exc:  # media decoding / model errors
        log.exception("Transcription failed")
        raise HTTPException(status_code=500, detail=f"Could not transcribe this audio: {exc}") from exc

    text = " ".join(seg["text"] for seg in segments).strip()
    device_used, compute_used = _model_devices.get(model, device_info())

    try:
        transcript_id = await run_in_threadpool(
            lambda: STORE.add(
                text=text,
                segments=segments,
                source=file.filename,
                language=result_info.language,
                language_probability=round(result_info.language_probability, 3),
                duration=round(result_info.duration, 2),
                model=model,
                device=device_used,
                compute_type=compute_used,
            )
        )
    except Exception:
        log.exception("Could not save the transcript to the history database")
        transcript_id = None

    if transcript_id is not None:
        background.add_task(_index_safely, transcript_id)

    return {
        "id": transcript_id,
        "text": text,
        "segments": segments,
        "language": result_info.language,
        "language_probability": round(result_info.language_probability, 3),
        "duration": round(result_info.duration, 2),
        "model": model,
        "device": device_used,
        "compute_type": compute_used,
        "singlish": singlish,
        "summary": None,
    }


# ---------- transcript history ----------


@app.get("/api/transcripts")
def list_transcripts(q: str = "", limit: int = 20, offset: int = 0):
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    items, total = STORE.list(q, limit=limit, offset=offset)
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@app.get("/api/transcripts/{transcript_id}")
def get_transcript(transcript_id: int):
    record = STORE.get(transcript_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No transcript with that id.")
    return record


@app.delete("/api/transcripts/{transcript_id}", status_code=204)
def delete_transcript(transcript_id: int):
    if not STORE.delete(transcript_id):
        raise HTTPException(status_code=404, detail="No transcript with that id.")
    return None


@app.post("/api/transcripts/{transcript_id}/summary")
async def summarize_transcript(transcript_id: int, refresh: bool = False):
    record = STORE.get(transcript_id)
    if record is None:
        raise HTTPException(status_code=404, detail="No transcript with that id.")
    if record.get("summary") and not refresh:
        return {"summary": record["summary"], "model": record.get("summary_model"), "cached": True}

    try:
        summary = await run_in_threadpool(llm.summarize, record["text"], record.get("language"))
    except llm.LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Summarisation failed")
        raise HTTPException(status_code=500, detail=f"Could not summarise this transcript: {exc}") from exc

    await run_in_threadpool(STORE.set_summary, transcript_id, summary, summary["model"])
    return {"summary": summary, "model": summary["model"], "cached": False}


# ---------- semantic search / Q&A ----------


class QARequest(BaseModel):
    question: str
    limit: int = 6
    # When set, the answer uses only this transcript's passages.
    transcript_id: Optional[int] = None


@app.get("/api/index")
def index_status():
    return STORE.index_status(llm.EMBED_MODEL)


@app.post("/api/index")
async def build_index():
    try:
        indexed = await run_in_threadpool(_ensure_index)
    except llm.LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        log.exception("Indexing failed")
        raise HTTPException(status_code=500, detail=f"Could not index transcripts: {exc}") from exc
    return {"newly_indexed": indexed, "index": STORE.index_status(llm.EMBED_MODEL)}


@app.post("/api/qa")
async def ask(request: QARequest):
    question = (request.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Ask a question first.")
    transcript_id = request.transcript_id

    if transcript_id is not None and STORE.get(transcript_id) is None:
        raise HTTPException(status_code=404, detail="That transcript no longer exists.")

    status = STORE.index_status(llm.EMBED_MODEL)
    if status["transcripts"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No saved transcripts yet. Transcribe something before asking questions.",
        )

    limit = max(1, min(int(request.limit or 6), 12))
    try:
        if transcript_id is not None:
            already = await run_in_threadpool(
                STORE.has_chunks, transcript_id, llm.EMBED_MODEL
            )
            indexed = 0
            if not already:
                indexed = await run_in_threadpool(_index_transcript, transcript_id)
        else:
            indexed = await run_in_threadpool(_ensure_index)
        vector = await run_in_threadpool(llm.embed_query, question)
        passages = await run_in_threadpool(
            STORE.search_chunks, vector, limit, llm.EMBED_MODEL, transcript_id
        )
        if not passages:
            raise HTTPException(
                status_code=400,
                detail="No transcript passages are indexed yet. Try again in a moment.",
            )
        reply = await run_in_threadpool(llm.answer, question, passages)
    except llm.LLMError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        log.exception("Semantic search failed")
        raise HTTPException(status_code=500, detail=f"Could not answer that: {exc}") from exc

    sources = [
        {
            "transcript_id": passage["transcript_id"],
            "title": passage["title"],
            "created_at": passage["created_at"],
            "start": passage["start"],
            "end": passage["end"],
            "score": passage["score"],
            "text": (passage["text"] or "")[:500],
        }
        for passage in passages
    ]
    result = {
        "question": question,
        "answer": reply,
        "sources": sources,
        "model": llm.MODEL,
        "embed_model": llm.EMBED_MODEL,
        "newly_indexed": indexed,
        "transcript_id": transcript_id,
        "index": STORE.index_status(llm.EMBED_MODEL),
    }
    if transcript_id is not None:
        saved = {
            "question": question,
            "answer": reply,
            "sources": sources,
            "model": llm.MODEL,
            "embed_model": llm.EMBED_MODEL,
        }
        await run_in_threadpool(STORE.set_qa, transcript_id, saved)
    return result


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
