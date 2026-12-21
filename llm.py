"""Optional summarisation through an OpenAI-compatible chat endpoint.

Defaults to a local Ollama server (``ollama serve``), which exposes exactly
this API at ``/v1`` — so the "nothing leaves this machine" promise holds.
Point ``STT_LLM_URL`` at any other OpenAI-compatible server to use that
instead (LM Studio, llama.cpp's server, vLLM, a hosted API, …).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

BASE_URL = (os.environ.get("STT_LLM_URL") or "http://127.0.0.1:11434/v1").rstrip("/")
MODEL = (os.environ.get("STT_LLM_MODEL") or "qwen2.5:3b").strip()
API_KEY = (os.environ.get("STT_LLM_API_KEY") or "").strip()
TIMEOUT = float(os.environ.get("STT_LLM_TIMEOUT") or "120")
MAX_CHARS = 16000

EMBED_MODEL = (os.environ.get("STT_EMBED_MODEL") or "nomic-embed-text").strip()
EMBED_TIMEOUT = float(os.environ.get("STT_EMBED_TIMEOUT") or "120")
EMBED_MAX_CHARS = 8000

QA_PROMPT = """You answer questions using only the numbered transcript passages you are given.

Rules:
- Cite the passages you rely on as [1], [2], … directly in the answer.
- If the passages do not contain the answer, say so plainly. Do not guess.
- Never add facts, names, numbers or opinions that are not in the passages.
- Answer in the same language as the question.
- Be concise: 1-4 sentences unless the question asks for a list or steps.
- No markdown headings, no code fences."""

# Transcripts may be Singlish/Manglish rather than standard English. The note is
# shared by summaries and Q&A so the small local model reads particles and
# code-switched words by meaning instead of "correcting" them away.
SINGLISH_NOTE = (
    "Some transcripts are in Singlish or Manglish (Singaporean/Malaysian English) "
    "and may mix English with Malay, Mandarin, Cantonese, Hokkien or Tamil words. "
    "Particles like 'lah', 'leh', 'lor', 'mah', 'meh' and 'sia' mark tone; "
    "'can' means yes/possible, 'got' means there is/have, and 'no need' means not necessary. "
    "Interpret them by what the speaker meant; do not treat them as errors or translate them away."
)


LANGUAGES = {
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tl": "Filipino",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

SYSTEM_PROMPT = """You are a precise transcript analyst. You read speech-to-text \
transcripts and extract what they actually say.

Return ONLY a JSON object with this exact shape:
{"summary": "...", "actions": ["..."], "topics": ["..."]}

Rules:
- Reply in the same language as the transcript. If it mixes languages, use the one that dominates.
- The summary is 2-4 sentences describing what was said. Never add facts, names, numbers or opinions that are not in the transcript.
- "actions" are concrete tasks, promises or next steps stated by a speaker. Use [] when there are none.
- "topics" are 3-6 short keywords taken from the content.
- No markdown, no code fences, no commentary outside the JSON."""


class LLMError(RuntimeError):
    """A summarisation failure with a message fit to show to the user."""


def describe() -> dict[str, Any]:
    return {
        "url": BASE_URL,
        "model": MODEL,
        "max_chars": MAX_CHARS,
        "embed_model": EMBED_MODEL,
    }


def summarize(text: str, language: str | None = None) -> dict[str, Any]:
    """Return ``{"summary", "actions", "topics", "model"}`` for a transcript."""
    body = text.strip()
    if not body:
        raise LLMError("This transcript is empty, so there is nothing to summarise.")

    truncated = len(body) > MAX_CHARS
    prompt = f"<transcript>\n{body[:MAX_CHARS]}\n</transcript>"
    if truncated:
        prompt += "\n\nThe transcript was truncated; summarise only what is shown."

    system = f"{SYSTEM_PROMPT}\n\n{SINGLISH_NOTE}"
    code = (language or "").strip().lower()[:2]
    name = LANGUAGES.get(code)
    if name:
        # Small models ignore "use the transcript's language" and default to
        # English, so state the answer language outright.
        system += (
            f"\n\nThe transcript is in {name}. Write the summary, every action item "
            f"and every topic in {name}. Keep the JSON keys in English."
        )

    raw = _chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
    )
    parsed = _parse(raw)
    parsed["model"] = MODEL
    return parsed


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed passages for storage. Empty input returns an empty list."""
    if not texts:
        return []
    prefix = _embed_prefix("search_document: ")
    return _embed([prefix + text for text in texts])


def embed_query(text: str) -> list[float]:
    prefix = _embed_prefix("search_query: ")
    vectors = _embed([prefix + text.strip()])
    return vectors[0]


def answer(question: str, passages: list[dict[str, Any]]) -> str:
    """Answer a question from retrieved passages, citing them as [n]."""
    question = question.strip()
    if not question:
        raise LLMError("Ask a question first.")
    if not passages:
        raise LLMError("No passages were found for that question.")

    blocks = []
    used = 0
    for number, passage in enumerate(passages, start=1):
        text = (passage.get("text") or "").strip()
        if not text:
            continue
        if used and used + len(text) > EMBED_MAX_CHARS:
            break
        used += len(text)
        stamp = f"{_stamp(passage.get('start'))}–{_stamp(passage.get('end'))}"
        title = (passage.get("title") or "untitled").strip()
        blocks.append(f"[{number}] {title} · {stamp}\n{text}")

    prompt = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question[:2000]}"
    raw = _chat(
        [
            {"role": "system", "content": f"{QA_PROMPT}\n\n{SINGLISH_NOTE}"},
            {"role": "user", "content": prompt},
        ]
    )
    reply = raw.strip()
    if not reply:
        raise LLMError("The model returned an empty answer.")
    return reply


def _embed_prefix(prefix: str) -> str:
    """nomic-embed-text expects task prefixes; other models usually do not."""
    return prefix if "nomic" in EMBED_MODEL.lower() else ""


def _embed(inputs: list[str]) -> list[list[float]]:
    payload = json.dumps({"model": EMBED_MODEL, "input": inputs}).encode("utf-8")
    request = urllib.request.Request(
        f"{BASE_URL}/embeddings",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if API_KEY:
        request.add_header("Authorization", f"Bearer {API_KEY}")

    try:
        with urllib.request.urlopen(request, timeout=EMBED_TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300].strip()
        hint = ""
        if exc.code == 404:
            hint = f" Is the embedding model '{EMBED_MODEL}' pulled? Try: ollama pull {EMBED_MODEL}"
        raise LLMError(f"The embedding endpoint returned HTTP {exc.code}.{hint} {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            f"No embedding endpoint at {BASE_URL}. Start Ollama (ollama serve) and pull "
            f"the embedding model (ollama pull {EMBED_MODEL}), or set STT_LLM_URL."
        ) from exc
    except TimeoutError as exc:
        raise LLMError(
            f"The embedding model at {BASE_URL} did not answer within {EMBED_TIMEOUT:.0f}s."
        ) from exc
    except json.JSONDecodeError as exc:
        raise LLMError("The embedding endpoint returned something that is not JSON.") from exc

    try:
        items = sorted(data["data"], key=lambda item: item.get("index", 0))
        vectors = [list(map(float, item["embedding"])) for item in items]
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMError("The embedding response did not contain vectors.") from exc

    if len(vectors) != len(inputs):
        raise LLMError(
            f"The embedding endpoint returned {len(vectors)} vectors for {len(inputs)} inputs."
        )
    return vectors


def _stamp(seconds: Any) -> str:
    try:
        total = max(0, int(float(seconds)))
    except (TypeError, ValueError):
        total = 0
    return f"{total // 60:02d}:{total % 60:02d}"


def _chat(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if API_KEY:
        request.add_header("Authorization", f"Bearer {API_KEY}")

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300].strip()
        hint = ""
        if exc.code == 404:
            hint = f" Is the model '{MODEL}' pulled? Try: ollama pull {MODEL}"
        raise LLMError(f"The LLM endpoint returned HTTP {exc.code}.{hint} {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(
            f"No LLM endpoint at {BASE_URL}. Start Ollama (ollama serve) and pull a "
            f"model (ollama pull {MODEL}), or set STT_LLM_URL to another "
            "OpenAI-compatible server."
        ) from exc
    except TimeoutError as exc:
        raise LLMError(
            f"The LLM at {BASE_URL} did not answer within {TIMEOUT:.0f}s. "
            "A smaller model or a shorter transcript may help."
        ) from exc
    except json.JSONDecodeError as exc:
        raise LLMError("The LLM endpoint returned something that is not JSON.") from exc

    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError("The LLM response did not contain a chat completion.") from exc


def _parse(raw: str) -> dict[str, Any]:
    """Parse the model's JSON, tolerating fences and stray prose."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1] if "```" in text[3:] else text[3:]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # A broken JSON reply is still better than nothing: show it as prose.
        return {"summary": raw.strip(), "actions": [], "topics": []}

    if not isinstance(data, dict):
        return {"summary": raw.strip(), "actions": [], "topics": []}

    summary = data.get("summary")
    actions = data.get("actions")
    topics = data.get("topics")

    def as_strings(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()][:8]

    return {
        "summary": str(summary).strip() if summary else "",
        "actions": as_strings(actions),
        "topics": as_strings(topics)[:6],
    }
