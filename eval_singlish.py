"""Measure whether Singlish mode helps on your own recordings.

Put audio clips and hand-corrected reference transcripts in ``eval/singlish/``
(one ``clip.txt`` next to each ``clip.wav``/``.mp3``/``.webm``/…; the folder is
git-ignored, so your audio never leaves the machine). Then run:

    .venv\\Scripts\\python.exe eval_singlish.py --models base,large-v3

It compares three configurations through the app's own transcription path:
``auto`` (auto-detect, no Singlish mode), ``en`` (forced English), and
``singlish`` (Singlish mode: forced English + hotwords + initial prompt).
Lower word error rate (WER) is better.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DIR = BASE_DIR / "eval" / "singlish"
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".mp4", ".flac"}

# (label, language, singlish_mode)
CONFIGS = (
    ("auto", None, False),
    ("en", "en", False),
    ("singlish", None, True),
)


def normalise(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)
    return text.split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate from the Levenshtein distance over word tokens."""
    ref = normalise(reference)
    hyp = normalise(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, 1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, 1):
            cost = 0 if ref_word == hyp_word else 1
            current[j] = min(
                previous[j] + 1,        # deletion
                current[j - 1] + 1,     # insertion
                previous[j - 1] + cost, # substitution
            )
        previous = current
    return previous[-1] / len(ref)


def load_clips(folder: Path) -> list[tuple[Path, str]]:
    clips: list[tuple[Path, str]] = []
    for audio in sorted(folder.iterdir()):
        if audio.suffix.lower() not in AUDIO_EXTS:
            continue
        reference = audio.with_suffix(".txt")
        if not reference.is_file():
            print(f"skipping {audio.name}: no matching {reference.name}", file=sys.stderr)
            continue
        clips.append((audio, reference.read_text(encoding="utf-8").strip()))
    return clips


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="folder with audio + .txt references")
    parser.add_argument("--models", default="base", help="comma-separated Whisper models")
    parser.add_argument("--show", action="store_true", help="print each hypothesis")
    args = parser.parse_args()

    folder = Path(args.dir)
    clips = load_clips(folder) if folder.is_dir() else []
    if not clips:
        print(f"No audio + .txt reference pairs found in {folder}")
        print("Add clips such as eval/singlish/order.wav and eval/singlish/order.txt, then rerun.")
        return 1

    import main  # imported after arg parsing so --help stays fast

    models = [name.strip() for name in args.models.split(",") if name.strip()]
    print(f"{len(clips)} clip(s) from {folder}\n")
    print(f"{'model':<10} {'config':<9} {'avg WER':>8}")
    print("-" * 31)

    for name in models:
        model = main._load_model(name)
        for label, language, singlish in CONFIGS:
            scores: list[float] = []
            for audio, reference in clips:
                decoded = main._decode_audio(audio.read_bytes())
                segments, _ = main._transcribe(model, decoded, language, singlish=singlish)
                hypothesis = " ".join(seg["text"] for seg in segments).strip()
                score = wer(reference, hypothesis)
                scores.append(score)
                if args.show:
                    print(f"  {audio.name} [{name}/{label}] WER {score:.1%}: {hypothesis}")
            average = sum(scores) / len(scores)
            print(f"{name:<10} {label:<9} {average:>7.1%}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
