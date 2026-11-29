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

Transcripts are shown with per-segment timestamps, plus a telemetry line with the measured realtime factor, detected language and the backend that ran the job. They can be copied or downloaded as `.txt`.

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
| GET    | `/api/info`      | Device, compute type, available models                   |
| POST   | `/api/transcribe`| `multipart/form-data`: `file`, optional `language`, `model` |

Example:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/transcribe -F "file=@sample.wav" -F "model=base"
```

## Notes

- The first transcription with a given model downloads its weights into `models/` (roughly 75 MB for `base`, ~1.5 GB for `large-v3`).
- All processing happens locally; audio never leaves the machine.
- Best used on `localhost`, since microphone access requires a secure context.
- The interface follows the rules in [`DESIGN.md`](DESIGN.md) — read it before changing colours, type or spacing.
