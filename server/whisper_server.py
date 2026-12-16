"""Local GPU-accelerated Whisper HTTP server for Pronunciation Coach.

Runs in the dedicated .venv so CUDA / CTranslate2 DLLs stay isolated from Anki's embedded Python.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import wave
from typing import Any


def _register_nvidia_dll_dirs() -> list[str]:
    """Ensure pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 DLLs are discoverable on Windows."""
    added: list[str] = []
    if os.name != "nt":
        return added

    search_roots = list(sys.path)
    for root in search_roots:
        nvidia_dir = os.path.join(root, "nvidia")
        if not os.path.isdir(nvidia_dir):
            continue
        for pkg in ("cublas", "cudnn", "cuda_runtime", "cuda_nvrtc"):
            bin_dir = os.path.join(nvidia_dir, pkg, "bin")
            if os.path.isdir(bin_dir) and bin_dir not in added:
                try:
                    os.add_dll_directory(bin_dir)
                except Exception:
                    pass
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                added.append(bin_dir)
    return added


def _detect_gpu_name() -> str:
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            timeout=3,
            creationflags=creationflags,
        ).strip()
        return out.splitlines()[0].strip() if out else ""
    except Exception:
        return ""


def _wav_bytes_to_float32_16k(wav_bytes: bytes) -> Any:
    """Fast PCM WAV -> normalized 1D float32 numpy array without invoking ffmpeg."""
    import numpy as np

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit")

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if rate != 16000 and len(audio) > 0:
        out_len = max(1, int(round(len(audio) * 16000.0 / rate)))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    if len(audio) > 0:
        # Remove DC offset
        audio = audio - float(np.mean(audio))
        # Peak normalize quiet microphones (cap gain at 12x to avoid boosting pure silence)
        peak = float(np.max(np.abs(audio)))
        if peak > 0.004:
            gain = min(12.0, 0.90 / peak)
            if gain > 1.05:
                audio = np.clip(audio * gain, -1.0, 1.0).astype(np.float32)

    return audio


class WhisperEngine:
    def __init__(self, model_name: str, device: str, compute_type: str, beam_size: int) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.requested_compute_type = compute_type
        self.beam_size = max(1, int(beam_size))

        self.actual_device = device
        self.actual_compute_type = compute_type
        self.gpu_name = _detect_gpu_name()
        self.status = "loading"  # loading | ready | error
        self.error: str | None = None
        self.load_seconds: float | None = None

        self._model: Any = None
        self._lock = threading.Lock()
        self._ready_event = threading.Event()

    def load_in_background(self) -> None:
        t = threading.Thread(target=self._load, name="whisper-loader", daemon=True)
        t.start()

    def _load(self) -> None:
        t0 = time.perf_counter()
        try:
            _register_nvidia_dll_dirs()
            import numpy as np
            from faster_whisper import WhisperModel

            dev = self.requested_device
            ctype = self.requested_compute_type
            if dev == "auto":
                dev = "cuda" if self.gpu_name else "cpu"
            if dev == "cpu" and ctype in ("float16", "int8_float16"):
                ctype = "int8"

            try:
                model = WhisperModel(self.model_name, device=dev, compute_type=ctype)
                self.actual_device = dev
                self.actual_compute_type = ctype
            except Exception as gpu_exc:
                if dev == "cuda":
                    if self.requested_device == "auto":
                        model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
                        self.actual_device = "cpu"
                        self.actual_compute_type = "int8"
                    else:
                        raise RuntimeError(f"Falha ao inicializar CUDA ({gpu_exc})") from gpu_exc
                else:
                    raise

            # Warm up CUDA kernels so the very first card is already fast
            silence = np.zeros(8000, dtype=np.float32)
            segs, _ = model.transcribe(
                silence,
                language="en",
                beam_size=1,
                word_timestamps=False,
                condition_on_previous_text=False,
                vad_filter=False,
            )
            list(segs)

            self._model = model
            self.load_seconds = round(time.perf_counter() - t0, 2)
            self.status = "ready"
            self.error = None
        except Exception as exc:
            self.status = "error"
            self.error = str(exc)
        finally:
            self._ready_event.set()

    def health_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "model": self.model_name,
            "device": self.actual_device,
            "compute_type": self.actual_compute_type,
            "gpu_name": self.gpu_name,
            "load_seconds": self.load_seconds,
            "error": self.error,
        }

    def transcribe(
        self,
        wav_bytes: bytes,
        language: str = "en",
        beam_size: int | None = None,
        hotwords: str | None = None,
    ) -> dict[str, Any]:
        if not self._ready_event.is_set():
            self._ready_event.wait(timeout=180)
        if self.status != "ready" or self._model is None:
            raise RuntimeError(self.error or "Modelo Whisper não está pronto.")

        audio = _wav_bytes_to_float32_16k(wav_bytes)
        lang_code = (language or "en").split("-")[0].strip().lower() or "en"
        bs = max(1, int(beam_size if beam_size is not None else self.beam_size))
        hw = (hotwords or "").strip() or None

        t0 = time.perf_counter()
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                language=lang_code,
                beam_size=bs,
                hotwords=hw,
                word_timestamps=False,
                condition_on_previous_text=False,
                vad_filter=False,
                temperature=0.0,
                no_speech_threshold=0.85,
                log_prob_threshold=-1.5,
            )
            text_parts: list[str] = []
            for seg in segments:
                txt = (seg.text or "").strip()
                if txt:
                    text_parts.append(txt)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        full_text = " ".join(text_parts).strip()
        words = [{"word": tok, "probability": 1.0, "start": 0.0, "end": 0.0} for tok in full_text.split() if tok]

        return {
            "text": full_text,
            "words": words,
            "elapsed_ms": elapsed_ms,
            "model": self.model_name,
            "device": self.actual_device,
            "compute_type": self.actual_compute_type,
            "gpu_name": self.gpu_name,
        }


def create_server(host: str, port: int, engine: WhisperEngine) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, engine.health_dict())
                return
            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/shutdown":
                self._send_json(200, {"ok": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            if parsed.path == "/transcribe":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                wav_bytes = self.rfile.read(length) if length > 0 else b""
                if not wav_bytes:
                    self._send_json(400, {"error": "Empty WAV body"})
                    return

                qs = urllib.parse.parse_qs(parsed.query)
                lang = (qs.get("language") or ["en"])[0]
                beam_raw = (qs.get("beam_size") or [None])[0]
                beam = int(beam_raw) if beam_raw and beam_raw.isdigit() else None
                hotwords = (qs.get("hotwords") or [None])[0]

                try:
                    result = engine.transcribe(
                        wav_bytes,
                        language=lang,
                        beam_size=beam,
                        hotwords=hotwords,
                    )
                    self._send_json(200, result)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Whisper GPU server for Pronunciation Coach")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--beam-size", type=int, default=5)
    args = parser.parse_args()

    engine = WhisperEngine(
        model_name=args.model,
        device=args.device,
        compute_type=args.compute_type,
        beam_size=args.beam_size,
    )
    engine.load_in_background()

    server = create_server(args.host, args.port, engine)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
