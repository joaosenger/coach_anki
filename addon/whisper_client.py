from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .aligner import AssessmentResult, WordAssessment, parse_whisper_server_payload
from .config_model import CoachConfig

__all__ = [
    "AssessmentResult",
    "WordAssessment",
    "WhisperError",
    "WhisperServerManager",
    "assess_pronunciation",
    "check_server_health",
    "server_manager",
]


class WhisperError(Exception):
    """User-friendly error raised when local Whisper evaluation fails."""


def _project_root() -> str:
    # addon/whisper_client.py -> resolve symlink/junction realpath -> project root
    addon_dir = os.path.dirname(os.path.realpath(__file__))
    return os.path.dirname(addon_dir)


def default_python_path() -> str:
    root = _project_root()
    for rel in (
        os.path.join(".venv", "Scripts", "pythonw.exe"),
        os.path.join(".venv", "Scripts", "python.exe"),
    ):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand):
            return cand
    return os.path.join(root, ".venv", "Scripts", "pythonw.exe")


def server_script_path() -> str:
    return os.path.join(_project_root(), "server", "whisper_server.py")


def _base_url(port: int) -> str:
    return f"http://127.0.0.1:{int(port)}"


def check_server_health(port: int, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{_base_url(port)}/health", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


class WhisperServerManager:
    """Starts, monitors, and cleanly stops the local GPU Whisper HTTP server."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[Any] | None = None
        self._active_port: int | None = None
        self._active_signature: tuple[str, str, str, int, int] | None = None

    def _signature(self, cfg: CoachConfig) -> tuple[str, str, str, int, int]:
        return (
            cfg.whisper_model,
            cfg.whisper_device,
            cfg.whisper_compute_type,
            cfg.whisper_beam_size,
            cfg.server_port,
        )

    def ensure_running(self, cfg: CoachConfig, wait_ready_seconds: float = 120.0) -> dict[str, Any]:
        """Ensure the local Whisper server is up and loaded with the configured model."""
        with self._lock:
            port = cfg.server_port
            health = check_server_health(port, timeout=1.5)

            if health is not None:
                # If user changed model/device/compute_type, restart server so new settings apply
                matches = (
                    health.get("model") == cfg.whisper_model
                    and health.get("compute_type") == cfg.whisper_compute_type
                    and (cfg.whisper_device == "auto" or health.get("device") == cfg.whisper_device)
                )
                if not matches and self._proc is not None:
                    self._stop_locked(port)
                    health = None

            if health is None:
                if not cfg.auto_start_server:
                    raise WhisperError(
                        f"Servidor Whisper local não está rodando na porta {port}. "
                        "Ative o início automático nas configurações ou inicie o servidor."
                    )
                self._spawn_locked(cfg)

        # Wait outside lock for model load / CUDA warm-up
        deadline = time.monotonic() + wait_ready_seconds
        last_health: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            last_health = check_server_health(cfg.server_port, timeout=2.0)
            if last_health is not None:
                st = last_health.get("status")
                if st == "ready":
                    return last_health
                if st == "error":
                    raise WhisperError(
                        f"Erro ao carregar Whisper na GPU: {last_health.get('error') or 'erro desconhecido'}"
                    )
            if self._proc is not None and self._proc.poll() is not None:
                raise WhisperError(
                    "O servidor Whisper encerrou inesperadamente. "
                    "Confira o caminho do Python do .venv nas configurações."
                )
            time.sleep(0.25)

        raise WhisperError("Tempo esgotado aguardando o modelo Whisper carregar na GPU.")

    def _spawn_locked(self, cfg: CoachConfig) -> None:
        py_exe = cfg.python_path.strip() or default_python_path()
        script = server_script_path()

        if not os.path.isfile(py_exe):
            raise WhisperError(
                f"Python do ambiente Whisper não encontrado em:\n{py_exe}\n"
                "Verifique a aba Whisper (GPU Local) nas configurações."
            )
        if not os.path.isfile(script):
            raise WhisperError(f"Script do servidor não encontrado em: {script}")

        cmd = [
            py_exe,
            script,
            "--host",
            "127.0.0.1",
            "--port",
            str(cfg.server_port),
            "--model",
            cfg.whisper_model,
            "--device",
            cfg.whisper_device,
            "--compute-type",
            cfg.whisper_compute_type,
            "--beam-size",
            str(cfg.whisper_beam_size),
        ]

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        self._active_port = cfg.server_port
        self._active_signature = self._signature(cfg)

    def _stop_locked(self, port: int | None = None) -> None:
        target_port = port or self._active_port
        if target_port is not None:
            try:
                req = urllib.request.Request(f"{_base_url(target_port)}/shutdown", data=b"", method="POST")
                urllib.request.urlopen(req, timeout=1.5).close()
            except Exception:
                pass
        if self._proc is not None:
            try:
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._proc = None
        self._active_port = None
        self._active_signature = None

    def stop(self, port: int | None = None) -> None:
        with self._lock:
            self._stop_locked(port)

    def restart(self, cfg: CoachConfig) -> dict[str, Any]:
        self.stop(cfg.server_port)
        return self.ensure_running(cfg)


server_manager = WhisperServerManager()


def assess_pronunciation(
    wav_bytes: bytes,
    reference_text: str,
    cfg: CoachConfig,
    timeout: float = 30.0,
) -> AssessmentResult:
    if not reference_text.strip():
        raise WhisperError("Frase de referência vazia neste card.")

    server_manager.ensure_running(cfg)

    query = urllib.parse.urlencode(
        {
            "language": cfg.language,
            "beam_size": str(cfg.whisper_beam_size),
            "hotwords": reference_text.strip(),
        }
    )
    url = f"{_base_url(cfg.server_port)}/transcribe?{query}"
    req = urllib.request.Request(
        url,
        data=wav_bytes,
        headers={"Content-Type": "audio/wav", "Accept": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        raise WhisperError(f"Erro no servidor Whisper (HTTP {exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise WhisperError(f"Não foi possível conectar ao servidor Whisper local ({exc.reason}).") from exc
    except TimeoutError as exc:
        raise WhisperError("Tempo esgotado aguardando o Whisper local.") from exc

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise WhisperError("Resposta inválida do servidor Whisper local.") from exc

    if "error" in payload:
        raise WhisperError(f"Erro do Whisper: {payload['error']}")

    return parse_whisper_server_payload(payload, reference_text=reference_text)
