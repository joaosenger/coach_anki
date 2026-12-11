from __future__ import annotations

import base64
from typing import Callable

from aqt.qt import QObject, QTimer, pyqtSignal
from PyQt6.QtMultimedia import QAudioDevice, QAudioFormat, QAudioSource, QMediaDevices

from .audio_utils import (
    SilenceDetector,
    TARGET_SAMPLE_RATE,
    chunk_duration_seconds,
    encode_wav_16k_mono,
    rms_level,
)


def device_id_str(device: QAudioDevice) -> str:
    raw = bytes(device.id())
    return base64.b64encode(raw).decode("ascii")


def list_audio_inputs() -> list[tuple[str, str]]:
    """Return list of (device_id_b64, friendly_description) for available microphones."""
    result: list[tuple[str, str]] = []
    for dev in QMediaDevices.audioInputs():
        result.append((device_id_str(dev), dev.description()))
    return result


def resolve_audio_input(preferred_id: str) -> QAudioDevice | None:
    if preferred_id:
        for dev in QMediaDevices.audioInputs():
            if device_id_str(dev) == preferred_id:
                return dev
    default_dev = QMediaDevices.defaultAudioInput()
    if default_dev.isNull():
        inputs = QMediaDevices.audioInputs()
        return inputs[0] if inputs else None
    return default_dev


def _qt_sample_format_name(fmt: QAudioFormat.SampleFormat) -> str:
    if fmt == QAudioFormat.SampleFormat.Int16:
        return "int16"
    if fmt == QAudioFormat.SampleFormat.Int32:
        return "int32"
    if fmt == QAudioFormat.SampleFormat.Float:
        return "float32"
    if fmt == QAudioFormat.SampleFormat.UInt8:
        return "uint8"
    return "int16"


class MicRecorder(QObject):
    """Captures microphone audio via PyQt6 QAudioSource with energy-based silence detection."""

    level = pyqtSignal(float)
    finished = pyqtSignal(bytes, str)  # (wav_bytes, reason)
    failed = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source: QAudioSource | None = None
        self._io = None
        self._buf = bytearray()
        self._active = False
        self._monitor_only = False
        self._sample_rate = TARGET_SAMPLE_RATE
        self._channels = 1
        self._sample_format = "int16"
        self._vad = SilenceDetector()
        self._watchdog = QTimer(self)
        self._watchdog.setSingleShot(True)
        self._watchdog.timeout.connect(self._on_watchdog)

    @property
    def is_recording(self) -> bool:
        return self._active

    @property
    def speech_detected(self) -> bool:
        return self._vad.speech_started

    def start(
        self,
        *,
        device_id: str = "",
        vad_threshold: float = 0.02,
        silence_seconds: float = 1.2,
        max_record_seconds: float = 12.0,
        no_speech_timeout_seconds: float = 5.0,
        monitor_only: bool = False,
    ) -> bool:
        self.cancel()

        dev = resolve_audio_input(device_id)
        if dev is None or dev.isNull():
            self.failed.emit("Nenhum microfone encontrado no Windows.")
            return False

        desired = QAudioFormat()
        desired.setSampleRate(TARGET_SAMPLE_RATE)
        desired.setChannelCount(1)
        desired.setSampleFormat(QAudioFormat.SampleFormat.Int16)

        fmt = desired if dev.isFormatSupported(desired) else dev.preferredFormat()
        if not fmt.isValid():
            self.failed.emit("Não foi possível negociar um formato de áudio válido com o microfone.")
            return False

        self._sample_rate = fmt.sampleRate()
        self._channels = fmt.channelCount()
        self._sample_format = _qt_sample_format_name(fmt.sampleFormat())
        self._monitor_only = monitor_only
        self._buf = bytearray()
        self._vad = SilenceDetector(
            threshold=vad_threshold,
            silence_seconds=silence_seconds,
            max_record_seconds=max_record_seconds,
            no_speech_timeout_seconds=no_speech_timeout_seconds,
        )

        try:
            self._source = QAudioSource(dev, fmt, self)
            self._io = self._source.start()
        except Exception as exc:
            self._cleanup()
            self.failed.emit(f"Falha ao abrir o microfone: {exc}")
            return False

        if self._io is None:
            self._cleanup()
            self.failed.emit(
                "Não foi possível acessar o microfone. Confira as permissões de privacidade do Windows."
            )
            return False

        self._active = True
        self._io.readyRead.connect(self._on_ready_read)
        if not monitor_only:
            # Safety watchdog slightly above max_record_seconds in case audio driver stops firing
            self._watchdog.start(int((max_record_seconds + 1.5) * 1000))
        return True

    def stop(self, reason: str = "manual") -> None:
        if not self._active:
            return
        self._drain_pending()
        raw = bytes(self._buf)
        monitor = self._monitor_only
        src_rate = self._sample_rate
        channels = self._channels
        sample_fmt = self._sample_format
        self._cleanup()

        if monitor:
            return

        if not raw:
            self.finished.emit(b"", reason)
            return

        try:
            wav = encode_wav_16k_mono(
                raw,
                src_rate=src_rate,
                channels=channels,
                sample_format=sample_fmt,
            )
        except Exception as exc:
            self.failed.emit(f"Erro ao processar áudio gravado: {exc}")
            return

        self.finished.emit(wav, reason)

    def cancel(self) -> None:
        if not self._active and self._source is None:
            return
        self._cleanup()

    def _drain_pending(self) -> None:
        if self._io is not None:
            try:
                remaining = bytes(self._io.readAll())
                if remaining:
                    self._buf.extend(remaining)
            except Exception:
                pass

    def _on_ready_read(self) -> None:
        if not self._active or self._io is None:
            return
        chunk = bytes(self._io.readAll())
        if not chunk:
            return

        rms = rms_level(chunk, sample_format=self._sample_format, channels=self._channels)
        self.level.emit(rms)

        if self._monitor_only:
            return

        self._buf.extend(chunk)
        dur = chunk_duration_seconds(
            len(chunk),
            sample_rate=self._sample_rate,
            channels=self._channels,
            sample_format=self._sample_format,
        )
        stop_reason = self._vad.feed(rms, dur)
        if stop_reason is not None:
            self.stop(reason=stop_reason)

    def _on_watchdog(self) -> None:
        if self._active:
            self.stop(reason="max_duration")

    def _cleanup(self) -> None:
        self._active = False
        self._watchdog.stop()
        if self._io is not None:
            try:
                self._io.readyRead.disconnect(self._on_ready_read)
            except Exception:
                pass
            self._io = None
        if self._source is not None:
            try:
                self._source.stop()
            except Exception:
                pass
            self._source.deleteLater()
            self._source = None
        self._buf = bytearray()
