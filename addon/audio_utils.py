from __future__ import annotations

from array import array
import io
import math
import struct
import wave


TARGET_SAMPLE_RATE = 16000


def pcm_bytes_to_floats(
    raw: bytes,
    sample_format: str = "int16",
    channels: int = 1,
) -> list[float]:
    """Decode raw PCM bytes to mono float samples in [-1.0, 1.0].

    Pure Python (no audioop), compatible with Python 3.13+.
    sample_format: 'int16' | 'int32' | 'float32' | 'uint8'
    """
    if not raw:
        return []

    channels = max(1, int(channels))
    fmt = sample_format.lower()

    if fmt == "int16":
        usable = len(raw) - (len(raw) % 2)
        arr = array("h")
        arr.frombytes(raw[:usable])
        samples = [s / 32768.0 for s in arr]
    elif fmt == "int32":
        usable = len(raw) - (len(raw) % 4)
        arr = array("i")
        arr.frombytes(raw[:usable])
        samples = [s / 2147483648.0 for s in arr]
    elif fmt == "float32":
        usable = len(raw) - (len(raw) % 4)
        arr = array("f")
        arr.frombytes(raw[:usable])
        samples = [max(-1.0, min(1.0, float(s))) for s in arr]
    elif fmt == "uint8":
        samples = [(b - 128) / 128.0 for b in raw]
    else:
        raise ValueError(f"Unsupported sample format: {sample_format}")

    if channels == 1:
        return samples

    frame_count = len(samples) // channels
    mono: list[float] = []
    for i in range(frame_count):
        base = i * channels
        mono.append(sum(samples[base : base + channels]) / channels)
    return mono


def resample_linear(samples: list[float], src_rate: int, dst_rate: int = TARGET_SAMPLE_RATE) -> list[float]:
    """Linear-interpolation resampler for mono float samples."""
    if not samples or src_rate == dst_rate or src_rate <= 0 or dst_rate <= 0:
        return list(samples)

    ratio = src_rate / float(dst_rate)
    out_len = max(1, int(round(len(samples) / ratio)))
    last_idx = len(samples) - 1
    out: list[float] = [0.0] * out_len

    for i in range(out_len):
        pos = i * ratio
        idx = int(pos)
        if idx >= last_idx:
            out[i] = samples[last_idx]
        else:
            frac = pos - idx
            out[i] = samples[idx] * (1.0 - frac) + samples[idx + 1] * frac
    return out


def floats_to_int16_bytes(samples: list[float]) -> bytes:
    arr = array("h", (max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples))
    return arr.tobytes()


def normalize_pcm16_bytes(pcm16: bytes, target_peak: float = 0.88, max_gain: float = 10.0) -> bytes:
    """Remove DC offset and boost quiet 16-bit mono PCM so speech APIs hear quiet mics clearly."""
    usable = len(pcm16) - (len(pcm16) % 2)
    if usable == 0:
        return b""
    arr = array("h")
    arr.frombytes(pcm16[:usable])
    if not arr:
        return b""

    mean = sum(arr) / len(arr)
    centered = [s - mean for s in arr]
    peak = max((abs(s) for s in centered), default=0.0) / 32768.0
    if peak <= 0.004:
        return pcm16[:usable]

    gain = min(max_gain, target_peak / peak)
    if gain <= 1.05:
        return pcm16[:usable]

    boosted = array(
        "h",
        (max(-32768, min(32767, int(round(s * gain)))) for s in centered),
    )
    return boosted.tobytes()


def encode_wav_16k_mono(
    raw_pcm: bytes,
    src_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
    sample_format: str = "int16",
    normalize: bool = False,
) -> bytes:
    """Convert raw captured PCM into a 16 kHz, 16-bit, mono RIFF WAV byte string."""
    if src_rate == TARGET_SAMPLE_RATE and channels == 1 and sample_format.lower() == "int16":
        usable = len(raw_pcm) - (len(raw_pcm) % 2)
        pcm16 = raw_pcm[:usable]
    else:
        floats = pcm_bytes_to_floats(raw_pcm, sample_format=sample_format, channels=channels)
        resampled = resample_linear(floats, src_rate=src_rate, dst_rate=TARGET_SAMPLE_RATE)
        pcm16 = floats_to_int16_bytes(resampled)

    if normalize:
        pcm16 = normalize_pcm16_bytes(pcm16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SAMPLE_RATE)
        wf.writeframes(pcm16)
    return buf.getvalue()


def make_silent_wav(duration_seconds: float = 1.0, sample_rate: int = TARGET_SAMPLE_RATE) -> bytes:
    """Create a short silent 16-bit mono WAV (useful for connection tests)."""
    frames = max(1, int(round(duration_seconds * sample_rate)))
    return encode_wav_16k_mono(b"\x00\x00" * frames, src_rate=sample_rate, channels=1, sample_format="int16")


def rms_level(raw_pcm: bytes, sample_format: str = "int16", channels: int = 1) -> float:
    """Return normalized RMS energy in [0.0, 1.0] for a raw PCM chunk."""
    if not raw_pcm:
        return 0.0

    fmt = sample_format.lower()
    if fmt == "int16":
        usable = len(raw_pcm) - (len(raw_pcm) % 2)
        if usable == 0:
            return 0.0
        count = usable // 2
        # Unpack quickly via array('h')
        arr = array("h")
        arr.frombytes(raw_pcm[:usable])
        sq = sum(s * s for s in arr)
        return min(1.0, math.sqrt(sq / count) / 32768.0)

    samples = pcm_bytes_to_floats(raw_pcm, sample_format=fmt, channels=channels)
    if not samples:
        return 0.0
    sq = sum(s * s for s in samples)
    return min(1.0, math.sqrt(sq / len(samples)))


class SilenceDetector:
    """Simple energy-based VAD that detects speech onset and trailing silence."""

    def __init__(
        self,
        threshold: float = 0.02,
        silence_seconds: float = 1.2,
        max_record_seconds: float = 12.0,
        no_speech_timeout_seconds: float = 5.0,
    ) -> None:
        self.threshold = threshold
        self.silence_seconds = silence_seconds
        self.max_record_seconds = max_record_seconds
        self.no_speech_timeout_seconds = no_speech_timeout_seconds
        self.reset()

    def reset(self) -> None:
        self.speech_started = False
        self.total_seconds = 0.0
        self.silence_elapsed = 0.0
        self.stop_reason: str | None = None

    def feed(self, rms: float, chunk_seconds: float) -> str | None:
        """Feed one chunk's RMS and duration. Returns stop reason or None to keep recording."""
        if self.stop_reason is not None:
            return self.stop_reason

        self.total_seconds += max(0.0, chunk_seconds)

        if rms >= self.threshold:
            self.speech_started = True
            self.silence_elapsed = 0.0
        elif self.speech_started:
            self.silence_elapsed += max(0.0, chunk_seconds)
            if self.silence_elapsed >= self.silence_seconds:
                self.stop_reason = "silence"
                return self.stop_reason

        if not self.speech_started and self.total_seconds >= self.no_speech_timeout_seconds:
            self.stop_reason = "no_speech"
            return self.stop_reason

        if self.total_seconds >= self.max_record_seconds:
            self.stop_reason = "max_duration"
            return self.stop_reason

        return None


def chunk_duration_seconds(
    byte_len: int,
    sample_rate: int,
    channels: int,
    sample_format: str = "int16",
) -> float:
    bytes_per_sample = {"uint8": 1, "int16": 2, "int32": 4, "float32": 4}.get(
        sample_format.lower(), 2
    )
    denom = max(1, sample_rate * max(1, channels) * bytes_per_sample)
    return byte_len / float(denom)
