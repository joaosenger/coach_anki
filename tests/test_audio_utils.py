from __future__ import annotations

import io
import math
import struct
import unittest
import wave

from addon.audio_utils import (
    SilenceDetector,
    TARGET_SAMPLE_RATE,
    chunk_duration_seconds,
    encode_wav_16k_mono,
    make_silent_wav,
    rms_level,
)


class TestAudioUtils(unittest.TestCase):
    def test_encode_wav_passthrough_16k_mono_int16(self) -> None:
        # 0.5 seconds of 440Hz sine wave at 16 kHz mono Int16
        n = TARGET_SAMPLE_RATE // 2
        pcm = struct.pack(
            f"<{n}h",
            *(int(16000 * math.sin(2 * math.pi * 440 * i / TARGET_SAMPLE_RATE)) for i in range(n)),
        )
        wav = encode_wav_16k_mono(pcm, src_rate=16000, channels=1, sample_format="int16")
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), n)

    def test_resample_48k_stereo_float32_to_16k_mono(self) -> None:
        # 0.25s at 48 kHz stereo float32 -> should become 4000 frames at 16 kHz mono int16
        src_rate = 48000
        frames = src_rate // 4
        raw = bytearray()
        for i in range(frames):
            val = 0.5 * math.sin(2 * math.pi * 300 * i / src_rate)
            raw.extend(struct.pack("<ff", val, val))
        wav = encode_wav_16k_mono(bytes(raw), src_rate=src_rate, channels=2, sample_format="float32")
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 4000)

    def test_make_silent_wav(self) -> None:
        wav = make_silent_wav(1.0)
        with wave.open(io.BytesIO(wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnframes(), 16000)
            self.assertEqual(rms_level(wf.readframes(16000)), 0.0)

    def test_rms_level(self) -> None:
        quiet = b"\x00\x00" * 100
        loud = struct.pack("<100h", *([16384] * 100))
        self.assertEqual(rms_level(quiet), 0.0)
        self.assertAlmostEqual(rms_level(loud), 0.5, places=2)

    def test_silence_detector_stops_after_speech_and_silence(self) -> None:
        vad = SilenceDetector(threshold=0.05, silence_seconds=1.0, max_record_seconds=10.0, no_speech_timeout_seconds=4.0)
        self.assertIsNone(vad.feed(0.01, 0.5))
        self.assertFalse(vad.speech_started)
        self.assertIsNone(vad.feed(0.20, 0.5))
        self.assertTrue(vad.speech_started)
        self.assertIsNone(vad.feed(0.01, 0.6))
        self.assertEqual(vad.feed(0.01, 0.5), "silence")

    def test_silence_detector_no_speech_timeout(self) -> None:
        vad = SilenceDetector(threshold=0.05, silence_seconds=1.0, max_record_seconds=10.0, no_speech_timeout_seconds=2.0)
        self.assertIsNone(vad.feed(0.01, 1.0))
        self.assertEqual(vad.feed(0.01, 1.0), "no_speech")

    def test_silence_detector_max_duration(self) -> None:
        vad = SilenceDetector(threshold=0.05, silence_seconds=1.0, max_record_seconds=3.0, no_speech_timeout_seconds=5.0)
        self.assertIsNone(vad.feed(0.3, 1.5))
        self.assertEqual(vad.feed(0.3, 1.6), "max_duration")

    def test_chunk_duration_seconds(self) -> None:
        self.assertAlmostEqual(chunk_duration_seconds(3200, 16000, 1, "int16"), 0.1, places=4)


if __name__ == "__main__":
    unittest.main()
