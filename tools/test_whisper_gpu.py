"""CLI benchmark & verification tool for the local RTX GPU Whisper server."""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from addon.audio_utils import make_silent_wav  # noqa: E402
from addon.config_model import parse_config  # noqa: E402
from addon.scoring import evaluate_report  # noqa: E402
from addon.whisper_client import WhisperError, assess_pronunciation, server_manager  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Test local GPU Whisper Pronunciation Coach")
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--wav", help="Optional 16kHz mono PCM WAV file to evaluate")
    parser.add_argument("--text", default="There was once a farmer and his wife.")
    parser.add_argument("--keep-running", action="store_true", help="Leave the background server running")
    args = parser.parse_args()

    cfg = parse_config(
        {
            "whisper_model": args.model,
            "whisper_device": args.device,
            "whisper_compute_type": args.compute_type,
            "server_port": args.port,
            "auto_start_server": True,
        }
    )

    try:
        health = server_manager.ensure_running(cfg)
        print("Server ready:", health)

        wav = open(args.wav, "rb").read() if args.wav else make_silent_wav(1.5)
        res = assess_pronunciation(wav, args.text, cfg)
        report = evaluate_report(res, [], [], cfg)
        print(
            f"Device: {res.device_info} | Model: {res.model_name} | "
            f"Inference: {res.elapsed_ms} ms | Status: {res.recognition_status}"
        )
        if res.recognized_text:
            print("Recognized:", res.recognized_text)
            for w in report.words:
                extra = f" (heard: {w.heard})" if w.heard and w.heard.lower() != w.word.lower() else ""
                print(f"  {w.word:<15} {w.accuracy:5.1f} [{w.status}]{extra}")
            print(f"Sugestão: {report.button} — {report.reason}")
        return 0
    except WhisperError as exc:
        print("Erro:", exc, file=sys.stderr)
        return 1
    finally:
        if not args.keep_running:
            server_manager.stop(args.port)


if __name__ == "__main__":
    raise SystemExit(main())
