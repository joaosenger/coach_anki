from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import copy

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "provider": "whisper_local",  # "whisper_local" | "azure"
    "azure_key": "",
    "azure_region": "brazilsouth",
    "azure_language": "en-US",
    "whisper_model": "large-v3-turbo",
    "whisper_device": "cuda",
    "whisper_compute_type": "float16",
    "whisper_beam_size": 5,
    "server_port": 8765,
    "auto_start_server": True,
    "python_path": "",
    "language": "en",
    "note_types": {
        "Basic-53257": {
            "sentence_field": "Front",
            "target": "auto",
            "enabled": True,
        }
    },
    "silence_seconds": 1.5,
    "max_record_seconds": 12.0,
    "no_speech_timeout_seconds": 5.0,
    "start_delay_ms": 250,
    "vad_threshold": 0.007,
    "mic_device_id": "",
    "retry_shortcut": "Ctrl+R",
    "thresholds": {
        "easy": 90,
        "good": 75,
        "hard": 55,
    },
    "target_weight": 0.3,
}


@dataclass(frozen=True)
class NoteTypeRule:
    sentence_field: str = "Front"
    target: str = "auto"
    enabled: bool = True


@dataclass(frozen=True)
class Thresholds:
    easy: int = 90
    good: int = 75
    hard: int = 55


@dataclass(frozen=True)
class CoachConfig:
    enabled: bool = True
    provider: str = "whisper_local"
    azure_key: str = ""
    azure_region: str = "brazilsouth"
    azure_language: str = "en-US"
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "cuda"
    whisper_compute_type: str = "float16"
    whisper_beam_size: int = 5
    server_port: int = 8765
    auto_start_server: bool = True
    python_path: str = ""
    language: str = "en"
    note_types: dict[str, NoteTypeRule] = field(default_factory=dict)
    silence_seconds: float = 1.5
    max_record_seconds: float = 12.0
    no_speech_timeout_seconds: float = 5.0
    start_delay_ms: int = 250
    vad_threshold: float = 0.007
    mic_device_id: str = ""
    retry_shortcut: str = "Ctrl+R"
    thresholds: Thresholds = field(default_factory=Thresholds)
    target_weight: float = 0.3

    def rule_for_notetype(self, notetype_name: str) -> NoteTypeRule | None:
        rule = self.note_types.get(notetype_name)
        if rule is None or not rule.enabled:
            return None
        return rule


def merge_with_defaults(raw: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_CONFIG)
    if not isinstance(raw, dict):
        return merged

    for key, val in raw.items():
        if key == "thresholds" and isinstance(val, dict):
            merged["thresholds"].update(val)
        elif key == "note_types" and isinstance(val, dict):
            merged["note_types"] = copy.deepcopy(val)
        else:
            merged[key] = val
    return merged


def parse_config(raw: dict[str, Any] | None) -> CoachConfig:
    data = merge_with_defaults(raw)

    rules: dict[str, NoteTypeRule] = {}
    raw_nts = data.get("note_types") or {}
    if isinstance(raw_nts, dict):
        for name, item in raw_nts.items():
            if not isinstance(item, dict):
                continue
            rules[str(name)] = NoteTypeRule(
                sentence_field=str(item.get("sentence_field", "Front")),
                target=str(item.get("target", "auto")),
                enabled=bool(item.get("enabled", True)),
            )

    th_raw = data.get("thresholds") or {}
    easy = _clamp_int(th_raw.get("easy", 90), 1, 100)
    good = _clamp_int(th_raw.get("good", 75), 1, easy)
    hard = _clamp_int(th_raw.get("hard", 55), 0, good)

    provider = str(data.get("provider", "whisper_local") or "whisper_local").strip().lower()
    if provider not in ("whisper_local", "azure"):
        provider = "whisper_local"

    device = str(data.get("whisper_device", "cuda") or "cuda").strip().lower()
    if device not in ("cuda", "auto", "cpu"):
        device = "cuda"

    ctype = str(data.get("whisper_compute_type", "float16") or "float16").strip().lower()
    if ctype not in ("float16", "int8_float16", "int8", "float32"):
        ctype = "float16"

    return CoachConfig(
        enabled=bool(data.get("enabled", True)),
        provider=provider,
        azure_key=str(data.get("azure_key", "") or "").strip(),
        azure_region=str(data.get("azure_region", "brazilsouth") or "brazilsouth").strip(),
        azure_language=str(data.get("azure_language", "en-US") or "en-US").strip(),
        whisper_model=str(data.get("whisper_model", "large-v3-turbo") or "large-v3-turbo").strip(),
        whisper_device=device,
        whisper_compute_type=ctype,
        whisper_beam_size=_clamp_int(data.get("whisper_beam_size", 5), 1, 5),
        server_port=_clamp_int(data.get("server_port", 8765), 1024, 65535),
        auto_start_server=bool(data.get("auto_start_server", True)),
        python_path=str(data.get("python_path", "") or "").strip(),
        language=str(data.get("language", "en") or "en").strip(),
        note_types=rules,
        silence_seconds=_clamp_float(data.get("silence_seconds", 1.5), 0.3, 5.0),
        max_record_seconds=_clamp_float(data.get("max_record_seconds", 12.0), 3.0, 30.0),
        no_speech_timeout_seconds=_clamp_float(
            data.get("no_speech_timeout_seconds", 5.0), 1.5, 15.0
        ),
        start_delay_ms=_clamp_int(data.get("start_delay_ms", 250), 0, 3000),
        vad_threshold=_clamp_float(data.get("vad_threshold", 0.007), 0.001, 0.3),
        mic_device_id=str(data.get("mic_device_id", "") or ""),
        retry_shortcut=str(data.get("retry_shortcut", "Ctrl+R") or "Ctrl+R").strip(),
        thresholds=Thresholds(easy=easy, good=good, hard=hard),
        target_weight=_clamp_float(data.get("target_weight", 0.3), 0.0, 1.0),
    )


def _clamp_int(val: Any, lo: int, hi: int) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, n))


def _clamp_float(val: Any, lo: float, hi: float) -> float:
    try:
        n = float(val)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, n))
