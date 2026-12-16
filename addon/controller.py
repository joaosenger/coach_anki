from __future__ import annotations

import html
import json
import os
import tempfile
import time
from typing import Any, Callable

from aqt import mw
from aqt.qt import QTimer
from aqt.sound import av_player

from .azure_client import AzureError, assess_pronunciation_azure
from .config_model import CoachConfig, NoteTypeRule
from .recorder import MicRecorder
from .scoring import EvaluationReport, evaluate_report
from .text_extract import ExtractedCardText, extract_card_text
from .whisper_client import (
    AssessmentResult,
    WhisperError,
    assess_pronunciation,
    check_server_health,
    server_manager,
)


class CoachController:
    """Orchestrates recording, local GPU Whisper evaluation, and UI updates inside the Anki reviewer."""

    def __init__(self, get_config: Callable[[], CoachConfig]) -> None:
        self._get_config = get_config
        self._recorder = MicRecorder(mw)
        self._recorder.level.connect(self._on_mic_level)
        self._recorder.finished.connect(self._on_recording_finished)
        self._recorder.failed.connect(self._on_recording_failed)

        self._start_timer = QTimer(mw)
        self._start_timer.setSingleShot(True)
        self._start_timer.timeout.connect(self._begin_recording_if_ready)

        self._state: str = "idle"  # idle | waiting_audio | recording | evaluating | done | error
        self._session_token: int = 0
        self._current_card_id: int | None = None
        self._current_side: str = "question"  # question | answer
        self._current_extracted: ExtractedCardText | None = None
        self._last_level_ts: float = 0.0
        self._playing_own_audio: bool = False
        self._warmup_started: bool = False

        # Per-card cached state so results survive transitioning from Front -> Back
        self._reports: dict[int, EvaluationReport] = {}
        self._errors: dict[int, str] = {}
        self._last_wav_path = os.path.join(
            tempfile.gettempdir(), "anki_pronunciation_coach_last.wav"
        )
        self._last_wav_card_id: int | None = None

    # --- Helpers ---

    def _rule_for_card(self, card: Any) -> NoteTypeRule | None:
        cfg = self._get_config()
        if not cfg.enabled or card is None:
            return None
        try:
            note = card.note()
            notetype = note.note_type()
            nt_name = notetype["name"] if isinstance(notetype, dict) else getattr(notetype, "name", "")
        except Exception:
            return None
        return cfg.rule_for_notetype(str(nt_name))

    def _extract_for_card(self, card: Any, rule: NoteTypeRule) -> ExtractedCardText | None:
        try:
            note = card.note()
            if rule.sentence_field not in note:
                return None
            raw_field = note[rule.sentence_field]
        except Exception:
            return None
        extracted = extract_card_text(raw_field, target_mode=rule.target)
        if not extracted.sentence:
            return None
        return extracted

    def _is_anki_audio_playing(self) -> bool:
        try:
            if getattr(av_player, "current_player", None) is not None:
                return True
            queue = getattr(av_player, "audio_queue", None)
            if queue:
                return True
        except Exception:
            pass
        return False

    def _ensure_warmup_background(self) -> None:
        """Pre-load Whisper into GPU VRAM in the background when using the local provider."""
        if self._warmup_started:
            return
        cfg = self._get_config()
        if not cfg.enabled or cfg.provider != "whisper_local" or not cfg.auto_start_server:
            return
        self._warmup_started = True

        def _warm() -> None:
            try:
                server_manager.ensure_running(cfg, wait_ready_seconds=120.0)
            except Exception:
                self._warmup_started = False

        mw.taskman.run_in_background(_warm)

    def _eval_js(self, js: str) -> None:
        try:
            if mw and mw.state == "review" and mw.reviewer and mw.reviewer.web:
                mw.reviewer.web.eval(js)
        except Exception:
            pass

    def _push_ui_state(self, state: str, message: str = "") -> None:
        cfg = self._get_config()
        payload = json.dumps(
            {
                "state": state,
                "message": message,
                "shortcut": cfg.retry_shortcut,
                "side": self._current_side,
            },
            ensure_ascii=False,
        )
        self._eval_js(f"window.pcSetState && window.pcSetState({payload});")

    def _push_ui_report(self, report: EvaluationReport, show_suggestion: bool) -> None:
        cfg = self._get_config()
        has_replay = (
            self._last_wav_card_id == self._current_card_id
            and os.path.exists(self._last_wav_path)
        )
        payload = json.dumps(
            _serialize_report(
                report,
                shortcut=cfg.retry_shortcut,
                show_suggestion=show_suggestion,
                has_replay=has_replay,
            ),
            ensure_ascii=False,
        )
        self._eval_js(f"window.pcRenderReport && window.pcRenderReport({payload});")

    def _panel_placeholder_html(self, card_id: int, is_answer: bool) -> str:
        cfg = self._get_config()
        shortcut_esc = html.escape(cfg.retry_shortcut)
        if is_answer:
            report = self._reports.get(card_id)
            if report is not None:
                has_replay = (
                    self._last_wav_card_id == card_id
                    and os.path.exists(self._last_wav_path)
                )
                data_json = html.escape(
                    json.dumps(
                        _serialize_report(
                            report,
                            shortcut=cfg.retry_shortcut,
                            show_suggestion=True,
                            has_replay=has_replay,
                        ),
                        ensure_ascii=False,
                    )
                )
                return (
                    f'<div id="pc-panel" class="pc-panel" data-initial-report="{data_json}" '
                    f'data-shortcut="{shortcut_esc}" data-side="answer"></div>'
                )
            err = self._errors.get(card_id)
            if err:
                err_esc = html.escape(err)
                return (
                    f'<div id="pc-panel" class="pc-panel" data-initial-error="{err_esc}" '
                    f'data-shortcut="{shortcut_esc}" data-side="answer"></div>'
                )
            if self._state == "evaluating" and self._current_card_id == card_id:
                return (
                    f'<div id="pc-panel" class="pc-panel" data-initial-state="evaluating" '
                    f'data-shortcut="{shortcut_esc}" data-side="answer"></div>'
                )
            return (
                f'<div id="pc-panel" class="pc-panel" data-initial-state="idle" '
                f'data-shortcut="{shortcut_esc}" data-side="answer"></div>'
            )

        return (
            f'<div id="pc-panel" class="pc-panel" data-initial-state="waiting" '
            f'data-shortcut="{shortcut_esc}" data-side="question"></div>'
        )

    # --- Anki Hook Callbacks ---

    def on_card_will_show(self, text: str, card: Any, kind: str) -> str:
        if kind not in ("reviewQuestion", "reviewAnswer"):
            return text
        rule = self._rule_for_card(card)
        if rule is None:
            return text
        extracted = self._extract_for_card(card, rule)
        if extracted is None:
            return text

        panel = self._panel_placeholder_html(card.id, is_answer=(kind == "reviewAnswer"))
        return f"{text}\n{panel}"

    def on_reviewer_did_show_question(self, card: Any) -> None:
        self._cancel_active()
        self._current_side = "question"

        rule = self._rule_for_card(card)
        if rule is None:
            self._current_card_id = None
            self._current_extracted = None
            self._state = "idle"
            return

        extracted = self._extract_for_card(card, rule)
        if extracted is None:
            self._current_card_id = None
            self._current_extracted = None
            self._state = "idle"
            return

        # Pre-warm GPU Whisper server in background immediately so inference is instant
        self._ensure_warmup_background()

        self._current_card_id = card.id
        self._current_extracted = extracted
        self._reports.pop(card.id, None)
        self._errors.pop(card.id, None)
        self._session_token += 1

        cfg = self._get_config()
        self._state = "waiting_audio"
        if extracted.has_sound or self._is_anki_audio_playing():
            self._push_ui_state("waiting", "Aguardando áudio da frase terminar…")
            QTimer.singleShot(
                max(600, cfg.start_delay_ms + 300),
                lambda tok=self._session_token: self._fallback_start_if_silent(tok),
            )
        else:
            self._schedule_recording(cfg.start_delay_ms)

    def on_av_player_did_end_playing(self, *args: Any) -> None:
        if self._playing_own_audio:
            self._playing_own_audio = False
            return

        if (
            self._state == "waiting_audio"
            and self._current_side == "question"
            and self._current_card_id is not None
        ):
            cfg = self._get_config()
            self._schedule_recording(cfg.start_delay_ms)

    def on_reviewer_did_show_answer(self, card: Any) -> None:
        self._current_side = "answer"
        if card is None or card.id != self._current_card_id:
            return

        if self._state == "recording":
            if self._recorder.speech_detected:
                self._recorder.stop(reason="show_answer")
            else:
                self._cancel_active()
                self._state = "idle"
                self._push_ui_state("idle", "")
            return

        if self._state == "waiting_audio":
            self._start_timer.stop()
            self._state = "idle"
            self._push_ui_state("idle", "")
            return

        report = self._reports.get(card.id)
        if report is not None:
            self._push_ui_report(report, show_suggestion=True)
        elif self._state == "evaluating":
            cfg = self._get_config()
            label = (
                "Avaliando no Azure…"
                if cfg.provider == "azure"
                else "Avaliando na GPU (Whisper local)…"
            )
            self._push_ui_state("evaluating", label)

    def on_reviewer_did_answer_card(self, reviewer: Any, card: Any, ease: int) -> None:
        self._cancel_active()
        if card is not None:
            self._reports.pop(card.id, None)
            self._errors.pop(card.id, None)
        self._state = "idle"

    def on_reviewer_will_end(self) -> None:
        self._cancel_active()
        self._current_card_id = None
        self._current_extracted = None
        self._reports.clear()
        self._errors.clear()
        self._state = "idle"

    def on_js_message(self, handled: tuple[bool, Any], message: str, context: Any) -> tuple[bool, Any]:
        if message == "pc:retry":
            self.retry()
            return (True, None)
        if message == "pc:stop":
            self.stop_recording_now()
            return (True, None)
        if message == "pc:replay":
            self.replay_last_recording()
            return (True, None)
        if message == "pc:settings":
            from .settings_dialog import open_settings_dialog
            open_settings_dialog()
            return (True, None)
        return handled

    def on_config_updated(self) -> None:
        cfg = self._get_config()
        payload = json.dumps({"shortcut": cfg.retry_shortcut}, ensure_ascii=False)
        self._eval_js(f"window.pcUpdateShortcut && window.pcUpdateShortcut({payload});")
        self._warmup_started = False
        # Release GPU VRAM immediately if user switched away from local Whisper to Azure
        if cfg.provider != "whisper_local":
            try:
                server_manager.stop(cfg.server_port)
            except Exception:
                pass

    def shutdown(self) -> None:
        self._cancel_active()
        try:
            server_manager.stop()
        except Exception:
            pass

    # --- User Actions ---

    def retry(self) -> None:
        if mw is None or mw.state != "review" or mw.reviewer is None:
            return
        card = mw.reviewer.card
        if card is None:
            return
        rule = self._rule_for_card(card)
        if rule is None:
            return
        extracted = self._extract_for_card(card, rule)
        if extracted is None:
            return

        self._cancel_active()
        self._current_card_id = card.id
        self._current_extracted = extracted
        self._reports.pop(card.id, None)
        self._errors.pop(card.id, None)
        self._session_token += 1

        try:
            av_player.stop_and_clear_queue()
        except Exception:
            try:
                av_player.stop()
            except Exception:
                pass

        self._schedule_recording(120)

    def stop_recording_now(self) -> None:
        if self._state == "recording":
            self._recorder.stop(reason="manual")

    def replay_last_recording(self) -> None:
        if (
            self._last_wav_card_id == self._current_card_id
            and os.path.exists(self._last_wav_path)
        ):
            self._playing_own_audio = True
            try:
                av_player.play_file(self._last_wav_path)
            except Exception:
                self._playing_own_audio = False

    # --- Internal Recording & Evaluation Flow ---

    def _fallback_start_if_silent(self, token: int) -> None:
        if token != self._session_token or self._state != "waiting_audio":
            return
        if not self._is_anki_audio_playing():
            self._begin_recording_if_ready()

    def _schedule_recording(self, delay_ms: int) -> None:
        self._start_timer.stop()
        self._start_timer.start(max(0, int(delay_ms)))

    def _begin_recording_if_ready(self) -> None:
        if self._current_card_id is None or self._current_extracted is None:
            return
        if mw is None or mw.state != "review":
            return
        if self._is_anki_audio_playing():
            self._schedule_recording(150)
            return

        cfg = self._get_config()
        started = self._recorder.start(
            device_id=cfg.mic_device_id,
            vad_threshold=cfg.vad_threshold,
            silence_seconds=cfg.silence_seconds,
            max_record_seconds=cfg.max_record_seconds,
            no_speech_timeout_seconds=cfg.no_speech_timeout_seconds,
            monitor_only=False,
        )
        if started:
            self._state = "recording"
            self._push_ui_state("listening", "Ouvindo… repita a frase")

    def _on_mic_level(self, rms: float) -> None:
        if self._state != "recording":
            return
        now = time.monotonic()
        if now - self._last_level_ts < 0.06:
            return
        self._last_level_ts = now
        scaled = min(1.0, rms * 6.0)
        self._eval_js(f"window.pcSetLevel && window.pcSetLevel({scaled:.3f});")

    def _on_recording_failed(self, err_msg: str) -> None:
        self._state = "error"
        if self._current_card_id is not None:
            self._errors[self._current_card_id] = err_msg
        self._push_ui_state("error", err_msg)

    def _on_recording_finished(self, wav_bytes: bytes, reason: str) -> None:
        card_id = self._current_card_id
        extracted = self._current_extracted
        token = self._session_token

        if card_id is None or extracted is None:
            self._state = "idle"
            return

        if reason == "no_speech" or not wav_bytes:
            self._state = "error"
            msg = "Nenhuma voz detectada. Aperte o atalho para tentar novamente."
            self._errors[card_id] = msg
            self._push_ui_state("error", msg)
            return

        try:
            with open(self._last_wav_path, "wb") as f:
                f.write(wav_bytes)
            self._last_wav_card_id = card_id
        except Exception:
            self._last_wav_card_id = None

        cfg = self._get_config()
        self._state = "evaluating"
        if cfg.provider == "azure":
            self._push_ui_state("evaluating", "Avaliando no Azure Pronunciation Assessment…")
        else:
            health = check_server_health(cfg.server_port, timeout=0.25)
            if health is None or health.get("status") != "ready":
                self._push_ui_state(
                    "evaluating",
                    f"Carregando Whisper ({cfg.whisper_model}) na GPU… (só na 1ª vez)",
                )
            else:
                self._push_ui_state("evaluating", "Avaliando na GPU (Whisper local)…")

        def task() -> EvaluationReport:
            if cfg.provider == "azure":
                res: AssessmentResult = assess_pronunciation_azure(
                    wav_bytes=wav_bytes,
                    reference_text=extracted.sentence,
                    azure_key=cfg.azure_key,
                    azure_region=cfg.azure_region,
                    language=cfg.azure_language,
                )
            else:
                res = assess_pronunciation(
                    wav_bytes=wav_bytes,
                    reference_text=extracted.sentence,
                    cfg=cfg,
                )
            return evaluate_report(
                res=res,
                target_phrases=extracted.target_phrases,
                target_words=extracted.target_words,
                cfg=cfg,
            )

        def on_done(future: Any) -> None:
            if token != self._session_token or card_id != self._current_card_id:
                return
            try:
                report: EvaluationReport = future.result()
            except (WhisperError, AzureError) as exc:
                self._state = "error"
                msg = str(exc)
                self._errors[card_id] = msg
                self._push_ui_state("error", msg)
                return
            except Exception as exc:
                self._state = "error"
                msg = f"Erro inesperado ao avaliar: {exc}"
                self._errors[card_id] = msg
                self._push_ui_state("error", msg)
                return

            self._state = "done"
            self._reports[card_id] = report
            self._errors.pop(card_id, None)
            self._push_ui_report(report, show_suggestion=(self._current_side == "answer"))

        mw.taskman.run_in_background(task, on_done)

    def _cancel_active(self) -> None:
        self._start_timer.stop()
        self._recorder.cancel()


def _serialize_report(
    report: EvaluationReport,
    *,
    shortcut: str,
    show_suggestion: bool,
    has_replay: bool,
) -> dict[str, Any]:
    return {
        "button": report.button,
        "verdict_level": report.verdict_level,
        "verdict_title": report.verdict_title,
        "reason": report.reason,
        "combined_score": round(report.combined_score),
        "pron_score": round(report.pron_score),
        "accuracy": round(report.accuracy),
        "fluency": round(report.fluency),
        "completeness": round(report.completeness),
        "prosody": round(report.prosody) if report.prosody is not None else None,
        "matched_count": report.matched_count,
        "near_count": report.near_count,
        "total_ref_words": report.total_ref_words,
        "recognized_text": report.recognized_text,
        "target_phrases": report.target_phrases,
        "target_score": round(report.target_score) if report.target_score is not None else None,
        "no_speech": report.no_speech,
        "elapsed_ms": round(report.elapsed_ms) if report.elapsed_ms is not None else None,
        "device_info": report.device_info,
        "model_name": report.model_name,
        "provider": report.provider,
        "shortcut": shortcut,
        "show_suggestion": show_suggestion,
        "has_replay": has_replay,
        "words": [
            {
                "word": w.word,
                "accuracy": round(w.accuracy),
                "error_type": w.error_type,
                "status": w.status,
                "is_target": w.is_target,
                "heard": w.heard,
                "phonemes": [[p, round(s)] for p, s in w.phonemes],
            }
            for w in report.words
        ],
    }
