from __future__ import annotations

from typing import Any, Callable

from aqt import mw
from aqt.qt import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QKeySequence,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    qconnect,
)

from .config_model import DEFAULT_CONFIG, merge_with_defaults, parse_config
from .recorder import MicRecorder, list_audio_inputs
from .shortcuts import validate_shortcut
from .whisper_client import WhisperError, default_python_path, server_manager

_WHISPER_MODELS = [
    ("large-v3-turbo", "large-v3-turbo (Recomendado — RTX 5060 Ti, ~2 GB VRAM)"),
    ("distil-large-v3", "distil-large-v3 (Inglês muito rápido, ~1.8 GB VRAM)"),
    ("medium.en", "medium.en (Inglês leve, ~1.5 GB VRAM)"),
    ("small.en", "small.en (Ultra leve, ~0.5 GB VRAM)"),
    ("large-v3", "large-v3 (Máxima precisão, ~3.2 GB VRAM)"),
]

_DEVICES = [
    ("cuda", "cuda (GPU NVIDIA — RTX 5060 Ti)"),
    ("auto", "auto (GPU se disponível, senão CPU)"),
    ("cpu", "cpu (somente processador)"),
]

_COMPUTE_TYPES = [
    ("float16", "float16 (Máxima velocidade nos Tensor Cores)"),
    ("int8_float16", "int8_float16 (Menos VRAM, muito rápido)"),
    ("int8", "int8 (Para CPU ou economia máxima de VRAM)"),
]

_open_dialog_callback: Callable[[], None] | None = None


def set_open_settings_callback(cb: Callable[[], None]) -> None:
    global _open_dialog_callback
    _open_dialog_callback = cb


def open_settings_dialog() -> None:
    if _open_dialog_callback is not None:
        _open_dialog_callback()


class SettingsDialog(QDialog):
    def __init__(
        self,
        raw_config: dict[str, Any],
        on_save: Callable[[dict[str, Any]], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pronunciation Coach — Configurações (Whisper Local)")
        self.setMinimumWidth(560)

        self._raw = merge_with_defaults(raw_config)
        self._cfg = parse_config(self._raw)
        self._on_save = on_save
        self._test_recorder: MicRecorder | None = None
        self._testing_mic = False

        root = QVBoxLayout(self)
        tabs = QTabWidget(self)
        tabs.addTab(self._build_general_tab(), "Geral")
        tabs.addTab(self._build_whisper_tab(), "Whisper (GPU Local)")
        tabs.addTab(self._build_recording_tab(), "Gravação")
        tabs.addTab(self._build_scoring_tab(), "Sugestão")
        root.addWidget(tabs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        qconnect(buttons.accepted, self._handle_save)
        qconnect(buttons.rejected, self.reject)
        root.addWidget(buttons)

    # --- Tabs ---

    def _build_general_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QFormLayout(tab)

        self._enabled_chk = QCheckBox("Ativar Pronunciation Coach durante as revisões", tab)
        self._enabled_chk.setChecked(self._cfg.enabled)
        layout.addRow("", self._enabled_chk)

        shortcut_row = QHBoxLayout()
        self._shortcut_edit = QKeySequenceEdit(QKeySequence(self._cfg.retry_shortcut), tab)
        if hasattr(self._shortcut_edit, "setMaximumSequenceLength"):
            self._shortcut_edit.setMaximumSequenceLength(1)
        self._shortcut_edit.setToolTip("Clique aqui e aperte a combinação de teclas desejada")
        qconnect(self._shortcut_edit.keySequenceChanged, self._update_shortcut_status)
        shortcut_row.addWidget(self._shortcut_edit, 1)

        reset_btn = QPushButton("Restaurar padrão (Ctrl+R)", tab)
        qconnect(reset_btn.clicked, self._reset_shortcut)
        shortcut_row.addWidget(reset_btn)
        layout.addRow('Atalho "tentar de novo":', shortcut_row)

        self._shortcut_hint = QLabel("", tab)
        self._shortcut_hint.setWordWrap(True)
        layout.addRow("", self._shortcut_hint)
        self._update_shortcut_status()

        scope_label = QLabel(
            "Baralho ativo: somente o tipo de nota <b>Basic-53257</b> (campo <i>Front</i>). "
            "100% local e gratuito — nenhum áudio sai do seu PC.",
            tab,
        )
        scope_label.setWordWrap(True)
        layout.addRow("Escopo:", scope_label)

        return tab

    def _build_whisper_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QFormLayout(tab)

        self._model_combo = QComboBox(tab)
        self._model_combo.setEditable(True)
        found_model = False
        for val, label in _WHISPER_MODELS:
            self._model_combo.addItem(label, val)
            if val == self._cfg.whisper_model:
                self._model_combo.setCurrentIndex(self._model_combo.count() - 1)
                found_model = True
        if not found_model:
            self._model_combo.setCurrentText(self._cfg.whisper_model)
        layout.addRow("Modelo Whisper:", self._model_combo)

        self._device_combo = QComboBox(tab)
        for val, label in _DEVICES:
            self._device_combo.addItem(label, val)
            if val == self._cfg.whisper_device:
                self._device_combo.setCurrentIndex(self._device_combo.count() - 1)
        layout.addRow("Dispositivo:", self._device_combo)

        self._compute_combo = QComboBox(tab)
        for val, label in _COMPUTE_TYPES:
            self._compute_combo.addItem(label, val)
            if val == self._cfg.whisper_compute_type:
                self._compute_combo.setCurrentIndex(self._compute_combo.count() - 1)
        layout.addRow("Precisão (compute_type):", self._compute_combo)

        self._beam_spin = QSpinBox(tab)
        self._beam_spin.setRange(1, 5)
        self._beam_spin.setValue(self._cfg.whisper_beam_size)
        self._beam_spin.setToolTip("1 = menor latência na GPU (~100-200 ms); 2-3 = busca um pouco maior.")
        layout.addRow("Beam size:", self._beam_spin)

        self._port_spin = QSpinBox(tab)
        self._port_spin.setRange(1024, 65535)
        self._port_spin.setValue(self._cfg.server_port)
        layout.addRow("Porta local (127.0.0.1):", self._port_spin)

        self._autostart_chk = QCheckBox(
            "Iniciar servidor GPU automaticamente e encerrar ao fechar o Anki", tab
        )
        self._autostart_chk.setChecked(self._cfg.auto_start_server)
        layout.addRow("", self._autostart_chk)

        self._python_edit = QLineEdit(self._cfg.python_path, tab)
        self._python_edit.setPlaceholderText(f"Automático: {default_python_path()}")
        layout.addRow("Python do .venv:", self._python_edit)

        btn_row = QHBoxLayout()
        self._test_gpu_btn = QPushButton("Testar GPU / Servidor", tab)
        qconnect(self._test_gpu_btn.clicked, lambda: self._run_server_check(restart=False))
        btn_row.addWidget(self._test_gpu_btn)

        self._restart_btn = QPushButton("Reiniciar servidor", tab)
        qconnect(self._restart_btn.clicked, lambda: self._run_server_check(restart=True))
        btn_row.addWidget(self._restart_btn)
        layout.addRow("", btn_row)

        self._gpu_status = QLabel("", tab)
        self._gpu_status.setWordWrap(True)
        layout.addRow("Status:", self._gpu_status)

        return tab

    def _build_recording_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QFormLayout(tab)

        self._mic_combo = QComboBox(tab)
        self._mic_combo.addItem("Microfone padrão do Windows", "")
        selected_idx = 0
        try:
            for idx, (dev_id, desc) in enumerate(list_audio_inputs(), start=1):
                self._mic_combo.addItem(desc, dev_id)
                if dev_id == self._cfg.mic_device_id:
                    selected_idx = idx
        except Exception:
            pass
        self._mic_combo.setCurrentIndex(selected_idx)
        layout.addRow("Microfone:", self._mic_combo)

        mic_test_row = QHBoxLayout()
        self._test_mic_btn = QPushButton("Testar microfone", tab)
        qconnect(self._test_mic_btn.clicked, self._toggle_mic_test)
        mic_test_row.addWidget(self._test_mic_btn)

        self._mic_bar = QProgressBar(tab)
        self._mic_bar.setRange(0, 100)
        self._mic_bar.setValue(0)
        self._mic_bar.setTextVisible(False)
        mic_test_row.addWidget(self._mic_bar, 1)
        layout.addRow("Nível de entrada:", mic_test_row)

        self._silence_spin = QDoubleSpinBox(tab)
        self._silence_spin.setRange(0.4, 4.0)
        self._silence_spin.setSingleStep(0.1)
        self._silence_spin.setSuffix(" s")
        self._silence_spin.setValue(self._cfg.silence_seconds)
        layout.addRow("Silêncio para parar:", self._silence_spin)

        self._max_rec_spin = QDoubleSpinBox(tab)
        self._max_rec_spin.setRange(4.0, 25.0)
        self._max_rec_spin.setSingleStep(1.0)
        self._max_rec_spin.setSuffix(" s")
        self._max_rec_spin.setValue(self._cfg.max_record_seconds)
        layout.addRow("Duração máxima:", self._max_rec_spin)

        self._delay_spin = QSpinBox(tab)
        self._delay_spin.setRange(0, 2000)
        self._delay_spin.setSingleStep(50)
        self._delay_spin.setSuffix(" ms")
        self._delay_spin.setValue(self._cfg.start_delay_ms)
        layout.addRow("Atraso após o áudio:", self._delay_spin)

        self._vad_spin = QDoubleSpinBox(tab)
        self._vad_spin.setRange(0.005, 0.20)
        self._vad_spin.setDecimals(3)
        self._vad_spin.setSingleStep(0.005)
        self._vad_spin.setValue(self._cfg.vad_threshold)
        self._vad_spin.setToolTip(
            "Aumente se ruído de fundo impedir a parada; diminua se sua voz não for detectada."
        )
        layout.addRow("Sensibilidade (limiar VAD):", self._vad_spin)

        return tab

    def _build_scoring_tab(self) -> QWidget:
        tab = QWidget(self)
        layout = QFormLayout(tab)

        self._easy_spin = QSpinBox(tab)
        self._easy_spin.setRange(1, 100)
        self._easy_spin.setValue(self._cfg.thresholds.easy)
        layout.addRow("Nota mínima para Easy:", self._easy_spin)

        self._good_spin = QSpinBox(tab)
        self._good_spin.setRange(1, 100)
        self._good_spin.setValue(self._cfg.thresholds.good)
        layout.addRow("Nota mínima para Good:", self._good_spin)

        self._hard_spin = QSpinBox(tab)
        self._hard_spin.setRange(0, 100)
        self._hard_spin.setValue(self._cfg.thresholds.hard)
        layout.addRow("Nota mínima para Hard:", self._hard_spin)

        self._weight_spin = QSpinBox(tab)
        self._weight_spin.setRange(0, 100)
        self._weight_spin.setSuffix(" %")
        self._weight_spin.setValue(int(round(self._cfg.target_weight * 100)))
        self._weight_spin.setToolTip(
            "Quanto a nota da palavra destacada pesa na nota final (o restante é a frase inteira)."
        )
        layout.addRow("Peso da palavra destacada:", self._weight_spin)

        note = QLabel(
            "Abaixo da nota mínima de Hard (ou se você pular a palavra-alvo), a sugestão será <b>Again</b>.",
            tab,
        )
        note.setWordWrap(True)
        layout.addRow("", note)

        return tab

    # --- Handlers ---

    def _selected_model(self) -> str:
        idx = self._model_combo.currentIndex()
        txt = self._model_combo.currentText().strip()
        if idx >= 0 and self._model_combo.itemText(idx) == txt:
            data = self._model_combo.itemData(idx)
            if data:
                return str(data)
        return txt or "large-v3-turbo"

    def _draft_config(self) -> dict[str, Any]:
        updated = dict(self._raw)
        updated["enabled"] = self._enabled_chk.isChecked()
        updated["whisper_model"] = self._selected_model()
        updated["whisper_device"] = str(self._device_combo.currentData() or "cuda")
        updated["whisper_compute_type"] = str(self._compute_combo.currentData() or "float16")
        updated["whisper_beam_size"] = int(self._beam_spin.value())
        updated["server_port"] = int(self._port_spin.value())
        updated["auto_start_server"] = self._autostart_chk.isChecked()
        updated["python_path"] = self._python_edit.text().strip()
        updated["mic_device_id"] = str(self._mic_combo.currentData() or "")
        updated["silence_seconds"] = round(self._silence_spin.value(), 2)
        updated["max_record_seconds"] = round(self._max_rec_spin.value(), 1)
        updated["start_delay_ms"] = int(self._delay_spin.value())
        updated["vad_threshold"] = round(self._vad_spin.value(), 3)
        updated["thresholds"] = {
            "easy": self._easy_spin.value(),
            "good": self._good_spin.value(),
            "hard": self._hard_spin.value(),
        }
        updated["target_weight"] = round(self._weight_spin.value() / 100.0, 2)
        return updated

    def _run_server_check(self, restart: bool) -> None:
        cfg = parse_config(self._draft_config())
        self._test_gpu_btn.setEnabled(False)
        self._restart_btn.setEnabled(False)
        action = "Reiniciando e carregando" if restart else "Verificando / carregando"
        self._gpu_status.setText(
            f"⏳ {action} <b>{cfg.whisper_model}</b> em <b>{cfg.whisper_device}</b>… "
            "(na 1ª vez o modelo é baixado automaticamente)"
        )

        def task() -> dict[str, Any]:
            if restart:
                return server_manager.restart(cfg)
            return server_manager.ensure_running(cfg)

        def on_done(future: Any) -> None:
            self._test_gpu_btn.setEnabled(True)
            self._restart_btn.setEnabled(True)
            try:
                info = future.result()
                gpu = info.get("gpu_name") or info.get("device")
                load_s = info.get("load_seconds")
                load_txt = f" · carregado em {load_s}s" if load_s is not None else ""
                self._gpu_status.setText(
                    f"<span style='color:#15803d;'>✅ Pronto: <b>{gpu}</b> · "
                    f"{info.get('model')} ({info.get('compute_type')}){load_txt}</span>"
                )
            except WhisperError as exc:
                self._gpu_status.setText(f"<span style='color:#c62828;'>❌ {exc}</span>")
            except Exception as exc:
                self._gpu_status.setText(f"<span style='color:#c62828;'>❌ Erro: {exc}</span>")

        mw.taskman.run_in_background(task, on_done)

    def _current_shortcut_text(self) -> str:
        seq = self._shortcut_edit.keySequence()
        return seq.toString(QKeySequence.SequenceFormat.PortableText).strip()

    def _reset_shortcut(self) -> None:
        self._shortcut_edit.setKeySequence(QKeySequence(DEFAULT_CONFIG["retry_shortcut"]))
        self._update_shortcut_status()

    def _update_shortcut_status(self, *_args: Any) -> None:
        res = validate_shortcut(self._current_shortcut_text())
        if not res.ok:
            self._shortcut_hint.setText(f"<span style='color:#c62828;'>⚠️ {res.error}</span>")
        elif res.conflict_description:
            self._shortcut_hint.setText(
                f"<span style='color:#b45309;'>⚠️ Conflito com atalho do Anki: "
                f"<b>{res.normalized}</b> ({res.conflict_description}).</span>"
            )
        else:
            self._shortcut_hint.setText(
                f"<span style='color:#15803d;'>✓ Atalho válido: <b>{res.normalized}</b></span>"
            )

    def _toggle_mic_test(self) -> None:
        if self._testing_mic:
            self._stop_mic_test()
            return

        if self._test_recorder is None:
            self._test_recorder = MicRecorder(self)
            self._test_recorder.level.connect(self._on_test_mic_level)
            self._test_recorder.failed.connect(self._on_test_mic_failed)

        dev_id = str(self._mic_combo.currentData() or "")
        ok = self._test_recorder.start(device_id=dev_id, monitor_only=True)
        if ok:
            self._testing_mic = True
            self._test_mic_btn.setText("Parar teste")

    def _stop_mic_test(self) -> None:
        self._testing_mic = False
        self._test_mic_btn.setText("Testar microfone")
        self._mic_bar.setValue(0)
        if self._test_recorder is not None:
            self._test_recorder.cancel()

    def _on_test_mic_level(self, rms: float) -> None:
        val = max(0, min(100, int(round(rms * 500))))
        self._mic_bar.setValue(val)

    def _on_test_mic_failed(self, msg: str) -> None:
        self._stop_mic_test()
        QMessageBox.warning(self, "Microfone", msg)

    def _handle_save(self) -> None:
        validation = validate_shortcut(self._current_shortcut_text())
        if not validation.ok:
            QMessageBox.warning(self, "Atalho inválido", validation.error or "Atalho inválido.")
            return

        if validation.conflict_description:
            reply = QMessageBox.warning(
                self,
                "Conflito de atalho",
                f"O atalho '{validation.normalized}' já é usado pelo Anki "
                f"({validation.conflict_description}).\n\nDeseja usar mesmo assim?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        easy = self._easy_spin.value()
        good = self._good_spin.value()
        hard = self._hard_spin.value()
        if not (easy >= good >= hard):
            QMessageBox.warning(
                self,
                "Limites inválidos",
                "Os limites devem seguir a ordem: Easy ≥ Good ≥ Hard.",
            )
            return

        updated = self._draft_config()
        updated["retry_shortcut"] = validation.normalized

        self._stop_mic_test()
        self._on_save(updated)
        self.accept()

    def closeEvent(self, event: Any) -> None:
        self._stop_mic_test()
        super().closeEvent(event)

    def reject(self) -> None:
        self._stop_mic_test()
        super().reject()
