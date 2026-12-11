from __future__ import annotations

import atexit
from typing import Any

try:
    from aqt import gui_hooks, mw
    from aqt.qt import QAction, qconnect
    from aqt.reviewer import Reviewer
except ImportError:  # Allows importing pure-Python submodules in unit tests outside Anki
    mw = None  # type: ignore[assignment]


if mw is not None:
    from .config_model import CoachConfig, merge_with_defaults, parse_config
    from .controller import CoachController
    from .settings_dialog import SettingsDialog, set_open_settings_callback

    _ADDON_PACKAGE = mw.addonManager.addonFromModule(__name__)
    _controller: CoachController | None = None

    def _read_raw_config() -> dict[str, Any]:
        return merge_with_defaults(mw.addonManager.getConfig(__name__))

    def _get_config() -> CoachConfig:
        return parse_config(_read_raw_config())

    def _save_raw_config(updated: dict[str, Any]) -> None:
        mw.addonManager.writeConfig(__name__, updated)
        if _controller is not None:
            _controller.on_config_updated()
        _refresh_reviewer_shortcuts()

    def _refresh_reviewer_shortcuts() -> None:
        """Re-apply reviewer shortcuts immediately if a review session is currently active."""
        try:
            if mw and mw.state == "review" and mw.reviewer:
                mw.setStateShortcuts(mw.reviewer._shortcutKeys())
        except Exception:
            pass

    def _open_settings() -> None:
        dlg = SettingsDialog(
            raw_config=_read_raw_config(),
            on_save=_save_raw_config,
            parent=mw,
        )
        dlg.exec()

    def _on_webview_will_set_content(web_content: Any, context: Any) -> None:
        if not isinstance(context, Reviewer):
            return
        web_content.css.append(f"/_addons/{_ADDON_PACKAGE}/web/pc.css")
        web_content.js.append(f"/_addons/{_ADDON_PACKAGE}/web/pc.js")

    def _on_state_shortcuts_will_change(state: str, shortcuts: list[tuple[str, Any]]) -> None:
        if state != "review" or _controller is None:
            return
        cfg = _get_config()
        if cfg.enabled and cfg.retry_shortcut:
            shortcuts.append((cfg.retry_shortcut, _controller.retry))

    def _on_shutdown() -> None:
        if _controller is not None:
            _controller.shutdown()

    def _setup() -> None:
        global _controller
        mw.addonManager.setWebExports(__name__, r"web/.*\.(css|js)")

        _controller = CoachController(_get_config)

        gui_hooks.webview_will_set_content.append(_on_webview_will_set_content)
        gui_hooks.card_will_show.append(_controller.on_card_will_show)
        gui_hooks.reviewer_did_show_question.append(_controller.on_reviewer_did_show_question)
        gui_hooks.reviewer_did_show_answer.append(_controller.on_reviewer_did_show_answer)
        gui_hooks.reviewer_did_answer_card.append(_controller.on_reviewer_did_answer_card)
        gui_hooks.reviewer_will_end.append(_controller.on_reviewer_will_end)
        gui_hooks.av_player_did_end_playing.append(_controller.on_av_player_did_end_playing)
        gui_hooks.webview_did_receive_js_message.append(_controller.on_js_message)
        gui_hooks.state_shortcuts_will_change.append(_on_state_shortcuts_will_change)

        # Release GPU VRAM cleanly when Anki closes
        if hasattr(gui_hooks, "profile_will_close"):
            gui_hooks.profile_will_close.append(_on_shutdown)
        atexit.register(_on_shutdown)

        set_open_settings_callback(_open_settings)

        action = QAction("Pronunciation Coach…", mw)
        qconnect(action.triggered, _open_settings)
        mw.form.menuTools.addAction(action)
        mw.addonManager.setConfigAction(__name__, _open_settings)

    _setup()
