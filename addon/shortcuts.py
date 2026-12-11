from __future__ import annotations

from dataclasses import dataclass

# Common built-in reviewer shortcuts in Anki Desktop
ANKI_REVIEWER_SHORTCUTS: dict[str, str] = {
    "Space": "Mostrar resposta / Good",
    "Return": "Mostrar resposta / Good",
    "Enter": "Mostrar resposta / Good",
    "1": "Botão Again",
    "2": "Botão Hard",
    "3": "Botão Good",
    "4": "Botão Easy",
    "R": "Repetir áudio do card",
    "F5": "Repetir áudio do card",
    "E": "Editar nota",
    "V": "Pausar/gravar áudio nativo",
    "Shift+V": "Reproduzir gravação nativa",
    "*": "Marcar nota",
    "=": "Enterrar nota",
    "-": "Enterrar card",
    "@": "Suspender card",
    "!": "Suspender nota",
    "O": "Opções do baralho",
    "I": "Informações do card",
    "Ctrl+Z": "Desfazer",
    "Ctrl+Delete": "Excluir nota",
    "Ctrl+1": "Bandeira vermelha",
    "Ctrl+2": "Bandeira laranja",
    "Ctrl+3": "Bandeira verde",
    "Ctrl+4": "Bandeira azul",
    "Shift+5": "Voltar 5s no áudio",
    "5": "Pausar áudio",
    "6": "Avançar 5s no áudio",
}

_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Meta")
_MODIFIER_ALIASES = {
    "ctrl": "Ctrl",
    "control": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "meta": "Meta",
    "cmd": "Meta",
    "win": "Meta",
}
_KEY_ALIASES = {
    " ": "Space",
    "space": "Space",
    "return": "Return",
    "enter": "Enter",
    "esc": "Esc",
    "escape": "Esc",
    "del": "Delete",
    "delete": "Delete",
    "backspace": "Backspace",
    "tab": "Tab",
    "ins": "Insert",
    "insert": "Insert",
    "pgup": "PgUp",
    "pgdown": "PgDown",
    "home": "Home",
    "end": "End",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
}


@dataclass(frozen=True)
class ShortcutValidation:
    ok: bool
    normalized: str
    error: str | None = None
    conflict_description: str | None = None


def normalize_shortcut(shortcut: str) -> str:
    """Normalize a single-chord shortcut string to Qt PortableText style (e.g. 'ctrl+r' -> 'Ctrl+R')."""
    text = (shortcut or "").strip()
    if not text:
        return ""

    # Preserve literal '+' if someone wrote "Ctrl++"
    parts: list[str] = []
    if text == "+":
        parts = ["+"]
    elif text.endswith("++"):
        prefix = text[:-2]
        parts = [p for p in prefix.split("+") if p] + ["+"]
    else:
        parts = [p.strip() for p in text.split("+") if p.strip()]

    mods: list[str] = []
    key: str | None = None
    for part in parts:
        low = part.lower()
        if low in _MODIFIER_ALIASES:
            canonical_mod = _MODIFIER_ALIASES[low]
            if canonical_mod not in mods:
                mods.append(canonical_mod)
        else:
            if key is not None:
                # Multiple non-modifier keys in one chord
                return text
            if low in _KEY_ALIASES:
                key = _KEY_ALIASES[low]
            elif len(part) == 1:
                key = part.upper()
            elif low.startswith("f") and low[1:].isdigit():
                key = "F" + low[1:]
            else:
                key = part[0].upper() + part[1:]

    if key is None:
        return ""

    ordered_mods = [m for m in _MODIFIER_ORDER if m in mods]
    return "+".join(ordered_mods + [key])


def validate_shortcut(shortcut: str) -> ShortcutValidation:
    raw = (shortcut or "").strip()
    if not raw:
        return ShortcutValidation(ok=False, normalized="", error="O atalho não pode ficar vazio.")

    # Reject multi-chord sequences like "Ctrl+K, Ctrl+R" (unless the key itself is literally ',')
    if "," in raw and raw != "," and not raw.endswith("+,"):
        return ShortcutValidation(
            ok=False,
            normalized="",
            error="Use apenas uma combinação de teclas (ex.: Ctrl+R), não uma sequência.",
        )

    normalized = normalize_shortcut(raw)
    if not normalized:
        return ShortcutValidation(
            ok=False,
            normalized="",
            error="Escolha pelo menos uma tecla principal além de Ctrl/Alt/Shift.",
        )

    conflict = ANKI_REVIEWER_SHORTCUTS.get(normalized)
    return ShortcutValidation(
        ok=True,
        normalized=normalized,
        error=None,
        conflict_description=conflict,
    )
