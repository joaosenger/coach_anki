from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import html
import re

_SOUND_RE = re.compile(r"\[sound:[^\]]*\]", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")
_FG_COLOR_RE = re.compile(r"(?<![-\w])color\s*:\s*([^;]+)", re.IGNORECASE)
_RGB_RE = re.compile(
    r"rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)",
    re.IGNORECASE,
)
_HEX_RE = re.compile(r"^#([0-9a-f]{3}|[0-9a-f]{6})$", re.IGNORECASE)

_NEUTRAL_COLOR_NAMES = {
    "black",
    "white",
    "gray",
    "grey",
    "darkgray",
    "darkgrey",
    "lightgray",
    "lightgrey",
    "dimgray",
    "dimgrey",
    "silver",
    "transparent",
    "inherit",
    "initial",
    "currentcolor",
    "unset",
}

_BLOCK_TAGS = {"br", "div", "p", "li", "tr", "td", "th"}
_INLINE_EMPHASIS_TAGS = {"b", "strong", "i", "em"}


@dataclass(frozen=True)
class ExtractedCardText:
    sentence: str
    target_phrases: list[str]
    target_words: list[str]
    has_sound: bool


def normalize_word(word: str) -> str:
    """Normalize a word for matching between reference text and Azure results."""
    w = word.strip().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    w = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w)
    return w.lower()


def tokenize_words(text: str) -> list[str]:
    return [m.group(0) for m in _WORD_RE.finditer(text)]


def is_chromatic_css_color(color_value: str) -> bool:
    """Return True if CSS color is a real highlight color (not black/gray/white)."""
    val = color_value.strip().lower()
    if not val or val in _NEUTRAL_COLOR_NAMES:
        return False

    m = _RGB_RE.match(val)
    if m:
        r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None:
            try:
                if float(m.group(4)) <= 0.05:
                    return False
            except ValueError:
                pass
        return (max(r, g, b) - min(r, g, b)) >= 25

    m = _HEX_RE.match(val)
    if m:
        h = m.group(1)
        if len(h) == 3:
            r, g, b = int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16)
        else:
            r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (max(r, g, b) - min(r, g, b)) >= 25

    # Any other named CSS color (e.g. "blue", "teal", "crimson") is treated as chromatic
    return val.isalpha()


def _has_chromatic_color(attrs: list[tuple[str, str | None]]) -> bool:
    attr_map = {k.lower(): (v or "") for k, v in attrs}
    style = attr_map.get("style", "")
    if style:
        for match in _FG_COLOR_RE.finditer(style):
            if is_chromatic_css_color(match.group(1)):
                return True
    font_color = attr_map.get("color", "")
    if font_color and is_chromatic_css_color(font_color):
        return True
    return False


class _CardHTMLParser(HTMLParser):
    def __init__(self, explicit_tag: str | None = None) -> None:
        super().__init__(convert_charrefs=True)
        self.explicit_tag = explicit_tag.lower() if explicit_tag else None
        self.all_parts: list[str] = []

        # Track nested scopes for each highlight category
        self._color_depth = 0
        self._underline_depth = 0
        self._emphasis_depth = 0
        self._explicit_depth = 0

        self._color_buf: list[str] = []
        self._underline_buf: list[str] = []
        self._emphasis_buf: list[str] = []
        self._explicit_buf: list[str] = []

        self.color_phrases: list[str] = []
        self.underline_phrases: list[str] = []
        self.emphasis_phrases: list[str] = []
        self.explicit_phrases: list[str] = []

        self._stack: list[tuple[str, bool, bool, bool, bool]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in _BLOCK_TAGS:
            self.all_parts.append(" ")
            self._append_active(" ")

        is_color = t in ("span", "font") and _has_chromatic_color(attrs)
        is_u = t == "u"
        is_em = t in _INLINE_EMPHASIS_TAGS
        is_exp = self.explicit_tag is not None and t == self.explicit_tag

        if is_color:
            if self._color_depth == 0:
                self._color_buf = []
            self._color_depth += 1
        if is_u:
            if self._underline_depth == 0:
                self._underline_buf = []
            self._underline_depth += 1
        if is_em:
            if self._emphasis_depth == 0:
                self._emphasis_buf = []
            self._emphasis_depth += 1
        if is_exp:
            if self._explicit_depth == 0:
                self._explicit_buf = []
            self._explicit_depth += 1

        if t != "br":
            self._stack.append((t, is_color, is_u, is_em, is_exp))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _BLOCK_TAGS:
            self.all_parts.append(" ")
            self._append_active(" ")

        # Pop matching frame (tolerant of malformed HTML)
        for i in range(len(self._stack) - 1, -1, -1):
            if self._stack[i][0] == t:
                _, is_color, is_u, is_em, is_exp = self._stack.pop(i)
                if is_color:
                    self._color_depth -= 1
                    if self._color_depth == 0:
                        self._flush(self._color_buf, self.color_phrases)
                if is_u:
                    self._underline_depth -= 1
                    if self._underline_depth == 0:
                        self._flush(self._underline_buf, self.underline_phrases)
                if is_em:
                    self._emphasis_depth -= 1
                    if self._emphasis_depth == 0:
                        self._flush(self._emphasis_buf, self.emphasis_phrases)
                if is_exp:
                    self._explicit_depth -= 1
                    if self._explicit_depth == 0:
                        self._flush(self._explicit_buf, self.explicit_phrases)
                break

    def handle_data(self, data: str) -> None:
        if not data:
            return
        self.all_parts.append(data)
        self._append_active(data)

    def _append_active(self, text: str) -> None:
        if self._color_depth > 0:
            self._color_buf.append(text)
        if self._underline_depth > 0:
            self._underline_buf.append(text)
        if self._emphasis_depth > 0:
            self._emphasis_buf.append(text)
        if self._explicit_depth > 0:
            self._explicit_buf.append(text)

    @staticmethod
    def _flush(buf: list[str], out: list[str]) -> None:
        phrase = _clean_text("".join(buf))
        if phrase:
            out.append(phrase)

    def close(self) -> None:
        super().close()
        if self._color_depth > 0:
            self._flush(self._color_buf, self.color_phrases)
        if self._underline_depth > 0:
            self._flush(self._underline_buf, self.underline_phrases)
        if self._emphasis_depth > 0:
            self._flush(self._emphasis_buf, self.emphasis_phrases)
        if self._explicit_depth > 0:
            self._flush(self._explicit_buf, self.explicit_phrases)


def _clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = _SPACE_RE.sub(" ", text).strip()
    return text


def extract_card_text(raw_html: str, target_mode: str = "auto") -> ExtractedCardText:
    """Extract clean reference sentence and highlighted target words from an Anki field."""
    has_sound = bool(_SOUND_RE.search(raw_html or ""))
    without_sound = _SOUND_RE.sub(" ", raw_html or "")
    # Unescape entities like &nbsp; only via HTMLParser (which already handles them cleanly)
    mode = (target_mode or "auto").strip().lower()
    explicit_tag = mode if mode not in ("auto", "colored_span", "none") else None

    parser = _CardHTMLParser(explicit_tag=explicit_tag)
    parser.feed(without_sound)
    parser.close()

    sentence = _clean_text(html.unescape("".join(parser.all_parts)))
    all_words = tokenize_words(sentence)

    phrases: list[str] = []
    if mode == "none":
        phrases = []
    elif mode == "colored_span":
        phrases = parser.color_phrases
    elif explicit_tag is not None:
        phrases = parser.explicit_phrases
    else:
        # "auto": chromatic colored span > underline > partial bold/strong/italic
        if parser.color_phrases:
            phrases = parser.color_phrases
        elif parser.underline_phrases:
            phrases = parser.underline_phrases
        elif parser.emphasis_phrases:
            emph_words = [w for p in parser.emphasis_phrases for w in tokenize_words(p)]
            # Only treat bold/strong/italic as target highlight if it's a SUBSET of the sentence
            if emph_words and len(emph_words) < len(all_words):
                phrases = parser.emphasis_phrases

    target_words = [w for p in phrases for w in tokenize_words(p)]
    return ExtractedCardText(
        sentence=sentence,
        target_phrases=phrases,
        target_words=target_words,
        has_sound=has_sound,
    )
