from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any

from .text_extract import normalize_word, tokenize_words

# Common contraction / spelling equivalents so valid speech isn't unfairly penalized
_EQUIVALENT_FORMS: dict[str, str] = {
    "cannot": "can't",
    "gonna": "going",
    "wanna": "want",
    "ok": "okay",
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
}


@dataclass(frozen=True)
class SpokenWord:
    word: str
    probability: float
    start: float = 0.0
    end: float = 0.0

    @property
    def norm(self) -> str:
        return _canonical(self.word)


@dataclass(frozen=True)
class WordAssessment:
    word: str
    accuracy: float
    error_type: str  # "None" | "Mispronunciation" | "Omission" | "Insertion"
    heard: str | None = None
    probability: float | None = None

    @property
    def norm(self) -> str:
        return normalize_word(self.word)


@dataclass(frozen=True)
class AssessmentResult:
    recognition_status: str  # "Success" | "NoMatch"
    recognized_text: str
    pron_score: float
    accuracy: float
    fluency: float
    completeness: float
    words: list[WordAssessment]
    elapsed_ms: float | None = None
    device_info: str = ""
    model_name: str = ""


def _canonical(word: str) -> str:
    n = normalize_word(word)
    return _EQUIVALENT_FORMS.get(n, n)


def _expand_hyphenated_tokens(words: list[str]) -> list[str]:
    """Split hyphenated words (e.g. 'left-hand' -> ['left', 'hand']) for fair comparison."""
    out: list[str] = []
    for w in words:
        if "-" in w:
            parts = [p for p in w.split("-") if normalize_word(p)]
            if parts:
                out.extend(parts)
                continue
        if normalize_word(w):
            out.append(w)
    return out


def _expand_spoken(spoken_words: list[SpokenWord]) -> list[SpokenWord]:
    out: list[SpokenWord] = []
    for sw in spoken_words:
        # Whisper sometimes glues punctuation or hyphenated tokens into one word item
        tokens = tokenize_words(sw.word)
        expanded = _expand_hyphenated_tokens(tokens) if tokens else []
        for tok in expanded:
            out.append(
                SpokenWord(
                    word=tok,
                    probability=max(0.0, min(1.0, float(sw.probability))),
                    start=sw.start,
                    end=sw.end,
                )
            )
    return out


def _word_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _probability_to_score(prob: float) -> float:
    """Calibrate Whisper word probability [0..1] into an intuitive 0..100 pronunciation score."""
    p = max(0.0, min(1.0, prob))
    if p >= 0.85:
        # 0.85..1.00 -> 88..100
        return 88.0 + (p - 0.85) / 0.15 * 12.0
    if p >= 0.55:
        # 0.55..0.85 -> 68..88
        return 68.0 + (p - 0.55) / 0.30 * 20.0
    # 0.00..0.55 -> 30..68
    return 30.0 + (p / 0.55) * 38.0


def _compute_fluency(spoken: list[SpokenWord], insertions: int, ref_count: int) -> float:
    if not spoken:
        return 0.0
    score = 100.0
    # Penalize unusually long hesitations (> 0.65s gap between adjacent spoken words)
    for i in range(1, len(spoken)):
        gap = spoken[i].start - spoken[i - 1].end
        if gap > 0.65:
            score -= min(20.0, (gap - 0.65) * 18.0)
    # Penalize extra filler/inserted words
    if ref_count > 0 and insertions > 0:
        score -= min(25.0, (insertions / ref_count) * 35.0)
    return max(0.0, min(100.0, score))


def align_transcription(
    reference_text: str,
    recognized_text: str,
    spoken_words: list[SpokenWord],
    *,
    elapsed_ms: float | None = None,
    device_info: str = "",
    model_name: str = "",
) -> AssessmentResult:
    """Align Whisper transcribed words (with probabilities & timestamps) against reference_text."""
    ref_raw = _expand_hyphenated_tokens(tokenize_words(reference_text))
    hyp = _expand_spoken(spoken_words)

    if not hyp:
        return AssessmentResult(
            recognition_status="NoMatch",
            recognized_text="",
            pron_score=0.0,
            accuracy=0.0,
            fluency=0.0,
            completeness=0.0,
            words=[],
            elapsed_ms=elapsed_ms,
            device_info=device_info,
            model_name=model_name,
        )

    n = len(ref_raw)
    m = len(hyp)
    ref_norms = [_canonical(w) for w in ref_raw]
    hyp_norms = [w.norm for w in hyp]

    # Dynamic programming edit alignment with similarity-weighted substitution cost
    INF = 1e9
    dp = [[INF] * (m + 1) for _ in range(n + 1)]
    back: list[list[str]] = [[""] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + 1.0
        back[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + 1.0
        back[0][j] = "ins"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sim = _word_similarity(ref_norms[i - 1], hyp_norms[j - 1])
            if sim == 1.0:
                sub_cost = 0.0
                op = "eq"
            else:
                # Similar words prefer substitution (Mispronunciation) over del+ins (cost 2.0)
                sub_cost = 1.45 - 0.65 * sim
                op = "sub"

            c_diag = dp[i - 1][j - 1] + sub_cost
            c_del = dp[i - 1][j] + 1.0
            c_ins = dp[i][j - 1] + 1.0

            best = c_diag
            best_op = op
            if c_del < best:
                best = c_del
                best_op = "del"
            if c_ins < best:
                best = c_ins
                best_op = "ins"

            dp[i][j] = best
            back[i][j] = best_op

    # Backtrack
    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op in ("eq", "sub"):
            ops.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()

    aligned: list[WordAssessment] = []
    ref_scores: list[float] = []
    non_omitted = 0
    insertions = 0

    for op, ri, hj in ops:
        if op == "eq":
            sw = hyp[hj]
            score = _probability_to_score(sw.probability)
            err = "Mispronunciation" if score < 55.0 else "None"
            aligned.append(
                WordAssessment(
                    word=ref_raw[ri],
                    accuracy=score,
                    error_type=err,
                    heard=sw.word,
                    probability=sw.probability,
                )
            )
            ref_scores.append(score)
            non_omitted += 1
        elif op == "sub":
            sw = hyp[hj]
            sim = _word_similarity(ref_norms[ri], hyp_norms[hj])
            # Partial credit for very close words (e.g. minor ending/vowel slip), capped at 52
            score = min(52.0, max(10.0, sim * 55.0 * (0.5 + 0.5 * sw.probability)))
            aligned.append(
                WordAssessment(
                    word=ref_raw[ri],
                    accuracy=score,
                    error_type="Mispronunciation",
                    heard=sw.word,
                    probability=sw.probability,
                )
            )
            ref_scores.append(score)
            non_omitted += 1
        elif op == "del":
            aligned.append(
                WordAssessment(
                    word=ref_raw[ri],
                    accuracy=0.0,
                    error_type="Omission",
                    heard=None,
                    probability=0.0,
                )
            )
            ref_scores.append(0.0)
        else:
            sw = hyp[hj]
            insertions += 1
            aligned.append(
                WordAssessment(
                    word=sw.word,
                    accuracy=0.0,
                    error_type="Insertion",
                    heard=sw.word,
                    probability=sw.probability,
                )
            )

    accuracy = (sum(ref_scores) / len(ref_scores)) if ref_scores else 0.0
    completeness = (non_omitted / n * 100.0) if n > 0 else 0.0
    fluency = _compute_fluency(hyp, insertions=insertions, ref_count=n)
    pron_score = max(0.0, min(100.0, 0.60 * accuracy + 0.25 * completeness + 0.15 * fluency))

    return AssessmentResult(
        recognition_status="Success",
        recognized_text=recognized_text.strip(),
        pron_score=pron_score,
        accuracy=accuracy,
        fluency=fluency,
        completeness=completeness,
        words=aligned,
        elapsed_ms=elapsed_ms,
        device_info=device_info,
        model_name=model_name,
    )


def parse_whisper_server_payload(
    payload: dict[str, Any],
    reference_text: str,
) -> AssessmentResult:
    raw_words = payload.get("words") or []
    spoken: list[SpokenWord] = []
    for item in raw_words:
        w = str(item.get("word", "") or "").strip()
        if not w:
            continue
        spoken.append(
            SpokenWord(
                word=w,
                probability=float(item.get("probability", 0.85)),
                start=float(item.get("start", 0.0)),
                end=float(item.get("end", 0.0)),
            )
        )

    gpu_name = str(payload.get("gpu_name") or "")
    device = str(payload.get("device") or "")
    compute = str(payload.get("compute_type") or "")
    device_info = gpu_name if device == "cuda" and gpu_name else device.upper()
    if compute:
        device_info = f"{device_info} ({compute})" if device_info else compute

    elapsed_raw = payload.get("elapsed_ms")
    elapsed_ms = float(elapsed_raw) if elapsed_raw is not None else None

    return align_transcription(
        reference_text=reference_text,
        recognized_text=str(payload.get("text") or ""),
        spoken_words=spoken,
        elapsed_ms=elapsed_ms,
        device_info=device_info,
        model_name=str(payload.get("model") or ""),
    )
