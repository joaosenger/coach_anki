from __future__ import annotations

from dataclasses import dataclass

from .aligner import AssessmentResult, WordAssessment
from .config_model import CoachConfig
from .text_extract import normalize_word


@dataclass(frozen=True)
class WordFeedback:
    word: str
    accuracy: float
    error_type: str
    status: str  # "good" | "warn" | "bad" | "omission" | "insertion"
    is_target: bool
    heard: str | None = None


@dataclass(frozen=True)
class EvaluationReport:
    button: str  # "Again" | "Hard" | "Good" | "Easy"
    reason: str
    combined_score: float
    pron_score: float
    accuracy: float
    fluency: float
    completeness: float
    recognized_text: str
    target_phrases: list[str]
    target_score: float | None
    words: list[WordFeedback]
    no_speech: bool = False
    elapsed_ms: float | None = None
    device_info: str = ""
    model_name: str = ""


def _match_target_indices(words: list[WordAssessment], target_words: list[str]) -> set[int]:
    """Identify indices in `words` that belong to the highlighted target words."""
    if not target_words or not words:
        return set()

    # Expand hyphenated target words the same way aligner expands reference words
    norm_targets: list[str] = []
    for tw in target_words:
        for part in tw.split("-"):
            n = normalize_word(part)
            if n:
                norm_targets.append(n)
    if not norm_targets:
        return set()

    non_insertions = [(idx, w.norm) for idx, w in enumerate(words) if w.error_type != "Insertion"]
    n_t = len(norm_targets)
    if n_t > 1 and len(non_insertions) >= n_t:
        for start in range(len(non_insertions) - n_t + 1):
            window = [non_insertions[start + k][1] for k in range(n_t)]
            if window == norm_targets:
                return {non_insertions[start + k][0] for k in range(n_t)}

    target_set = set(norm_targets)
    return {
        idx
        for idx, w in enumerate(words)
        if w.error_type != "Insertion" and w.norm in target_set
    }


def _classify_word(w: WordAssessment) -> str:
    if w.error_type == "Omission":
        return "omission"
    if w.error_type == "Insertion":
        return "insertion"
    if w.error_type == "Mispronunciation" or w.accuracy < 60:
        return "bad"
    if w.accuracy < 80:
        return "warn"
    return "good"


def evaluate_report(
    res: AssessmentResult,
    target_phrases: list[str],
    target_words: list[str],
    cfg: CoachConfig,
) -> EvaluationReport:
    if res.recognition_status != "Success" or not res.words:
        return EvaluationReport(
            button="Again",
            reason="Nenhuma fala reconhecida — tente repetir mais perto do microfone",
            combined_score=0.0,
            pron_score=0.0,
            accuracy=0.0,
            fluency=0.0,
            completeness=0.0,
            recognized_text="",
            target_phrases=list(target_phrases),
            target_score=None,
            words=[],
            no_speech=True,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
        )

    target_indices = _match_target_indices(res.words, target_words)

    feedback_words: list[WordFeedback] = []
    target_word_objs: list[WordAssessment] = []
    for idx, w in enumerate(res.words):
        is_target = idx in target_indices
        if is_target:
            target_word_objs.append(w)
        feedback_words.append(
            WordFeedback(
                word=w.word,
                accuracy=w.accuracy,
                error_type=w.error_type,
                status=_classify_word(w),
                is_target=is_target,
                heard=w.heard,
            )
        )

    target_score: float | None = None
    if target_word_objs:
        target_score = sum(w.accuracy for w in target_word_objs) / len(target_word_objs)

    if any(w.error_type == "Omission" for w in target_word_objs):
        return EvaluationReport(
            button="Again",
            reason="Você pulou a palavra-alvo",
            combined_score=min(res.pron_score, target_score or 0.0),
            pron_score=res.pron_score,
            accuracy=res.accuracy,
            fluency=res.fluency,
            completeness=res.completeness,
            recognized_text=res.recognized_text,
            target_phrases=list(target_phrases),
            target_score=target_score,
            words=feedback_words,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
        )

    if res.completeness < 50:
        return EvaluationReport(
            button="Again",
            reason="Boa parte da frase ficou faltando",
            combined_score=res.pron_score,
            pron_score=res.pron_score,
            accuracy=res.accuracy,
            fluency=res.fluency,
            completeness=res.completeness,
            recognized_text=res.recognized_text,
            target_phrases=list(target_phrases),
            target_score=target_score,
            words=feedback_words,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
        )

    weight = cfg.target_weight if target_score is not None else 0.0
    combined = (1.0 - weight) * res.pron_score + weight * (
        target_score if target_score is not None else res.pron_score
    )

    th = cfg.thresholds
    if combined >= th.easy:
        button = "Easy"
        reason = f"Pronúncia excelente ({combined:.0f}/100)"
    elif combined >= th.good:
        button = "Good"
        reason = f"Boa pronúncia ({combined:.0f}/100)"
    elif combined >= th.hard:
        button = "Hard"
        reason = f"Algumas palavras precisam de ajuste ({combined:.0f}/100)"
    else:
        button = "Again"
        reason = f"Vale praticar mais esta frase ({combined:.0f}/100)"

    return EvaluationReport(
        button=button,
        reason=reason,
        combined_score=combined,
        pron_score=res.pron_score,
        accuracy=res.accuracy,
        fluency=res.fluency,
        completeness=res.completeness,
        recognized_text=res.recognized_text,
        target_phrases=list(target_phrases),
        target_score=target_score,
        words=feedback_words,
        elapsed_ms=res.elapsed_ms,
        device_info=res.device_info,
        model_name=res.model_name,
    )
