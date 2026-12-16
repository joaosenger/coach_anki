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
    phonemes: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class EvaluationReport:
    button: str  # "Again" | "Hard" | "Good" | "Easy"
    verdict_level: str  # "perfect" | "good" | "almost" | "retry"
    verdict_title: str
    reason: str
    combined_score: float
    pron_score: float
    accuracy: float
    fluency: float
    completeness: float
    prosody: float | None
    matched_count: int
    near_count: int
    total_ref_words: int
    recognized_text: str
    target_phrases: list[str]
    target_score: float | None
    words: list[WordFeedback]
    no_speech: bool = False
    elapsed_ms: float | None = None
    device_info: str = ""
    model_name: str = ""
    provider: str = "whisper_local"


def _match_target_indices(words: list[WordAssessment], target_words: list[str]) -> set[int]:
    if not target_words or not words:
        return set()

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
    if w.error_type == "NearMatch":
        return "warn"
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
    total = res.total_ref_words or sum(1 for w in res.words if w.error_type != "Insertion")
    matched = res.matched_count or sum(1 for w in res.words if w.error_type == "None")
    near = res.near_count or sum(1 for w in res.words if w.error_type == "NearMatch")

    if res.recognition_status != "Success" or not res.words:
        return EvaluationReport(
            button="Again",
            verdict_level="retry",
            verdict_title="Não consegui ouvir",
            reason="Nenhuma fala reconhecida — tente repetir mais perto do microfone",
            combined_score=0.0,
            pron_score=0.0,
            accuracy=0.0,
            fluency=0.0,
            completeness=0.0,
            prosody=None,
            matched_count=0,
            near_count=0,
            total_ref_words=total,
            recognized_text="",
            target_phrases=list(target_phrases),
            target_score=None,
            words=[],
            no_speech=True,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
            provider=res.provider,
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
                phonemes=w.phonemes,
            )
        )

    target_score: float | None = None
    if target_word_objs:
        target_score = sum(w.accuracy for w in target_word_objs) / len(target_word_objs)

    count_label = (
        f"Nota {res.pron_score:.0f}/100" if res.provider == "azure" else f"{matched}/{total} palavras"
    )

    if any(w.error_type == "Omission" for w in target_word_objs):
        return EvaluationReport(
            button="Again",
            verdict_level="retry",
            verdict_title="Faltou a palavra destacada",
            reason=f"Você pulou a palavra-alvo ({count_label})",
            combined_score=min(res.pron_score, target_score or 0.0),
            pron_score=res.pron_score,
            accuracy=res.accuracy,
            fluency=res.fluency,
            completeness=res.completeness,
            prosody=res.prosody,
            matched_count=matched,
            near_count=near,
            total_ref_words=total,
            recognized_text=res.recognized_text,
            target_phrases=list(target_phrases),
            target_score=target_score,
            words=feedback_words,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
            provider=res.provider,
        )

    if res.completeness < 50:
        return EvaluationReport(
            button="Again",
            verdict_level="retry",
            verdict_title="Frase incompleta",
            reason=f"Boa parte da frase ficou faltando ({count_label})",
            combined_score=res.pron_score,
            pron_score=res.pron_score,
            accuracy=res.accuracy,
            fluency=res.fluency,
            completeness=res.completeness,
            prosody=res.prosody,
            matched_count=matched,
            near_count=near,
            total_ref_words=total,
            recognized_text=res.recognized_text,
            target_phrases=list(target_phrases),
            target_score=target_score,
            words=feedback_words,
            elapsed_ms=res.elapsed_ms,
            device_info=res.device_info,
            model_name=res.model_name,
            provider=res.provider,
        )

    weight = cfg.target_weight if target_score is not None else 0.0
    combined = (1.0 - weight) * res.pron_score + weight * (
        target_score if target_score is not None else res.pron_score
    )

    summary = f"{combined:.0f}/100" if res.provider == "azure" else f"{count_label} ({combined:.0f}%)"
    th = cfg.thresholds
    if combined >= th.easy:
        button = "Easy"
        verdict_level = "perfect"
        verdict_title = "Frase perfeita!" if matched == total else "Excelente!"
        reason = summary
    elif combined >= th.good:
        button = "Good"
        verdict_level = "good"
        verdict_title = "Muito bem!"
        reason = summary
    elif combined >= th.hard:
        button = "Hard"
        verdict_level = "almost"
        verdict_title = "Quase lá"
        reason = summary
    else:
        button = "Again"
        verdict_level = "retry"
        verdict_title = "Tente novamente"
        reason = summary

    return EvaluationReport(
        button=button,
        verdict_level=verdict_level,
        verdict_title=verdict_title,
        reason=reason,
        combined_score=combined,
        pron_score=res.pron_score,
        accuracy=res.accuracy,
        fluency=res.fluency,
        completeness=res.completeness,
        prosody=res.prosody,
        matched_count=matched,
        near_count=near,
        total_ref_words=total,
        recognized_text=res.recognized_text,
        target_phrases=list(target_phrases),
        target_score=target_score,
        words=feedback_words,
        elapsed_ms=res.elapsed_ms,
        device_info=res.device_info,
        model_name=res.model_name,
        provider=res.provider,
    )
