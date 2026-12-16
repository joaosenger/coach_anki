from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from .text_extract import normalize_word, tokenize_words

# Number words so "5" and "five" always match
_NUMBER_MAP: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen",
    "14": "fourteen", "15": "fifteen", "16": "sixteen", "17": "seventeen",
    "18": "eighteen", "19": "nineteen", "20": "twenty", "30": "thirty",
    "40": "forty", "50": "fifty", "60": "sixty", "70": "seventy",
    "80": "eighty", "90": "ninety", "100": "hundred",
    "ok": "okay", "cannot": "can't",
}

# Common English homophones that sound identical in speech
_HOMOPHONE_GROUPS: list[tuple[str, ...]] = [
    ("there", "their", "they're"),
    ("to", "too", "two"),
    ("for", "four", "fore"),
    ("hear", "here"),
    ("know", "no"),
    ("new", "knew"),
    ("right", "write", "rite"),
    ("our", "hour", "are"),
    ("one", "won"),
    ("sun", "son"),
    ("buy", "by", "bye"),
    ("see", "sea"),
    ("be", "bee"),
    ("wait", "weight"),
    ("wear", "where"),
    ("weak", "week"),
    ("road", "rode"),
    ("tail", "tale"),
    ("threw", "through"),
    ("weather", "whether"),
    ("pair", "pear", "pare"),
    ("plain", "plane"),
    ("peace", "piece"),
    ("steal", "steel"),
    ("wood", "would"),
    ("meet", "meat"),
    ("break", "brake"),
    ("flower", "flour"),
    ("bare", "bear"),
    ("dear", "deer"),
    ("fair", "fare"),
    ("hair", "hare"),
    ("heal", "heel"),
    ("hole", "whole"),
    ("knight", "night"),
    ("knot", "not"),
    ("made", "maid"),
    ("mail", "male"),
    ("sail", "sale"),
    ("scene", "seen"),
    ("sent", "cent", "scent"),
    ("ate", "eight"),
    ("blue", "blew"),
    ("read", "red"),
    ("eye", "i"),
    ("hi", "high"),
    ("its", "it's"),
    ("whose", "who's"),
    ("your", "you're"),
    ("some", "sum"),
    ("stair", "stare"),
    ("suite", "sweet"),
    ("which", "witch"),
    ("aloud", "allowed"),
    ("board", "bored"),
    ("cell", "sell"),
    ("die", "dye"),
    ("guessed", "guest"),
    ("him", "hymn"),
    ("lessen", "lesson"),
    ("loan", "lone"),
    ("morning", "mourning"),
    ("none", "nun"),
    ("oar", "or", "ore"),
    ("passed", "past"),
    ("pause", "paws"),
    ("poor", "pour"),
    ("pray", "prey"),
    ("rain", "reign", "rein"),
    ("ring", "wring"),
    ("role", "roll"),
    ("root", "route"),
    ("seam", "seem"),
    ("sew", "so", "sow"),
    ("sight", "site", "cite"),
    ("sole", "soul"),
    ("throne", "thrown"),
    ("tide", "tied"),
    ("toe", "tow"),
    ("vain", "vein", "vane"),
    ("waist", "waste"),
    ("way", "weigh"),
    ("principle", "principal"),
    ("than", "then"),
    ("damming", "damning"),
]

_HOMOPHONE_CANONICAL: dict[str, str] = {}
for _grp in _HOMOPHONE_GROUPS:
    _rep = _grp[0]
    for _w in _grp:
        _HOMOPHONE_CANONICAL[_w] = _rep

# Two-word expansions mapped back to common contractions
_EXPANSION_TO_CONTRACTION: dict[tuple[str, str], str] = {
    ("i", "am"): "i'm",
    ("you", "are"): "you're",
    ("we", "are"): "we're",
    ("they", "are"): "they're",
    ("he", "is"): "he's",
    ("she", "is"): "she's",
    ("it", "is"): "it's",
    ("that", "is"): "that's",
    ("there", "is"): "there's",
    ("what", "is"): "what's",
    ("who", "is"): "who's",
    ("let", "us"): "let's",
    ("do", "not"): "don't",
    ("does", "not"): "doesn't",
    ("did", "not"): "didn't",
    ("can", "not"): "can't",
    ("will", "not"): "won't",
    ("would", "not"): "wouldn't",
    ("could", "not"): "couldn't",
    ("should", "not"): "shouldn't",
    ("is", "not"): "isn't",
    ("are", "not"): "aren't",
    ("was", "not"): "wasn't",
    ("were", "not"): "weren't",
    ("have", "not"): "haven't",
    ("has", "not"): "hasn't",
    ("had", "not"): "hadn't",
    ("i", "have"): "i've",
    ("you", "have"): "you've",
    ("we", "have"): "we've",
    ("they", "have"): "they've",
    ("i", "will"): "i'll",
    ("you", "will"): "you'll",
    ("he", "will"): "he'll",
    ("she", "will"): "she'll",
    ("we", "will"): "we'll",
    ("they", "will"): "they'll",
    ("i", "would"): "i'd",
    ("you", "would"): "you'd",
    ("he", "would"): "he'd",
    ("she", "would"): "she'd",
    ("we", "would"): "we'd",
    ("they", "would"): "they'd",
}

_CONTRACTION_TO_EXPANSION: dict[str, tuple[str, str]] = {
    v: k for k, v in _EXPANSION_TO_CONTRACTION.items()
}
_CONTRACTION_TO_EXPANSION["gonna"] = ("going", "to")
_CONTRACTION_TO_EXPANSION["wanna"] = ("want", "to")
_CONTRACTION_TO_EXPANSION["gotta"] = ("got", "to")


@dataclass(frozen=True)
class SpokenWord:
    word: str
    probability: float = 1.0
    start: float = 0.0
    end: float = 0.0

    @property
    def norm(self) -> str:
        return _canonical(self.word)


@dataclass(frozen=True)
class WordAssessment:
    word: str
    accuracy: float
    error_type: str  # "None" | "NearMatch" | "Mispronunciation" | "Omission" | "Insertion"
    heard: str | None = None
    probability: float | None = None
    phonemes: tuple[tuple[str, float], ...] = ()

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
    prosody: float | None = None
    matched_count: int = 0
    near_count: int = 0
    total_ref_words: int = 0
    elapsed_ms: float | None = None
    device_info: str = ""
    model_name: str = ""
    provider: str = "whisper_local"


def _canonical(word: str) -> str:
    n = normalize_word(word)
    n = _NUMBER_MAP.get(n, n)
    return n


def _are_words_equivalent(ref_norm: str, hyp_norm: str) -> bool:
    if not ref_norm or not hyp_norm:
        return False
    if ref_norm == hyp_norm:
        return True
    # Apostrophe-insensitive match (e.g. "jack's" == "jacks")
    if ref_norm.replace("'", "") == hyp_norm.replace("'", ""):
        return True
    # Homophone match (e.g. "there" == "their", "to" == "two")
    if _HOMOPHONE_CANONICAL.get(ref_norm) and (
        _HOMOPHONE_CANONICAL.get(ref_norm) == _HOMOPHONE_CANONICAL.get(hyp_norm)
    ):
        return True
    return False


def _expand_hyphenated_tokens(words: list[str]) -> list[str]:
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


def _reconcile_contractions(ref_norms: list[str], hyp: list[SpokenWord]) -> list[SpokenWord]:
    """Reconcile contractions in hyp to match the style used in ref (e.g. 'I am' <-> 'I'm')."""
    ref_set = set(ref_norms)
    ref_bigrams = {(ref_norms[i], ref_norms[i + 1]) for i in range(len(ref_norms) - 1)}

    # Pass 1: merge two spoken words into a contraction if reference has that contraction
    merged: list[SpokenWord] = []
    i = 0
    while i < len(hyp):
        if i + 1 < len(hyp):
            pair = (hyp[i].norm, hyp[i + 1].norm)
            contracted = _EXPANSION_TO_CONTRACTION.get(pair)
            if contracted and contracted in ref_set:
                merged.append(
                    SpokenWord(
                        word=contracted,
                        probability=min(hyp[i].probability, hyp[i + 1].probability),
                        start=hyp[i].start,
                        end=hyp[i + 1].end,
                    )
                )
                i += 2
                continue
        merged.append(hyp[i])
        i += 1

    # Pass 2: expand a spoken contraction if reference uses the expanded two-word form
    final: list[SpokenWord] = []
    for sw in merged:
        exp = _CONTRACTION_TO_EXPANSION.get(sw.norm)
        if exp and exp in ref_bigrams and sw.norm not in ref_set:
            final.append(SpokenWord(word=exp[0], probability=sw.probability, start=sw.start, end=sw.end))
            final.append(SpokenWord(word=exp[1], probability=sw.probability, start=sw.start, end=sw.end))
        else:
            final.append(sw)
    # Pass 3: reconcile compound words glued or split differently (e.g. "hydropower" <-> "hydro power")
    ref_compound_pairs = {
        (ref_norms[k] + ref_norms[k + 1]): (ref_norms[k], ref_norms[k + 1])
        for k in range(len(ref_norms) - 1)
    }
    split_compounds: list[SpokenWord] = []
    for sw in final:
        pair_match = ref_compound_pairs.get(sw.norm)
        if pair_match and sw.norm not in ref_set:
            split_compounds.append(SpokenWord(word=pair_match[0], probability=sw.probability, start=sw.start, end=sw.end))
            split_compounds.append(SpokenWord(word=pair_match[1], probability=sw.probability, start=sw.start, end=sw.end))
        else:
            split_compounds.append(sw)

    # Pass 4: merge two adjacent spoken words if their concatenation is a single word in ref
    glued_compounds: list[SpokenWord] = []
    i = 0
    while i < len(split_compounds):
        if i + 1 < len(split_compounds):
            combined = split_compounds[i].norm + split_compounds[i + 1].norm
            if combined in ref_set and split_compounds[i].norm not in ref_set:
                glued_compounds.append(
                    SpokenWord(
                        word=combined,
                        probability=min(split_compounds[i].probability, split_compounds[i + 1].probability),
                        start=split_compounds[i].start,
                        end=split_compounds[i + 1].end,
                    )
                )
                i += 2
                continue
        glued_compounds.append(split_compounds[i])
        i += 1
    return glued_compounds


def _word_similarity(a: str, b: str) -> float:
    if _are_words_equivalent(a, b):
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.replace("'", ""), b.replace("'", "")).ratio()


def align_transcription(
    reference_text: str,
    recognized_text: str,
    spoken_words: list[SpokenWord],
    *,
    elapsed_ms: float | None = None,
    device_info: str = "",
    model_name: str = "",
) -> AssessmentResult:
    """Duolingo-style word alignment: fair, clear match/near/miss scoring without punishing Whisper confidence."""
    ref_raw = _expand_hyphenated_tokens(tokenize_words(reference_text))
    hyp = _expand_spoken(spoken_words)

    if not hyp and recognized_text.strip():
        hyp = _expand_spoken([SpokenWord(word=t) for t in recognized_text.split() if t.strip()])

    if not hyp:
        return AssessmentResult(
            recognition_status="NoMatch",
            recognized_text="",
            pron_score=0.0,
            accuracy=0.0,
            fluency=0.0,
            completeness=0.0,
            words=[],
            matched_count=0,
            near_count=0,
            total_ref_words=len(ref_raw),
            elapsed_ms=elapsed_ms,
            device_info=device_info,
            model_name=model_name,
        )

    ref_norms = [_canonical(w) for w in ref_raw]
    hyp = _reconcile_contractions(ref_norms, hyp)
    hyp_norms = [w.norm for w in hyp]

    n = len(ref_raw)
    m = len(hyp)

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
    matched_count = 0
    near_count = 0
    non_omitted = 0

    for op, ri, hj in ops:
        if op == "eq":
            sw = hyp[hj]
            matched_count += 1
            non_omitted += 1
            aligned.append(
                WordAssessment(
                    word=ref_raw[ri],
                    accuracy=100.0,
                    error_type="None",
                    heard=sw.word,
                    probability=sw.probability,
                )
            )
            ref_scores.append(100.0)
        elif op == "sub":
            sw = hyp[hj]
            sim = _word_similarity(ref_norms[ri], hyp_norms[hj])
            non_omitted += 1
            # Close phonetic/morphological match (e.g. "pack" vs "packed", "student" vs "students")
            if sim >= 0.72 and len(ref_norms[ri]) >= 4:
                near_count += 1
                aligned.append(
                    WordAssessment(
                        word=ref_raw[ri],
                        accuracy=65.0,
                        error_type="NearMatch",
                        heard=sw.word,
                        probability=sw.probability,
                    )
                )
                ref_scores.append(65.0)
            else:
                aligned.append(
                    WordAssessment(
                        word=ref_raw[ri],
                        accuracy=0.0,
                        error_type="Mispronunciation",
                        heard=sw.word,
                        probability=sw.probability,
                    )
                )
                ref_scores.append(0.0)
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
    # In Duolingo style, pron_score directly reflects how cleanly the sentence matched
    pron_score = max(0.0, min(100.0, accuracy))

    return AssessmentResult(
        recognition_status="Success",
        recognized_text=recognized_text.strip(),
        pron_score=pron_score,
        accuracy=accuracy,
        fluency=100.0 if non_omitted == n else completeness,
        completeness=completeness,
        words=aligned,
        matched_count=matched_count,
        near_count=near_count,
        total_ref_words=n,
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
                probability=float(item.get("probability", 1.0)),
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
