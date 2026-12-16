from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from typing import Any

from .aligner import AssessmentResult, WordAssessment
from .audio_utils import make_silent_wav, normalize_pcm16_bytes


class AzureError(Exception):
    """User-friendly error raised when Azure Pronunciation Assessment fails."""


def normalize_azure_locale(language: str) -> str:
    lang = (language or "").strip()
    if not lang or lang.lower() == "en":
        return "en-US"
    if "-" not in lang and len(lang) == 2:
        return f"{lang.lower()}-{lang.upper()}"
    return lang


def build_assessment_header(reference_text: str) -> str:
    params = {
        "ReferenceText": reference_text,
        "GradingSystem": "HundredMark",
        "Granularity": "Phoneme",
        "Dimension": "Comprehensive",
        "EnableMiscue": True,
        "EnableProsodyAssessment": True,
    }
    raw = json.dumps(params, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(raw).decode("ascii")


def build_endpoint_url(region: str, language: str = "en-US") -> str:
    clean_region = region.strip().lower()
    if not clean_region:
        raise AzureError("Região da Azure não configurada.")
    locale = normalize_azure_locale(language)
    query = urllib.parse.urlencode({"language": locale, "format": "detailed"})
    return (
        f"https://{clean_region}.stt.speech.microsoft.com"
        f"/speech/recognition/conversation/cognitiveservices/v1?{query}"
    )


def _normalize_wav_gain(wav_bytes: bytes) -> bytes:
    """Boost quiet 16-bit mono WAV files before sending to Azure."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if ch != 1 or sw != 2 or not frames:
            return wav_bytes
        boosted = normalize_pcm16_bytes(frames)
        if boosted == frames:
            return wav_bytes
        out = io.BytesIO()
        with wave.open(out, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(rate)
            wf.writeframes(boosted)
        return out.getvalue()
    except Exception:
        return wav_bytes


def parse_azure_response(
    payload: dict[str, Any],
    *,
    elapsed_ms: float | None = None,
    region: str = "",
) -> AssessmentResult:
    status = str(payload.get("RecognitionStatus", "") or "")
    device_label = f"Azure Speech ({region})" if region else "Azure Speech"

    if status != "Success":
        if status in ("NoMatch", "InitialSilenceTimeout", "BabbleTimeout"):
            return AssessmentResult(
                recognition_status=status,
                recognized_text="",
                pron_score=0.0,
                accuracy=0.0,
                fluency=0.0,
                completeness=0.0,
                prosody=None,
                words=[],
                elapsed_ms=elapsed_ms,
                device_info=device_label,
                model_name="Pronunciation Assessment",
                provider="azure",
            )
        raise AzureError(f"Azure retornou status inesperado: {status or 'desconhecido'}.")

    nbest = payload.get("NBest") or []
    if not nbest:
        return AssessmentResult(
            recognition_status="NoMatch",
            recognized_text="",
            pron_score=0.0,
            accuracy=0.0,
            fluency=0.0,
            completeness=0.0,
            prosody=None,
            words=[],
            elapsed_ms=elapsed_ms,
            device_info=device_label,
            model_name="Pronunciation Assessment",
            provider="azure",
        )

    best = nbest[0]
    pa = best.get("PronunciationAssessment") or best

    pron = _to_float(pa.get("PronScore", best.get("PronScore", 0.0)))
    accuracy = _to_float(pa.get("AccuracyScore", best.get("AccuracyScore", 0.0)))
    fluency = _to_float(pa.get("FluencyScore", best.get("FluencyScore", 0.0)))
    completeness = _to_float(pa.get("CompletenessScore", best.get("CompletenessScore", 0.0)))
    prosody_raw = pa.get("ProsodyScore", best.get("ProsodyScore"))
    prosody = _to_float(prosody_raw) if prosody_raw is not None else None

    words: list[WordAssessment] = []
    matched = 0
    near = 0
    total_ref = 0

    for w in best.get("Words") or []:
        wpa = w.get("PronunciationAssessment") or w
        word_text = str(w.get("Word", "") or "")
        w_acc = _to_float(wpa.get("AccuracyScore", w.get("AccuracyScore", 0.0)))
        err_type = str(wpa.get("ErrorType", w.get("ErrorType", "None")) or "None")

        phonemes_list: list[tuple[str, float]] = []
        for ph in w.get("Phonemes") or []:
            phpa = ph.get("PronunciationAssessment") or ph
            ph_sym = str(ph.get("Phoneme", "") or "")
            ph_acc = _to_float(phpa.get("AccuracyScore", ph.get("AccuracyScore", 0.0)))
            if ph_sym:
                phonemes_list.append((ph_sym, ph_acc))

        if err_type != "Insertion":
            total_ref += 1
            if err_type == "None" and w_acc >= 80:
                matched += 1
            elif err_type == "None" and w_acc >= 60:
                near += 1

        words.append(
            WordAssessment(
                word=word_text,
                accuracy=w_acc,
                error_type=err_type,
                heard=None,
                phonemes=tuple(phonemes_list),
            )
        )

    recognized_text = str(best.get("Display") or best.get("Lexical") or payload.get("DisplayText") or "")

    return AssessmentResult(
        recognition_status=status,
        recognized_text=recognized_text,
        pron_score=pron,
        accuracy=accuracy,
        fluency=fluency,
        completeness=completeness,
        prosody=prosody,
        words=words,
        matched_count=matched,
        near_count=near,
        total_ref_words=total_ref,
        elapsed_ms=elapsed_ms,
        device_info=device_label,
        model_name="Pronunciation Assessment",
        provider="azure",
    )


def assess_pronunciation_azure(
    wav_bytes: bytes,
    reference_text: str,
    azure_key: str,
    azure_region: str,
    language: str = "en-US",
    timeout: float = 15.0,
) -> AssessmentResult:
    if not azure_key.strip():
        raise AzureError("Chave da Azure não configurada. Abra Tools → Pronunciation Coach…")
    if not reference_text.strip():
        raise AzureError("Frase de referência vazia neste card.")

    url = build_endpoint_url(azure_region, language)
    wav_payload = _normalize_wav_gain(wav_bytes)
    headers = {
        "Ocp-Apim-Subscription-Key": azure_key.strip(),
        "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
        "Pronunciation-Assessment": build_assessment_header(reference_text),
        "Accept": "application/json",
    }
    req = urllib.request.Request(url, data=wav_payload, headers=headers, method="POST")

    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise AzureError(
                "Chave ou região da Azure inválida (HTTP 401/403). Confira na aba Azure."
            ) from exc
        if exc.code == 429:
            raise AzureError(
                "Limite da Azure atingido (HTTP 429 — cota F0 ou muitas requisições)."
            ) from exc
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:180]
        except Exception:
            pass
        raise AzureError(f"Erro HTTP {exc.code} da Azure. {detail}".strip()) from exc
    except urllib.error.URLError as exc:
        raise AzureError(f"Sem conexão com a Azure ({exc.reason}).") from exc
    except TimeoutError as exc:
        raise AzureError("Tempo esgotado ao aguardar resposta da Azure.") from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise AzureError("Resposta inválida da Azure (JSON malformado).") from exc

    return parse_azure_response(payload, elapsed_ms=elapsed_ms, region=azure_region.strip())


def test_azure_connection(
    azure_key: str,
    azure_region: str,
    language: str = "en-US",
    timeout: float = 10.0,
) -> str:
    silent = make_silent_wav(1.0)
    res = assess_pronunciation_azure(
        wav_bytes=silent,
        reference_text="hello",
        azure_key=azure_key,
        azure_region=azure_region,
        language=language,
        timeout=timeout,
    )
    ms = f" em {res.elapsed_ms:.0f} ms" if res.elapsed_ms is not None else ""
    return f"Conexão Azure OK! Região '{azure_region}' respondeu ({res.recognition_status}){ms}."


def _to_float(val: Any) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0
