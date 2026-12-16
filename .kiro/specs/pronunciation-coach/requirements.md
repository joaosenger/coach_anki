# Requirements Document

## Introduction

**Pronunciation Coach** is an Anki Desktop add-on designed for English sentence review supporting two selectable engines: **Azure Pronunciation Assessment** (word/phoneme/prosody grading in the cloud, free F0 tier up to 5 h/month) and **Local GPU Whisper** (`faster-whisper` running 100% offline on an NVIDIA GPU such as RTX 5060 Ti 8GB). After an Anki card plays its reference audio, the add-on automatically records the user repeating the sentence, evaluates pronunciation using the selected engine, displays colored per-word feedback (with extra weight on the highlighted target word/phrase), and suggests an Anki review rating (`Again`, `Hard`, `Good`, or `Easy`) when the user clicks **Show answer**.

Cards and note templates are never modified in the Anki database, ensuring full compatibility with AnkiWeb, AnkiDroid, and AnkiMobile.

## Glossary

- **Pronunciation_Coach**: The Anki Desktop add-on package (`addon/`) running inside Anki's embedded Python/PyQt6 runtime.
- **Anki_Reviewer**: The active card review screen inside Anki Desktop (`aqt.reviewer.Reviewer`).
- **Azure_Client**: The stdlib-only REST client (`addon/azure_client.py`) calling Azure Speech short-audio Pronunciation Assessment (`Granularity=Phoneme`, `EnableMiscue=True`, `EnableProsodyAssessment=True`) with automatic gain normalization for quiet microphones.
- **Whisper_Server**: The local HTTP server (`server/whisper_server.py`, default `127.0.0.1:8765`) running in an isolated `.venv` with CUDA/CTranslate2 so GPU libraries never conflict with Anki's embedded runtime.
- **Text_Extractor**: The pure-Python HTML parser (`addon/text_extract.py`) that strips `[sound:...]` tags and HTML markup to produce a clean reference sentence and highlighted target words.
- **Mic_Recorder**: The `PyQt6.QtMultimedia.QAudioSource` capture component (`addon/recorder.py`) with energy-based Voice Activity Detection (VAD).
- **Aligner**: The dynamic-programming word alignment engine (`addon/aligner.py`) that compares Whisper's word-level transcription, probabilities, and timestamps against the reference sentence.
- **Scoring_Engine**: The pure-Python evaluation module (`addon/scoring.py`) that calculates the combined score and maps it to a suggested Anki rating button.
- **Settings_Dialog**: The Qt settings window (`addon/settings_dialog.py`) accessible from *Tools → Pronunciation Coach…* and *Tools → Add-ons → Config*.
- **Target_Phrase**: The highlighted word or expression within a card's front field (chromatic `<span style="color:...">`, `<u>`, or partial `<b>`/`<strong>`/`<i>`/`<em>`).

---

## Requirements

### Requirement 1: Note-Type Scoping & Non-Invasive Card Rendering

**User Story:** As an Anki learner with multiple decks and mobile sync, I want the speaking coach to run only on my English sentence cards without modifying my notes or templates, so that other decks and mobile reviews remain untouched.

#### Acceptance Criteria

1. WHILE a card belongs to an enabled note type in configuration (default: `Basic-53257`), THE Pronunciation_Coach SHALL inject its feedback container (`#pc-panel`) into the Anki_Reviewer webview at render time via `card_will_show`.
2. WHILE a card belongs to a note type that is not configured or is disabled (e.g., `4000 EEW`), THE Pronunciation_Coach SHALL NOT render any UI elements and SHALL NOT open the microphone.
3. THE Pronunciation_Coach SHALL NOT modify Anki note fields, card templates, or collection scheduling data.

---

### Requirement 2: Reference Sentence & Target Phrase Extraction

**User Story:** As a learner whose sentence cards use inconsistent HTML highlighting across thousands of notes, I want the add-on to reliably extract the clean spoken sentence and the highlighted target expression.

#### Acceptance Criteria

1. WHEN extracting text from the configured sentence field (`Front`), THE Text_Extractor SHALL remove all `[sound:...]` tags, normalize `&nbsp;` and whitespace, convert block separators (`<br>`, `<div>`) into spaces, and decode HTML entities.
2. WHEN `target` mode is set to `auto`, THE Text_Extractor SHALL prioritize target extraction in order: chromatic `<span style="color:...">` (ignoring neutral black/gray/white outer spans), then `<u>`, then partial `<b>`/`<strong>`/`<i>`/`<em>` tags that cover strictly fewer words than the full sentence.
3. IF an entire sentence is wrapped in `<strong>` or `<b>` without any inner highlight, THEN THE Text_Extractor SHALL return an empty target list so all words are weighted equally.
4. THE Text_Extractor SHALL normalize typographic apostrophes (`’`, `‘`) and hyphenated tokens (`left-hand` ↔ `left hand`) for accurate matching against speech transcriptions.

---

### Requirement 3: Automatic Microphone Recording & Silence Detection

**User Story:** As a learner reviewing dozens of cards in a row, I want recording to start automatically right after the card audio finishes and stop automatically when I finish speaking, so I do not have to click extra buttons.

#### Acceptance Criteria

1. WHEN the Anki_Reviewer displays the front of an eligible card with audio, THE Pronunciation_Coach SHALL wait for `av_player_did_end_playing` plus `start_delay_ms` before starting the Mic_Recorder.
2. WHEN an eligible card has no audio, THE Pronunciation_Coach SHALL start the Mic_Recorder automatically after `start_delay_ms`.
3. WHILE the Mic_Recorder is recording, THE Pronunciation_Coach SHALL stream live normalized RMS audio levels to the UI volume meter.
4. WHEN speech has been detected and RMS stays below `vad_threshold` for `silence_seconds`, THE Mic_Recorder SHALL automatically stop recording and encode the captured audio as a 16 kHz, 16-bit, mono PCM WAV using pure Python (compatible with Python 3.13+ without `audioop`).
5. IF no speech is detected within `no_speech_timeout_seconds`, THEN THE Mic_Recorder SHALL stop and display a retry prompt instead of submitting empty audio.
6. IF recording exceeds `max_record_seconds`, THEN THE Mic_Recorder SHALL automatically stop and submit the captured audio.
7. WHEN the user clicks **Show answer** while recording is active and speech was already detected, THE Pronunciation_Coach SHALL immediately stop recording and evaluate what was spoken; IF no speech was detected yet, THEN THE Pronunciation_Coach SHALL cancel recording cleanly.
8. WHEN the user leaves the card or exits review, THE Pronunciation_Coach SHALL immediately cancel any active recording and discard stale in-flight evaluation results.

---

### Requirement 4: Local GPU Whisper Inference & VRAM Lifecycle

**User Story:** As a user with an NVIDIA RTX 5060 Ti 8GB who wants zero cloud costs and low latency, I want speech recognition to run 100% locally on my GPU and free VRAM when I close Anki.

#### Acceptance Criteria

1. THE Whisper_Server SHALL run `faster-whisper` (default model `large-v3-turbo`, `device=cuda`, `compute_type=float16`, `beam_size=5`) in an isolated `.venv` with pip-bundled CUDA/cuDNN DLLs registered automatically on Windows.
2. THE Whisper_Server SHALL decode incoming 16 kHz PCM WAV payloads directly into NumPy `float32` arrays without invoking `ffmpeg`, remove DC offset, apply automatic peak gain normalization (capped at 12x) for quiet microphones, and warm up CUDA kernels on startup.
3. THE Whisper_Server SHALL use `hotwords` (lexical biasing) with the reference sentence instead of `initial_prompt`, helping disambiguate rare vocabulary and non-native accents (e.g., `"damming"`) while still faithfully catching omitted or misspoken words.
4. WHEN a review session begins and `auto_start_server` is enabled, THE Pronunciation_Coach SHALL asynchronously launch the Whisper_Server in the background without displaying a console window (`CREATE_NO_WINDOW`).
5. WHEN Anki closes (`profile_will_close` / `atexit`), THE Pronunciation_Coach SHALL send `POST /shutdown` to the Whisper_Server so GPU VRAM is released cleanly.
6. WHERE `provider` is set to `azure`, THE Pronunciation_Coach SHALL send normalized 16 kHz mono WAV audio to Azure Pronunciation Assessment via `Azure_Client` and SHALL NOT start the local Whisper_Server (and SHALL stop it if running, freeing GPU VRAM).
7. WHERE `provider` is set to `whisper_local`, THE Pronunciation_Coach SHALL NEVER send user audio to any external cloud service.

---

### Requirement 5: Word-Level Alignment & Visual Feedback

**User Story:** As a learner practicing pronunciation, I want to see immediately below the sentence which words I pronounced well, which ones were unclear or misheard, and which ones I skipped.

#### Acceptance Criteria

1. WHEN the Whisper_Server returns transcribed speech, THE Aligner SHALL perform Duolingo-style dynamic programming alignment against the reference sentence, treating exact matches, common English homophones (e.g., `there`/`their`, `to`/`too`/`two`, `damming`/`damning`), contractions (`I'm` ↔ `I am`), compound-word splits/joins (`hydro power` ↔ `hydropower`), hyphenated splits (`left-hand` ↔ `left hand`), and number equivalents as full matches (100%, green) without penalizing low internal Whisper token probabilities.
2. WHEN a spoken word is closely similar to the expected word (similarity ≥ 0.72 for words ≥ 4 characters), THE Aligner SHALL classify it as `NearMatch` (yellow, 65%) and record the `heard` word; clearly different words SHALL be classified as `Mispronunciation` (red, 0%) and missing words as `Omission`.
3. THE Pronunciation_Coach SHALL display a clear Duolingo-style verdict banner (`✅ Frase perfeita!`, `✅ Muito bem!`, `⚠️ Quase lá`, or `❌ Tente novamente`) with matched word count (`X/Y palavras`), clean color-coded word chips (showing `≠ <heard>` only for mismatches and `faltou` for omissions), an optional `"Ouvido: ..."` line when imperfect, and GPU latency in ms.
4. THE Pronunciation_Coach SHALL highlight Target_Phrase words with an accent border and support both light mode and Anki night mode.
5. THE Pronunciation_Coach SHALL keep the latest recording in a temporary file so the user can click **Ouvir minha voz** without re-triggering automatic recording.

---

### Requirement 6: Non-Intrusive Rating Suggestion on Show Answer

**User Story:** As a learner who still wants full control over SRS scheduling (including whether I remembered the translation), I want a clear rating suggestion on the answer side without the add-on clicking buttons automatically.

#### Acceptance Criteria

1. WHEN the user clicks **Show answer**, THE Pronunciation_Coach SHALL retain the card's evaluation panel and append a final suggestion line (`💡 Sugestão: Easy | Good | Hard | Again`) with a short explanation.
2. IF any Target_Phrase word is classified as `Omission` OR overall completeness is below 50%, THEN THE Scoring_Engine SHALL suggest `Again`.
3. WHEN calculating the combined score for cards with a Target_Phrase, THE Scoring_Engine SHALL weight the Target_Phrase average accuracy by `target_weight` (default 40%) and the full-sentence pronunciation score by `1 - target_weight` (default 60%).
4. THE Pronunciation_Coach SHALL NEVER automatically answer a card or override the user's manual rating button choice.

---

### Requirement 7: Configurable Settings UI & Live Retry Shortcut

**User Story:** As an Anki user with my own keyboard workflow, I want a graphical settings window where I can customize the retry shortcut, GPU model, microphone, and scoring thresholds without editing JSON manually.

#### Acceptance Criteria

1. THE Pronunciation_Coach SHALL expose the Settings_Dialog from both *Tools → Pronunciation Coach…* and *Tools → Add-ons → Pronunciation Coach → Config*.
2. THE Settings_Dialog SHALL provide a `QKeySequenceEdit` control to capture a new "try again" shortcut (default `Ctrl+R`), along with a reset-to-default button.
3. WHEN the user selects a shortcut that conflicts with built-in Anki reviewer shortcuts (e.g., `Space`, `R`, `1`–`4`, `Ctrl+Z`), THE Settings_Dialog SHALL display a warning and ask for explicit confirmation before saving.
4. WHEN the user saves a new retry shortcut during an active review session, THE Pronunciation_Coach SHALL immediately re-register reviewer shortcuts and update the shortcut label in the card panel without requiring an Anki restart.
5. THE Settings_Dialog SHALL provide:
   - **Geral** tab: engine selector (**Azure Pronunciation Assessment** vs **Whisper GPU Local**), enable checkbox, and configurable retry shortcut (`QKeySequenceEdit`).
   - **Azure** tab: subscription key (masked with show/hide toggle), region (`brazilsouth`, etc.), locale (`en-US`/`en-GB`), and **Testar conexão Azure** button.
   - **Whisper (GPU Local)** tab: model selector (`large-v3-turbo`, `distil-large-v3`, `medium.en`, `small.en`, `large-v3`), device (`cuda`/`auto`/`cpu`), compute type (`float16`/`int8_float16`/`int8`), beam size, port, `.venv` Python path, and **Testar GPU / Servidor** and **Reiniciar servidor** buttons.
   - **Gravação** tab: microphone selector, live **Testar microfone** level bar, silence duration, max duration, start delay, and VAD threshold.
   - **Sugestão** tab: Easy/Good/Hard minimum thresholds (validated as `Easy ≥ Good ≥ Hard`) and target word weight percentage.

---

### Requirement 8: Error Handling & Graceful Degradation

**User Story:** As a learner, I want my review session to continue smoothly even if the microphone is disconnected or the local Whisper server encounters an issue.

#### Acceptance Criteria

1. IF the microphone is unavailable, the `.venv` Python path is invalid, or the Whisper_Server fails to start, THEN THE Pronunciation_Coach SHALL display a clear Portuguese error message in the panel with quick buttons to retry or open settings, without crashing or blocking the Anki_Reviewer.

---

## Future Roadmap (Backlog for Continued Development)

- **Multi-deck / note-type configuration UI**: Allow enabling/mapping additional note types (such as `4000 EEW`) directly from the Settings_Dialog.
- **Local phoneme-level pronunciation scoring**: Optional second-stage forced alignment (e.g., wav2vec2 / Montreal Forced Aligner / GOP on GPU) for finer accent & phoneme scoring beyond Whisper word probabilities.
- **Per-card pronunciation history**: Store optional local SQLite stats to track pronunciation progress over time per card/word.
- **Slow playback / shadowing controls**: Quick button to replay the card's native audio at 0.75x speed before retrying.
