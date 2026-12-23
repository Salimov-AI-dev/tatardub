# Changelog

## Снимок pause-0.1.0a3

Разработка приостановлена до появления собственной модели татарской речи. [Как продолжить](docs/RESUME.md) · [Контрольная запись](examples/lighthouse/tatar.mp4). Исполняемый код сохранён на уровне 88ad264.

## Audio worker and performance checks — 2026-12-22

- Keep video upload and MP4 export around an audio-only inference path.
- Reuse the stereo mix, scene event session and per-turn Seed-VC features within a job.
- Record model calls and stage durations, separating cached results from new work.
- Add opt-in paired VoxCPM2 generation with independent stopping, plus offline probes
  for matched translations, reference voices, CUDA replay and output equivalence.

## Recover omitted sentence boundaries — 2026-12-22

- Reattach isolated Russian prepositions within the same voice channel and recognize sentence starts before pronouns.
- Validate independently translated clauses before falling back to another translator when a sentence count mismatch persists.

## Local Studio acceleration — 2026-12-22

- Use DirectML for the Seed-VC estimator and vocoder, and CUDA FP32 for the Tatar Whisper encoder blocks with CPU fallback.
- Group first takes and checks by device, retry only suspect takes, and preload the CPU MoE on hosts with enough available memory.
- Reuse owner-scoped analysis, checked Anadil takes and exports. Report cache hits, device selection and cumulative stage times.

## Dialogue boundary recovery — 2026-12-21

- Recover missing sentence boundaries from ASR word timings and reconnect cut-off continuations on the same activity channel.
- Retry rejected 30B translations with 7B after releasing the primary model. Keep rejection reasons in the job report.

## Checked dialogue in Anadil — 2026-12-21

- Verify Russian words with Qwen3-ASR and Parakeet, including a second acoustic reading for uncertain overlapping speech.
- Translate with nearby dialogue and retry malformed or suspicious text. Track the optional pinned Hy-MT3 30B download.
- Compare concise alternatives for dense translations. Reject suspect shortening with a local back-translation check.
- Retry voice conversion with the same speaker on major changes to short words or pitch range.
- Check Anadil pronunciation with a Tatar recognizer and preserve the original take when conversion damages diction or pitch variation.

## Anadil character voices — 2026-12-21

- Prefer Anadil with per-role Seed-VC in Studio. Keep direct Anadil and existing translations.
- Match sparse replies on the encoder timebase, retry outlier durations and align pauses and timing.
- Show timing offsets and conversion fallbacks. Retry transient Windows progress file locks.

## Conversational pacing — 2026-12-19

- Accept two-minute clips in Studio and the activity model.
- Adapt dense dialogue before synthesis, reuse adjacent pauses and penalize excessive speed.
- Extend clean speaker references, reconnect short adjacent singleton profiles with mutual acoustic evidence and reduce pitch processing.
- Suppress uncorroborated short words in inactive gaps and restore original stereo ambience outside dialogue.

## Expressive Studio — 2026-12-19

- Reconcile duplicated prefixes at inactive speaker boundaries and penalize dropped words during playback review.

- Add local Russian ASR consensus, speech emotion analysis and contextual translation.
- Transfer source pitch and pauses, adjust Tatar stress and control VoXtream3 timing.
- Review generated Tatar speech with Whisper, retry up to twice and report mismatches.

## VoXtream3 — 2026-12-19

- Integrated local Tatar synthesis and per-role prompt reuse into Studio.
- Prefer VoXtream3 in the UI when installed. Retain Anadil and existing API modes.
- Added pinned downloads, offline Windows setup, consent checks via the existing worker and regression tests.

## Automatic voice identity — 2026-12-19

- Replaced timing-based character assignment with ERes2NetV2 on isolated speech.
- Kept distinct assignments for simultaneous sources. Short reactions cannot
  change an established voice profile. Added a guard against implausibly long
  transcripts from subsecond stems.

## Overlapping speech in local Studio — 2026-12-18

- Added optional pinned Nemotron and SepFormer graphs with automatic detection.
- Added clean enrollment, speaker matching, per-channel ASR and independent mixing.
- Studio shows simultaneous lines, unresolved scenes and mixed references.

## Automatic GPU dubbing — 2026-12-18

Added optional Whisper large-v3 on CUDA, partial Vulkan offload for Hy-MT3
and hybrid CUDA/CPU Anadil synthesis. Recover speech in shorter windows,
keep isolated vocalizations and show device selections in the studio.

## Studio upload and direct synthesis — 2026-12-18

Enabled Hy-MT3 with Anadil or Seed-VC for uploaded clips. Kept OpenVoice
profiles and the original API default. Added per-line progress and a
session-scoped list of completed renders. Recorded listener feedback.

## Local translation and Tatar speech trials — 2026-12-18

Added pinned resumable model downloads, an offline Hy-MT3 vs NLLB comparison,
and direct Anadil synthesis using the same held-out voice setup as a fresh
Silero + Seed-VC control. Separate local pages cover source voices, written
translation, pronunciation, timbre and a pause comparison. Recorded owner
feedback on the OmniVoice trial. Studio defaults remain unchanged.

Completed both CPU trials, verified the local questionnaires and repeat run,
and recorded timing and held-out WavLM checks for seven lines. Human
evaluation of the new models is pending.

## Local voice study — 2026-12-17

Added a private, standalone OmniVoice Tatar synthesis path using the same ordered
Russian references as the Seed-VC study. Added a blind A/B player with independent
ratings, replayable order and separate verification reports. Recorded feedback
from the three-way study. No change to the default dubbing model.

## Local prototype 0.1.0a3 — 2026-12-17

Added optional per-role reference selection and two OpenVoice auditions in the
studio. Kept the standard mode and made artificial vowel holds CLI opt-in after
listening feedback. Added a separate short-line Seed-VC v2 comparison, WavLM
verification against held-out speech and a self-contained blind listening player.

## Local prototype 0.1.0a2 — 2026-12-17

Keep stereo music and effects from a single track with local MDX Voc_FT separation,
prefer an explicit background and support TIGER-DnR for CLI comparisons. Retry
missed speech, reuse nearby plausible speaker groups for isolated short turns,
fit cadence before OpenVoice and extend a single vowel in elongated exclamations.
Expose separation progress and actual holds in the studio. Checked both HTTP
paths with the 31 s sample and rendered a permitted 67 s clip for listening review.

## Local prototype 0.1.0a1 — 2026-12-16

Added a loopback React/FastAPI studio and CLI for short clips. Integrated real
Whisper Small, WeSpeaker, sentence-level NLLB, Silero, reference-conditioned
OpenVoice V2, FFmpeg timing and export. Tested a 31 s original two-voice sample
with and without an isolated music stem. Verified browser playback and API downloads.
This is a private research build. No public deployment or human similarity rating.

## Laboratory 0.0.4 follow-up — 2026-12-16

Recorded the owner's five preferences for A, the direction correction and the short
reply issue. Documented a 13-WAV timing comparison. Public deployment remains pending.

## Laboratory iteration 0.0.4 — 2026-12-16

Recorded the owner's baseline-Albina decision and deferred prosody work. Documented
the pinned local NLLB/Qwen dialogue evaluation and its research/public-use boundary.
Completed five scenes on CPU, compared whole-turn and sentence-level NLLB and
tested Qwen as a Russian editor before translation. Documented errors and provided
41 verified local WAVs for owner review. No production translator selected.

## Laboratory iteration 0.0.3 — 2026-12-11

Recorded Silero's overall owner rating 9/10 and Albina as the preferred voice.
Documented a bounded short-phrase prosody experiment: 20 real WAVs, eight unchanged
baseline/control files, 71 passing lab tests. Default settings remain unchanged;
new naturalness variants await listening review. Core package remains 0.0.1.

## Laboratory iteration 0.0.2 — 2026-12-11

Recorded the owner's MMS review and the tokenizer root cause; documented Silero
comparison, text-preservation checks and corrected the preliminary Piper research.
Core package remains 0.0.1; the laboratory package is 0.0.2.

## 0.0.1 — 2026-12-11

Added modular provider contracts, bounded media metadata inspection, environment CLI,
architecture/license research and a staged roadmap. Verified 18 core tests on Windows
and Linux Docker. Recorded the separate real MMS experiment: 32 generated phrases.
No web service or end-to-end video dubbing is available yet.
