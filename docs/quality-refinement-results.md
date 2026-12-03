# Audio cleanup quality refinement — measured results

The seven-stage application is preserved. Pre-change checkpoint: `b9cf10e`. The current engine is `stage6-2.2`. No new tab, stage, inference environment, model, or speech resynthesis was introduced. The default remains Balanced Narration / Existing Dynamic Normalization.

## Implemented behavior

The existing Voice Leveling tab offers independent Dynamic Normalization, experimental Phrase-Aware Leveling, uniform Loudness Only, exact-byte No Leveling, and explicit authorized Automatic Selection. Existing presets remain, with three additional Phrase-Aware narration presets. The GUI shows relevant method settings and persists authorized methods. CLI method selection is available.

Phrase leveling combines mapped Silero speech activity with derived CrisperWhisper word timing. Punctuation requires a real acoustic gap. A trimmed speech-active energy estimate determines phrase gains; median EBU R128 momentary loudness is reported where complete speech windows exist. Very short, explicitly uncertain, and possible whispered fragments are not boosted. An attainable quiet-speech reference prevents louder phrases from rising while uncertain quiet speech stays unchanged. Bounded linked gain preserves within-phrase dynamics and stereo imaging, with anticipatory ramps around protected boundaries. Independent true-peak measurement and constrained uniform loudness correction follow. Original samples, exact length, rate, channels and copied alignment metadata are retained.

The expanded guard measures phrase and window variation, speech loudness variation, clipping, true peak, pointwise gain, protected reductions, transition rate and timing. Critical safety failures reject output; material variation regression, potential loss of dynamics and missed loudness targets are separately reported. Explicit retain-edited fallback copies Stage 5 byte-for-byte. Automatic Selection tests only authorized methods, rejects unsafe/regressing candidates, ranks warnings then measured spread, and records all attempts and selection reasons. Stage 5 is the final fallback. Preview cache keys include speech/edit metadata fingerprints; automation cache signatures include the engine version.

Architecture and settings: [Stage 6 documentation](stage-6-voice-leveling.md).

## Actual comparisons

All algorithms within a case use identical Stage 5 input and fixed analysis intervals: VAD intersected with words when available, excluding approved reductions. Analysis does not adapt to each output. On the short recording there is only one qualifying acoustic phrase, so the spread is the explicitly labelled 400 ms speech-active window fallback; inter-phrase variation is undefined. The other cases use speech-active phrase RMS P90−P10.

| Recording | Stage 5 spread dB | Dynamic dB | Phrase-aware dB | Loudness only dB |
|---|---:|---:|---:|---:|
| short-regression | 7.83 | 9.57 | 7.32 | 7.83 |
| controlled-real-speech | 23.76 | 9.25 | 11.76 | 23.76 |
| natural-15s | 3.58 | 8.00 | 2.76 | 3.58 |

The five- and fifteen-second real excerpts belong to the same available source family, so these are not independent speakers. The controlled fixture repeats real 15-second speech at known 0.07 / 0.35 / 1.0 gain factors with inserted synthetic breathing/noise; it is not independent narration. No human annotations were supplied.

The original frozen short regression remains reproducible: Dynamic increases spread from 7.83 to 9.57 dB. Phrase-aware yields 7.32 dB; its Natural preset yields 6.95 dB, while Strong yields 8.48 dB. More strength is not consistently better. Dynamic performs better on controlled phrase RMS spread (9.25 versus 11.76 dB), while phrase-aware has the narrower active-window spread (14.75 versus 19.52 dB). On natural 15-second speech, Dynamic worsens phrase spread from 3.58 to 8.00 dB; Phrase-Aware yields 2.76 dB. These differences do not establish subjective preference.

The fresh five-second pipeline produced different inference boundaries from the frozen regression fixture. Its input spread is 5.48 dB and phrase-aware output is 5.66 dB. Do not compare those absolute values against the frozen-mask 7.83/7.32 results as though the analysis masks were identical.

| Recording / method | Integrated LUFS | LRA LU | True peak dBTP | Wall seconds | Peak worker tree MiB |
|---|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | -19.70 | 1.10 | -2.30 | 2.16 | 125.93 |
| short-regression / Phrase-Aware Leveling | -22.80 | 0.90 | -6.00 | 1.45 | 90.30 |
| short-regression / Loudness Only | -27.70 | 2.10 | -9.80 | 1.47 | 101.73 |
| controlled-real-speech / Existing Dynamic Normalization | -34.00 | 8.50 | -12.30 | 4.52 | 154.20 |
| controlled-real-speech / Phrase-Aware Leveling | -39.40 | 14.60 | -15.70 | 2.10 | 104.90 |
| controlled-real-speech / Loudness Only | -26.70 | 24.60 | -3.70 | 1.83 | 102.69 |
| natural-15s / Existing Dynamic Normalization | -21.30 | 8.90 | -2.10 | 2.69 | 135.11 |
| natural-15s / Phrase-Aware Leveling | -33.40 | 5.40 | -12.00 | 1.56 | 101.68 |
| natural-15s / Loudness Only | -32.30 | 6.10 | -11.90 | 1.41 | 101.76 |

All 21 method/preset comparisons have zero clipped samples, exact input/output sample counts, unchanged sample rate/channels, no critical guard failures, and unchanged upstream hashes. The corresponding automatic-policy runs also passed critical validation. Non-speech maximum gain is at or below 0 dB. The only explicitly labelled reduced-breath fixture is controlled speech: protected-region RMS is -59.13 dBFS before, -59.65 after Dynamic, -67.93 after Phrase-Aware and -59.13 after Loudness Only. This breath was inserted synthetically and reduced by Stage 5; it is not a manually annotated natural breath.

Phrase-aware maximum envelope transition rates are recorded per case in the JSON, including safety ramps. The short case reaches 105 dB/s in those ramps. An RMS/transition-rate guard does not prove that ramps are inaudible or that quiet consonants survive perceptually.

Targets remain materially unmet when protection prevents boosting quiet or non-speech intervals. In particular, controlled Phrase-Aware output is -39.4 LUFS and natural 15-second output is -33.4 LUFS against the requested -19 LUFS. This is a substantial limitation for unattended delivery. Protection was not relaxed to reach the target.

Automatic selection chose Phrase-Aware for the short and natural 15-second cases, and Dynamic for controlled speech. It is a numerical policy, not a listening-quality classifier.

Complete measurements, all experimental presets, applied gain and timing data: [comparison table](../artifacts/quality-refinement/evidence/comparison.md), [raw comparison JSON](../artifacts/quality-refinement/evidence/comparison.json), [compact evidence](../artifacts/quality-refinement/summary.json).

## Execution, memory and reliability

- Fresh full seven-stage short-regression run including inference and WAV/MP3 export: 44.82 seconds.
- Fresh full seven-stage natural-15s run including inference and WAV/MP3 export: 85.18 seconds.
- Near-two-hour repeated-speech stress: 168,998,400 exact samples; 81.30 seconds, Python peak RSS 208.45 MiB and child high-water RSS 208.45 MiB. No fallback or critical guard failure; source hash unchanged.
- Newly Phrase-Aware-leveled near-two-hour WAV/MP3 export and bundle validation completed in 74.86 seconds; source unchanged. [Export evidence](../artifacts/quality-refinement/stress/export-evidence.json).
- Two consecutive resumed runs after application/project restart passed for each real recording; cache signatures stayed unchanged after the expected engine refresh.
- Actual headless CLI Phrase-Aware and authorized Automatic Selection runs completed. Corrupt WAV input and an isolated empty transcription-model cache failed cleanly; installed models remained untouched.
- 174 unit tests passed (156 baseline, 18 added). 29 GUI integration tests passed (28 baseline, one new phrase/automatic persistence workflow). GUI suite uses system Python with PySide6; DSP tests use the existing .venv.
- Existing and new tests cover insufficient disk space, stale artifacts, export filename collisions, atomic failed/cancelled rendering, corrupt input, failed inference recovery, restart restoration, and GUI/CLI project locking. Stage-boundary cancellation/failure injection covers all seven stages. Actual mid-worker cancellation is covered by existing worker/GUI tests and the new phrase renderer test; cancellation during every possible live inference phase has not been exhaustively demonstrated.

Method wall times include an isolated worker plus analysis and waveform extraction. Memory is the sampled sum of worker and descendant RSS at 20 ms intervals; shared pages can be double-counted and short peaks can be missed. Stress high-water RSS uses OS process accounting, not a simultaneous process-tree total. Full inference memory was not re-profiled. Runs overlapped other verification work, so these timings are observed execution measurements, not isolated performance benchmarks.

Evidence: [reliability checks](../artifacts/quality-refinement/reliability/checks.json), [stress](../artifacts/quality-refinement/stress/evidence.json), [test logs](../artifacts/quality-refinement/test-logs).

## Listening and manual validation

Actual-volume and attenuation-only loudness-matched files, plus short clips around edits, quiet/loud speech, volume transitions, phrase boundaries and protected reductions, are available here:

- [Previously regressing short recording](../artifacts/quality-refinement/evidence/short-regression/listening/index.html)
- [Controlled real-speech fixture](../artifacts/quality-refinement/evidence/controlled-real-speech/listening/index.html)
- [Natural 15-second recording](../artifacts/quality-refinement/evidence/natural-15s/listening/index.html)

The real-recording pages include original, AuK-denoised, Stage 5, Dynamic, Phrase-Aware, Loudness Only and final selected audio. Controlled speech was constructed for DSP comparison and has no distinct AuK run. Manual centers can add natural breath or quiet-consonant clips that automatic evidence cannot identify reliably. All pages require human evaluation. No human listening validation has occurred.

Use the [recording and annotation workflow](../tests/fixtures/real_audio/README.md). The reusable command is:

```sh
.venv/bin/python scripts/validate_real_audio.py --full \
  --cases tests/fixtures/real_audio/full-cases.json \
  --output artifacts/manual-validation
```

Use --cases with manually recorded fixtures for independent-speaker evaluation. Supplied manifests reference local artifacts and are not portable bundled audio. Source-bound manual annotations support detection/filler precision and recall, matched pause endpoint error, and protected-speech removal duration. No manual references were supplied, so those accuracy values are explicitly unmeasured. Synthetic unit tests validate the scorer only.

## Default recommendation and remaining limitations

Keep the existing default algorithm for compatibility until broader listening evidence supports a replacement. For unattended use, explicitly enable retain-edited fallback or the authorized automatic policy; neither numerical winner is established as a consistently natural production default. Dynamic regresses on both available natural excerpts, while Phrase-Aware can miss loudness targets badly and does not always reduce within-phrase spread. Do not promote Strong Leveling based on its name.

The phrase boundaries depend on imperfect VAD/word evidence. Unlabelled breaths inside speech may remain in measurements. The conservative whisper heuristic cannot distinguish whispering from low recording gain. Safety ramps may extend within words near protected boundaries. True-peak safety can override nominal attenuation limits for an already hot input. Numerical guards cannot establish timbre, natural emphasis or fatigue.

No genuine continuous long-form narration, independently annotated natural events, multiple independent speakers, human listening, or exhaustive live-inference cancellation matrix has been established. The two-hour fixture is repeated speech and proves only that the duration/DSP/export paths can run and preserve timing. These remaining checks are required before claiming consistently natural unattended production output.
