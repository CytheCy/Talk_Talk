# Stage 3: Filler Words

Implemented December 2, 2026 on the existing Intel Core Ultra 7 155U Fedora KDE workstation. Launch with `./auk-gui` from the repository. Noise Removal, Unwanted Sounds, and Filler Words appear in that order. No permanent audio editing or pause-detection stage has been added.

## Behavior and architecture

The third tab reuses `UnwantedTab`'s transport, waveform, worker lifecycle, decision editor, sorting, JSON transfer and playback controls. The common review class now has configurable stage, storage keys, categories, runtime and worker module. `FillerTab` adds transcription, dictionary editing, clickable transcript words, search, review states, cleaned-text preview and temporary audio auditions. Existing AuK profiles and the `.venv` and `.venv-detection` environments were preserved; no system packages or drivers were installed or changed.

Both detection stages use the exact same `Pipeline.active` denoised path and SHA-256 identifier. Unwanted Sounds decisions are never rendered into the transcription input. Selecting/reopening processed audio in Unwanted Sounds synchronizes Filler Words. Upstream changes cancel transcription and invalidate its transcript and detections. Reviewing or rerunning YAMNet does not invalidate speech transcription.

`transcription.py` defines the replaceable `TranscriptionProvider` protocol and portable word records. `CrisperProvider` implements it in a separate process. Words retain stable UUIDs, verbatim text, normalized matching text, full-recording times, confidence, optional alignment confidence/classification, segment ID, source ID and model revision. The persisted record also retains raw upstream block transcripts and model provenance. Main displayed text joins timed words; upstream unplaceable tokens can be absent from the timed display, while raw block text remains available in project state.

`Pipeline` keeps its backward-compatible version 1 schema, adding `transcript`, `filler_events`, `filler_settings`, `filler_dictionary`, and `transcription_settings`. The existing `Event` dataclass now includes originating stage, phrase, associated word IDs, review status and conflict IDs. The original `events` collection remains the YAMNet collection. Exported decisions include a stage discriminator; imports reject wrong-stage and wrong-source files, invalid times and duplicate IDs. Cross-stage intersections are flagged in the filler table and recorded on both stages; no automatic conflict resolution occurs.

The matcher handles dictionary token sequences, case and punctuation, vocal variants, adjacent repetitions, cutoff/false-start candidates and stutters. Longest dictionary phrases win, preventing duplicate shorter phrase events. Context-dependent words, repetitions, stutters and false starts always begin pending review. A repeated word is a candidate, not a claim that emphasis was accidental. Cutoff candidates identify the interrupted token rather than inferring the whole abandoned phrase.

Defaults enable vocal detection and the other candidate categories, zero padding, adjacent-word protection, and no automatic selection. Optional automatic selection is limited to vocal candidates with available confidence at least 0.8, adequate duration, no suspicious boundaries and no low alignment confidence. Scores are not calibrated probabilities. Missing confidence, ambiguity or suspicious boundaries requires review. Invalid/zero-duration words cannot generate removal events; generated events do not overlap. Dictionary changes can be applied using Detect Filler Words without model inference.

The dictionary dialog supports adding, editing, deleting, enabling/disabling, categories, review requirements, default actions, default restoration and versioned JSON transfer. Model settings, detection settings, dictionaries, words and decisions persist in the existing project state under `${XDG_STATE_HOME:-~/.local/state}/auk-local/`.

Transcript colors distinguish pending review, approved removal, rejected/excluded and manual detections. Click or double-click a transcript word to move the playhead to the start of that occurrence in the original audio. If the word belongs to a detected phrase, the table selects the phrase while the playhead stays on the word. Right-click a transcript word and choose **Add “word” to removal list** to include and approve just that occurrence with the **Remove** action. This selects its row and reuses an existing single-word detection when available.

To select a continuous range in **Filter Words**, click one word and **Ctrl-click** the other endpoint in either order. The transcript and waveform highlight both words and all audio between them, including pauses. Right-click any highlighted word and choose **Add … selected words to removal list**. This adds one checked, approved **Remove** row or reuses the row for those exact words. A plain click starts a new selection.

The table filters category, numeric ranges and free text including review status. Boundaries and actions use the inherited manual decision dialog. Approve/Reject and individual Include checks record explicit user review. Select All includes candidates but leaves them pending; it does not approve ambiguous speech. The cleaned preview omits only approved, enabled Remove decisions and preserves the original transcript.

Preview Original, Remove, Silence and Reduce Volume render at most the selected event plus 1.5 seconds of context per side in an isolated worker. Remove uses a 5 ms crossfade where neighboring samples are available; gain changes have 5 ms ramps. Temporary previews never overwrite the source, including through hard links. Transport playback returns to the original audio. No audio edit is committed.

## Installation, models and dependencies

Click **Transcribe Audio** to install missing components and transcribe the current audio. The app asks before downloading. If you decline, you can click **Transcribe Audio** again later or use **Settings → Filter Words → Model Settings → Install / Verify Model**. For command-line setup, use one of the following installation commands.

```bash
scripts/setup_transcription.sh                  # Small + CPU runtime
scripts/setup_transcription.sh medium
scripts/setup_transcription.sh turbo
scripts/setup_transcription.sh small forced_aligner  # optional English alignment models
./auk-gui
```

The GUI's Install / Verify Model button installs the selected model, and also the optional English models when forced alignment is selected. Network access is confined to explicit installation. Model inference uses verified local paths with Hugging Face offline mode. Missing/corrupt models fail explicitly. PyTorch is a selectable compatibility backend; failures do not silently change execution backend or device.

The project-local `.venv-transcription` contains:

- `crisperwhisper==2.1.0`
- `ctranslate2-crisperwhisper==4.7.1.post4` (specialized fork, not upstream CTranslate2 or faster-whisper)
- `torch==2.9.1+cpu`
- `transformers==4.57.3`
- `nyra-forced-aligner==0.2.5`

All transitive versions are pinned in `requirements.transcription.lock.txt`; `pip check` passes. The setup script installs torch from the CPU wheel index before installing the lock file. The official inference code uses MIT licensing. Standard CrisperWhisper and Nyra alignment weights use the Nyra non-commercial research license; commercial use needs the model owner's license. WavLM uses the upstream MIT license. No Pro weights are used.

Sources inspected: [official CrisperWhisper documentation](https://github.com/nyrahealth/CrisperWhisper/blob/main/DOCS.md), [Small](https://huggingface.co/nyralabs/CrisperWhisper2.0_small), [Medium](https://huggingface.co/nyralabs/CrisperWhisper2.0_medium), [Turbo](https://huggingface.co/nyralabs/CrisperWhisper2.0_turbo), and [English forced aligner](https://huggingface.co/nyralabs/nyra_forced_aligner_en).

`config/transcription-models.json` pins sources, revisions, licenses, sizes and upstream weight SHA-256 / metadata Git blob hashes. The installed directory records SHA-256 for every downloaded and converted file. Source artifacts and INT8 conversions are verified before inference. The converter is CrisperWhisper's official converter, retaining its specialized tokenizer and alignment configuration.

Model cache: `${XDG_CACHE_HOME:-~/.cache}/auk-local/crisperwhisper/`. On this workstation it is `/home/cport/.cache/auk-local/crisperwhisper/`.

| Variant | Pinned revision | Source weights | Installed source + INT8 |
| --- | --- | ---: | ---: |
| Small | `bcaecf0a584a1f600d8897fe6032b9e2e56429a7` | 484 MB | 707 MiB |
| Medium | `f011e4a7869860de1ce596391d53c18bf8853e77` | 1,528 MB | 2.2 GiB |
| Turbo | `de0369c8a68025b7f6e86387b6eb5a3b369787c8` | 1,618 MB | 2.3 GiB |

Optional English alignment adds approximately 1.2 GiB, mostly WavLM-large. Its separate pinned manifest is `config/alignment-models.json`. The isolated loader binds Nyra's WavLM loader to this verified local directory because version 0.2.5 otherwise uses a floating Hub ID. No upstream package files are modified.

## Actual measurements

All transcription measurements below executed on CPU with four inference threads. RTF is wall time divided by recording duration. Times include model loading, local analysis-audio decoding and transcription, but exclude download/conversion and the initial integrity verification. Peak RSS is the process high-water mark, not whole-system RAM usage. These are individual workstation observations, not controlled quality benchmarks or guarantees for other recordings.

| Model / backend / precision / timing | Audio | Processing | RTF | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Small / specialized CT2 / INT8 / attention | 15 s | 3.03 s | 0.202 | 864 MiB |
| Medium / specialized CT2 / INT8 / attention | 15 s | 7.29 s | 0.486 | 1,449 MiB |
| Turbo / specialized CT2 / INT8 / attention | 15 s | 10.51 s | 0.701 | 1,587 MiB |
| Small / PyTorch / FP32 / attention | 15 s | 10.50 s | 0.700 | 4,270 MiB |
| Small / specialized CT2 / INT8 / English forced alignment | 15 s | 8.84 s | 0.589 | 2,301 MiB |
| Small / specialized CT2 / INT8 / attention, repeated fixture | 125 s | 18.73 s | 0.150 | 949 MiB |

Small INT8 is the default because it was fastest and used the least memory on the tested CPU. Ordinary recognized speech matched across these model/backend runs on this fixture; filler counts differed. This is insufficient evidence to rank general transcription quality. Medium and Turbo remain selectable. Attention timing is the default; forced alignment costs additional time/memory and cannot establish whether an uncertain word was actually spoken.

The existing 15-second fixture produced 38 timed words with Small and PyTorch, 36 with Medium, and 37 with Turbo. Its ordinary speech began “Sorry, I know it's really late right now.” Small reported five `[UM]` tokens around vocalizations; Medium reported three and Turbo four. All produced valid bounded times. Forced alignment retained Small's text, but assigned three very short fillers timing confidence below 0.33, including one at 0.10. Those are evidence of uncertain alignment, not verified filler accuracy. See `artifacts/stage3/verification.json`, `small-aligned.json`, and the individual transcript JSON files for actual output and boundaries.

Input SHA-256 before and after real transcription matched. GUI tests also hash their input before/after transcription, review, previews and cancellation. Preview tests cover all four actions and hard-link protection.

Fresh AuK hardware regression passed on `artifacts/reference/input-5s.wav`: five seconds / 120,000 samples at 24 kHz, hybrid GPU/NPU encoder and Vulkan Qwen/generator/decoder, compact Q8 profile, 19.93 seconds total, one fresh inference chunk and zero reused chunks. The output is `artifacts/stage3/auk-regression.wav`; the detailed report and log retain actual devices. This confirms execution, not new subjective audio-quality acceptance.

## Long recordings and recovery

The worker decodes temporary 16 kHz mono audio on disk and reads at most 124 seconds into memory. Each block uses CrisperWhisper's native continuation long-form algorithm with word timing and its overlap-aware word-drop logic. Application checkpoints occur every 120 seconds, with two seconds of context on each side. Overlap ownership uses timestamp midpoints on the global timeline, with a seam duplicate check requiring identical normalized text and more than 50% temporal overlap; it never removes words simply because neighboring text repeats. Boundary behavior remains dependent on estimated timestamps.

Completed blocks and their stable word IDs are written atomically to `fillers-worker-result.json.checkpoint.json`. Source hash, settings and pinned revision form the checkpoint key. Cancel terminates the process group, leaves prior reviewed project state intact and retains completed blocks. Retry reuses matching blocks. Clear Transcript removes that checkpoint. Successful results replace project transcription only after validation and a final input hash check. Errors retain previous valid project state. AuK and YAMNet are not rerun.

The 125-second test is explicitly a repeated version of the existing 15-second recording, used to exercise native long-form decoding and the 120-second checkpoint seam. It produced 299 timed words across two saved blocks. A separate retry reused those blocks in 0.69 seconds (RTF 0.0056, **cached, not inference**). Multi-hour recordings have not been run end to end; memory-bounded code and deterministic checkpoint tests support that path, but throughput and seam quality across hours remain unverified. The current GUI builds the full transcript and project JSON in memory, so very large word counts can make rendering/saving slower even though inference audio memory is bounded.

## Verification and manual testing

Baseline: **47 unit tests and 4 GUI integration tests passed before changes**. Final: **66 unit tests and 7 GUI integration tests passed**. Original Stage 2 tests still exercise real YAMNet, transport, waveform, cancellation, persistence, noise handoff and hard-link protection; their tab-count assertion was updated from two to three.

New tests cover provider parsing, confidence/alignment fields, offsets, invalid times, overlap ownership without erasing repetitions, dictionary validation and JSON, longest phrases, punctuation/case/whole-word matching, context ambiguity, repetition/false-start/stutter candidates, protected boundaries, cross-stage conflicts, persistence/invalidation, cleaned preview, manual events, all audio preview actions, bounded long-form inference, checkpoint reuse/settings changes, interruption recovery and the new GUI. The Stage 3 GUI test includes real offline CrisperWhisper inference. A headless preview test mocks only media `play()` because Qt multimedia can hang without an audio device; it still renders and verifies the real preview file. Audible transitions require manual listening.

```bash
.venv/bin/python -m unittest discover -s tests
QT_QPA_PLATFORM=offscreen python3 scripts/test_stage2_gui.py
QT_QPA_PLATFORM=offscreen python3 scripts/test_stage3_gui.py
.venv-transcription/bin/python -m pip check
```

Manual flow:

1. Launch `./auk-gui`; denoise a recording or reopen an existing processed file in Unwanted Sounds.
2. Select Filler Words. Confirm the same path, duration, sample rate and channels.
3. Open Settings → Filter Words to choose a model and Install / Verify Model. Transcribe Audio on the Filler Words tab runs local verbatim CPU inference.
4. Detect Filler Words. Click words, table rows and waveform regions; seek, zoom, filter and audition surrounding speech.
5. Add a dictionary entry, save it, then Detect Filler Words again. The saved transcript is reused.
6. Adjust boundaries/actions, approve or reject candidates, and compare original/Remove/Silence/Reduce Volume previews. Listen for speech damage before approving anything.
7. Check that cleaned text changes while original text remains intact. Restart and verify words, settings, dictionary and decisions persist. Export/import decision or dictionary JSON as needed.
8. Start another transcription with different model settings, cancel it, and verify the prior transcript remains. Change upstream audio and verify both reviews invalidate.

## Remaining limitations

No suitable **annotated single-speaker recording covering all requested ums/uhs, accidental repetitions, false starts, legitimate context words, and short/long pauses** was available in this repository. The existing short recording establishes real local execution and gives observable filler/timing differences, but not filler precision/recall, listening acceptance, or ground-truth word-boundary accuracy. Deterministic mocked transcripts cover the missing linguistic cases. No natural-speech accuracy result is fabricated.

Whisper-family models can hallucinate fillers or speech during non-speech vocalizations and silence. Attention and forced alignment can misplace words. Model size is not a guarantee of correctness. Repetition/false-start classification remains heuristic and review-only; no validated semantic classifier automatically removes those phrases. The optional forced aligner currently supports English only. The 120-second application seam can lose or repeat a boundary word if independently estimated timestamps shift across ownership boundaries; deterministic ownership tests do not prove natural long-form seam accuracy. Headless tests verify generated audio, not perceived edit transitions. GPU/NPU transcription acceleration was not implemented or claimed.
