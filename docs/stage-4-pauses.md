# Stage 4 pause detection and reduction

Stage 4 adds a Pauses tab to the existing local cleanup application. It proposes edits and renders temporary auditions; final audio editing remains a future stage. Every saved timestamp uses the unchanged denoised recording. Unwanted sound and filler removals are simulated as edit decisions, never rendered into the input for analysis.

## Installation and model

Launch using `./auk-gui`. The separate installer is `scripts/setup_pauses.sh`. It creates `.venv-pauses` with Python 3.12 and installs the fully pinned `requirements.pauses.lock.txt`. Direct dependencies are ONNX Runtime 1.24.4, NumPy 2.4.6 and SoundFile 0.14.0. FFmpeg and the existing system Qt installation are reused. No system packages, hardware drivers, AuK/YAMNet/CrisperWhisper environments, or existing weights are changed.

The model is [official Silero VAD 6.2](https://github.com/snakers4/silero-vad/tree/v6.2), pinned to commit `be95df9152c0d7618fa1edfeb296fc3dae32376f`. The downloaded ONNX SHA-256 is `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`. Installation and initialization verify that digest. Its persistent location is `$XDG_CACHE_HOME/auk-local/silero-vad/6.2/silero_vad.onnx`, defaulting to `/home/cport/.cache/auk-local/silero-vad/6.2/silero_vad.onnx` on this machine. Only explicit installation uses the network. Inference requests only `CPUExecutionProvider`; it has no GPU/NPU requirement. The official ONNX wrapper documentation was inspected before implementing the streaming provider.

## Architecture and behavior

`vad.py` defines a replaceable provider protocol and a NumPy ONNX implementation. FFmpeg creates a disposable 16 kHz mono WAV on disk. Analysis reads 512 samples at a time, carries recurrent state and 64 samples of context across every window, pads the final window, and records source-second boundaries, speech probabilities and RMS energy. Short speech bursts are retained. Hysteresis protects trailing syllables. Audio arrays are bounded; compact per-window evidence grows with recording length. Cancel terminates the worker process group, cleans temporary analysis files, and retains reviewed project data.

`pauses.py` evaluates cached scores independently of inference. Protected speech is the union of padded VAD intervals and valid transcript word intervals, excluding explicit approved upstream removals for simulation. Missing or malformed word timestamps, uncertain alignment, nearby VAD/transcript disagreement, energy, detected sounds, and absent contextual evidence flag review. Low energy alone does not establish silence. Whispered speech remains protected when either VAD or word timing supplies evidence; speech missed by both models cannot be guaranteed protection.

Classification uses adjacent word punctuation and positions. Paragraph classification requires explicit, differing paragraph IDs; the existing CrisperWhisper records ordinarily do not establish paragraphs. Settings include category selection and individual duration limits, minimum detectable/retained durations, minimum savings, VAD threshold, padding, energy review threshold, protection, auto-selection and review policy. Standard, Natural Narration and Tight Podcast presets are editable, with Custom and saved user presets. Shorter pauses are never lengthened. Disabling contextual speech protection adds review requirements; actual speech intervals remain excluded from cuts.

`pause_gui.py` inherits the Stage 2 transport, waveform, filtering, sorting, seeking, zooming, event IDs, JSON transfer, worker lifecycle and source integrity checks. Speech strips, pause shading, interior cut shading, uncertain boundary lines, and optional upstream overlays distinguish evidence. Click or double-click a transcript word to move the playhead to its start, even when the table selects a nearby pause. Double-click a table row to edit its category, source boundaries and target. Drag a selected pause edge on the waveform to adjust its source boundary; speech protection is checked again on release. Long-recording rule evaluation runs in a subprocess; short-recording evaluation runs directly. Inference, decoding and preview rendering always run outside the GUI process. Changes during background evaluation discard stale results.

Shared `Event` records add original/target durations, removal intervals, savings, boundary evidence and dependencies, and the Shorten Pause action. Project and decision JSON now write version 2 and read both version 1 and 2. Writes remain atomic. Input changes clear VAD and pause records; transcript/upstream changes retain VAD, invalidate affected proposals, and trigger rule refresh. Safe manual classifications, targets and approvals are retained. Manual boundaries conflicting with speech have their cuts removed and require review. A manual decision can be restored to Keep. Existing upstream event fields and timestamps remain intact.

Upstream Remove intervals are unioned before subtraction. Removed fillers or coughs can connect neighboring gaps; the pause retains dependency IDs and its original coordinates. Proposals cut surviving interior audio, excluding already removed sections. Summary estimates separate pause-only savings from the combined union of approved removals. Silence and gain changes have no temporal savings. These remain estimates until a future editing stage consolidates and renders decisions.

`pause_preview.py` renders selected consecutive events with 1.5 seconds of context, limited to a three-minute source window. It supports original and shortened auditions, multiple cuts, upstream Remove simulation, and 3 ms edge fades. These fades have zero overlap, so there is no hidden crossfade duration loss. Source and denoised files are never overwritten. The existing filler preview's 5 ms crossfade duration is checked separately.

## Verification

The starting baseline passed 66 unit tests and 7 GUI integration tests. Final results: **90 repository unit tests, 6 isolated runtime tests, and 15 GUI integration tests passed** (4 Stage 2, 3 Stage 3, 8 Stage 4). The launcher opened successfully under offscreen Qt. A fresh five-second AuK run completed using hybrid GPU/NPU encoding and Vulkan Qwen/generator/decoder inference, with one performed inference chunk and no reused chunks. All three isolated detection/transcription/pause environments passed `pip check`. Original and denoised SHA-256 checks passed (`hashes-verified.txt`).

Measured on this laptop, using fresh local inference:

| Workload | Audio duration | Processing duration | Real-time factor | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Silero 6.2 ONNX CPU, initial stress run | 1,800 s | 7.13 s | 0.00396 | 91.6 MiB |
| Silero final run with transcription running | 1,800 s | 10.18 s | 0.00565 | 91.4 MiB |
| CrisperWhisper Small CTranslate2 CPU INT8 | 1,800 s | 621.84 s | 0.34547 | 1,059.5 MiB |

Silero analysis time includes temporary decoding and scoring; the final full worker took **11.13 seconds**, including initialization, hashing and result serialization, as measured by `/usr/bin/time -v`. The 30-minute fixture repeats the existing recording. CrisperWhisper produced **3,959 timed words across 15 application checkpoint blocks**. Concurrent CPU/GPU verification affected throughput; these are observed runs, not isolated comparative benchmarks.

VAD-only rules evaluated 490 candidates in 0.037 seconds; combining the completed transcript produced **445 candidates in 0.364 seconds**. Auto-selection remained off and all candidates required review, so the saved summary has zero selected savings. Auditioning three proposed reductions rendered a **48.212-second** context preview with **0.436 seconds removed** and zero fade overlap. The Stage 3 Remove preview matched its expected **2.995 seconds**, including its 5 ms crossfade overlap. Source hashes matched after both long inference and preview generation. Audible quality was not verified.

 The extended suites and measurements are recorded in `artifacts/stage4/`; `verification.json` contains the combined stress, preview and integrity evidence when generated by `scripts/verify_stage4.py`.

Reproduce checks:

```bash
.venv/bin/python -m unittest discover -s tests
.venv-pauses/bin/python scripts/test_stage4_runtime.py
QT_QPA_PLATFORM=offscreen /usr/bin/python3 scripts/test_stage2_gui.py
QT_QPA_PLATFORM=offscreen /usr/bin/python3 scripts/test_stage3_gui.py
QT_QPA_PLATFORM=offscreen /usr/bin/python3 scripts/test_stage4_gui.py
.venv-pauses/bin/python scripts/verify_stage4.py
sha256sum -c artifacts/stage4/hashes-before.txt
```

The verification script uses the stress WAV, VAD JSON and transcript JSON generated during this implementation. Runtime tests independently create deterministic stereo audio, exercise resampling and cancellation, initialize the real offline ONNX model, reject corrupt models, and verify exact preview duration and hash preservation. Unit tests cover punctuation/paragraph rules, threshold changes, silent/uninterrupted/short recordings, word protection, malformed timestamps, breaths/coughs, merging, overlap unions, manual boundaries, source binding, presets, imports and migration. GUI tests cover real Silero, cache reuse, previews accepted by Qt multimedia, manual targets, presets, filters, restoration, persistence, upstream refresh, cancellation and background rules. Existing YAMNet and CrisperWhisper integration suites are retained.

## Manual acceptance

1. Launch `./auk-gui`. Denoise or reopen a processed recording in Unwanted Sounds. Confirm all four tabs and that Pauses shows the identical denoised path and metadata.
2. In Pauses, Analyze Speech Activity, then Detect Pauses. Without a saved transcript, confirm the contextual reliability notice. Transcription is never started automatically.
3. Change category limits, threshold and presets; confirm cached speech activity is reused. Save a custom preset, restart, and check restoration.
4. Select a row, waveform region or adjacent transcript word. Test seeking, zoom/scroll, time/savings/type/review filtering, and upstream overlays.
5. Double-click a pause, edit its boundaries/category/target, approve or reject, then recalculate. Confirm safe manual decisions survive. Extend into speech and confirm a conflict blocks a cut.
6. Select consecutive rows and compare Preview Original With Context and Preview Reduction. Listen especially for soft consonants, breaths and room tone. Restore Original Duration, then edit again if desired.
7. Approve a filler or cough removal upstream; observe merged/revised pause candidates and combined estimates. Change the decision and confirm VAD is reused.
8. Export/import pause JSON and restart to check decisions and targets. Change denoised input and confirm old VAD/proposals disappear. Cancel analysis and confirm reviewed decisions remain.

## Detection and validation limits

No human-annotated natural long recording or actual listening session was available. Synthetic timestamp assertions establish deterministic protection, not natural-speech boundary accuracy. Music, quiet breathing, environmental sounds, untranscribed speech and hallucinated or misaligned words can remain ambiguous. Classification is punctuation-based and does not understand dramatic intent. Auto-selection is off by default; uncertain regions should be auditioned.

The 30-minute stress fixture repeats available speech and tests throughput, checkpoint seams and memory behavior; it does not establish accuracy on diverse 30-minute narration. Multi-hour inference and very large Qt tables/project JSON remain unmeasured. Scores and transcript metadata remain linear in recording length even though decoded audio memory is bounded. Preview tests verify generated samples and multimedia duration, not perceived transitions or physical speaker output. No Stage 5 final editor was implemented.
