# Stage 2: local unwanted sound review

Run `./auk-gui`. Noise Removal retains the existing AuK subprocess, presets, device profiles (including Vulkan and NPU), precision choices, recovery, progress, cancellation, and external output playback. Successful output is inspected and automatically becomes the Unwanted Sounds input. Reopen Processed Audio also accepts a previously cleaned file. Only these two stages are implemented.

## Installation and offline operation

The detector is installed in **`.venv-detection`**, separately from AuK's `.venv` and Fedora's system PySide6. Python 3.12 and the existing `ffmpeg`/`ffprobe` executables are required. Install with:

```bash
scripts/setup_detection.sh
```

On the **Unwanted Sounds** tab, **Detect Unwanted Sounds** offers to install missing components and then analyze the current audio. You can also click **Install / Verify Model** next to **Reopen Processed Audio** to run the setup script, repair an interrupted installation or verify the model. Downloads require your approval. Once installed, inspection, playback and detection work offline.

Direct dependencies are pinned in `requirements.detection.txt` and the installer uses the full resolved `requirements.detection.lock.txt`. It uses Google's `ai-edge-litert==2.1.0` CPU interpreter with two threads and the XNNPACK CPU delegate. TensorFlow, CUDA, and a cloud account are unnecessary.

Model files live in `$XDG_CACHE_HOME/auk-local/yamnet` (default `~/.cache/auk-local/yamnet`). SHA-256 is checked on installation **and before every detection**. Downloads use temporary files and are published only after verification. Sources:

* Official [YAMNet tutorial](https://www.tensorflow.org/hub/tutorials/yamnet) and [model implementation](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet).
* [Google AudioSet waveform TFLite model](https://storage.googleapis.com/audioset/yamnet.tflite): SHA-256 `e193da5676a2fdb7a3702c10fba62aa27d76f64e4534467443811c1a2ff1667d`.
* [Official class map](https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv): SHA-256 `cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2`. The mutable source URL is deliberately protected by this pinned digest; upstream changes require a reviewed digest update.

The installer also checks the 521-label count and actual labels at the selected indices. Display names map to official labels as follows:

| Display | YAMNet label | Index |
| --- | --- | --- |
| Coughing | Cough | 42 |
| Sniffing | Sniff | 45 |
| Sneezing | Sneeze | 44 |
| Throat clearing | Throat clearing | 43 |
| Breathing | Breathing | 36 |
| Gasping | Gasp | 39 |
| Panting | Pant | 40 |
| Wheezing | Wheeze | 37 |
| Snorting | Snort | 41 |
| Burping | Burping, eructation | 53 |
| Grunting | Grunt | 34 |
| Groaning | Groan | 33 |

Breathing is disabled by default. If a breathing score reaches the configured cutoff while the category is off, the completion message points to **Settings → Unwanted Sounds**. Enable Breathing there and rerun detection to review possible matches. Filler words are outside this detector's scope.

## Analysis and limitations

When a window meets the category score cutoff but the recording-wide volume check finds no sustained sound, the detector checks for a rise above that window's own background level. These quieter candidates still have to meet the minimum duration. They always require review and start unchecked, even with automatic selection enabled.

The worker hashes and probes the input, decodes a temporary 16 kHz mono float WAV, and reads bounded windows of 15,600 samples with a 3,840-sample hop (0.975 s inputs every 0.24 s). These inputs yield YAMNet's approximately 0.96 s feature patches. The original and denoised files are read only. Analysis disk space is about 230 MB per hour; source audio is never loaded in full. Ten-millisecond RMS and zero-crossing features, relevant category scores, speech scores and timestamps are retained during refinement. Full waveforms are not retained in memory. Waveform previews retain at most approximately 12,000 min/max pairs, generated in a subprocess.

Refinement intersects overlapping classification evidence with adaptive local energy islands, fills very short energy gaps, retains distinct valleys, pads boundaries, merges short same-category fragments, and suppresses competing labels on the same acoustic region. Zero-crossing consistency flags steady voiced or noise-like regions for review. Model scores are ranking evidence, **not calibrated probabilities**. Energy boundaries are estimates; overlapping speech and quiet sniffs remain difficult. There is no claim of word-level or sample-accurate boundaries, or of measured detection accuracy on a labeled cough/sniff corpus.

Speech protection uses conservative YAMNet speech/whisper scores across the full classification window. It is **not a word aligner or dedicated VAD**. Possible speech overlap, competing labels, weak evidence, single-window support, and continuous acoustic regions require review. Automatic selection is off by default; when enabled, only strong, multi-window, acoustically supported events without review flags are selected. Speech-flagged events are always reviewable and never automatically selected. With protection enabled their proposed action defaults to Keep; disabling protection proposes Remove, still requiring manual inclusion. Explicit manual inclusion and Select All remain user decisions. Settings do not apply edits to audio.

## Reviewing events

Play/Pause/Stop and the seek slider use Qt Multimedia because the original AuK UI only launched an external player. The original Open Output behavior remains available. Click the waveform to seek/select events; select a table row to navigate to it. Zoom and horizontal scrolling work on cached peaks. Filled versus faint/dashed overlays indicate included versus excluded events; a heavier outline identifies the selected event. Category colors are stable.

Sort by clicking column headings. Filter by category, text, or the numeric Start/Duration/Detection Score range controls. Double-click a row or use Adjust / Action to change timestamps, category, inclusion, action and negative gain in dB. Manual entries have no model score. With Context plays 1.5 seconds on either side; Play Selected Event stops at the event end. Delete removes a decision, not audio. Remove, Silence, Reduce Volume, and Keep are instructions for a future editing stage. No shortening, splicing, silencing or gain changes occur here.

## Storage and extension

`$XDG_STATE_HOME/auk-local/pipeline.json` (default `~/.local/state/auk-local/pipeline.json`) stores schema version 1, originals, content-based source identifiers, file metadata, stage status, the current denoised input, settings and edit decisions. AuK outputs are saved automatically in a separate `intermediates` directory and become the Unwanted Sounds input. The Noise Removal tab has no Save As field. Completed runs receive separate files; matching unfinished runs reuse their intermediate path for chunk recovery. Original paths and hardlink aliases are protected from AuK output and decision export. Keep source and intermediate files available to resume work. Previously active processing is marked interrupted after restart; detection can be run again.

Source identifiers are streaming SHA-256 hashes. Upstream changes invalidate downstream stage state and decisions; reopening or restarting rechecks file content. Quick file-stat checks reject changed sources during review, and a final hash rejects changes during inference. JSON import is versioned, bound to the active source hash, and validated before replacing decisions. Invalid timestamps, scores, gain, flags and duplicate IDs are rejected. Imported future-stage category names are allowed. All event times use the unchanged input timeline.

Each event has a stable UUID, source ID, category, bounds, nullable score, model/version/method, action, gain, inclusion, manual-change, speech-overlap and review flags. Timestamped classification evidence and the exact analysis settings are saved separately under `evidence/`. Atomic JSON replacement protects completed state. In-progress results are never attached to another input; cancellation terminates the process group (including FFmpeg), and temporary analysis is cleaned up. Decisions changed during inference take priority over its results.

`pipeline.STAGES` defines all seven stage identifiers. Future tabs can consume the shared state and append decisions without changing the tab container or event schema. `detection.Detector` is the replaceable classification protocol; no model runtime is imported into the GUI process. This version keeps one active session plus processed-file history; JSON export/import transfers event sets between sessions. Run one application instance per state directory.

## Verification

```bash
.venv/bin/python -m unittest discover -s tests
QT_QPA_PLATFORM=offscreen /usr/bin/python3 scripts/test_stage2_gui.py
.venv-detection/bin/python -m pip check
./auk-local verify-models
```

Unit tests cover validation, persistence, source binding, invalidation, export protection, silence, nearby events, padding, thresholds, conservative speech protection and competing labels. GUI integration tests use the installed real model on a stereo 44.1 kHz fixture, exercise previews/playback ranges, sorted event selection, checkboxes, numeric filters, cancellation, file mutation, original hardlink protection and successful AuK-output handoff. A repository denoised fixture was also analyzed using the real model. The handoff test simulates a successful AuK completion; a fresh hardware inference was not repeated for this UI/detector change. Existing AuK model hashes and tests were verified; its environment and engine implementation were unchanged.
