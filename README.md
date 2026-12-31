# Talk Talk — local seven-stage audio cleanup

The desktop application has eight tabs: Noise Removal, Unwanted Sounds, Filler
Words, Pauses, Audio Editing, Voice Leveling, Stills, and Video. Audio Export is
available from the File menu. Audio processing is local;
reviewed decisions, source/output timelines and verified audio artifacts persist
in project state. `./audio-cleanup` runs the same services without the GUI.

Use **File → New Project…** to choose a project folder, optionally select source
audio, then click **Create Project**. You can select M4A recordings (AAC or Apple
Lossless) directly. FFmpeg decodes them locally for noise removal.
The app copies the source file into the project folder and shows its audio
details in the first tab. You can also create
an empty project and use **File → Import Source Audio…** later. Settings and edit
decisions save automatically to the folder's `pipeline.json`; processing artifacts
stay alongside it. The app reopens the last loaded project on startup. Use
**File → Open Project…** (Ctrl+O) to switch projects. New projects start with no
source selected.

AuK-Flash edits audio locally on this Intel Meteor Lake laptop, with a trained VAE encoder split across the integrated GPU and NPU and Qwen, the four-step generator, and decoder on Vulkan. The default uses validated Q8 GGUF weights. The original PyTorch CPU reference and OpenVINO FP32 generator remain available. System libraries are unchanged.

```bash
scripts/setup_all.sh
./auk-local diagnose
./auk-local verify-models
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --device hybrid
```

Setup downloads pinned original and GGUF checkpoints, verifies release hashes, installs project-local Intel runtimes, builds the patched Vulkan engine, and exports trained OpenVINO graphs. It requires Python 3.12, the existing host drivers, and access to the render and accelerator devices. See [development evidence](docs/development.md) and [Stage 1](docs/stage-1-feasibility.md). This remains a development application; subjective audio acceptance is outstanding.

A repaired Vulkan graph rewrite restores the correct four-step timestep schedule. On the English 15-second demonstration, speaker cosine is 0.970 and normalized recognized words are unchanged. Held-out controlled-noise recordings complete through one minute: the 30-second output has zero ASR errors against its human transcript, improved STOI/ESTOI, and about 20 dB lower known-silence noise. A difficult five-second fixture has the same speech errors in the CPU reference and accelerated implementation. These results establish measured behavior on fixtures; they do not guarantee word or identity preservation on every recording. The compact hybrid also completed and was evaluated on a 15-minute fixture. See the development report for timing, memory and quality results.

```bash
./auk-local edit --input recording.wav --instruction "Remove background noise" --output reference.wav --device cpu
./auk-local edit --input recording.wav --instruction "Remove background noise" --output fp32.wav --gpu-backend openvino --quality reference
./auk-local edit --input recording.wav --instruction "Remove background noise" --output f16.wav --quality balanced
./auk-local edit --input recording.wav --instruction "Remove background noise" --output cleaned.wav --resume
./auk-local benchmark-audio --input recording.wav --devices cpu gpu hybrid --output-dir artifacts/my-benchmark
```

`gpu` uses GPU encoding. `hybrid` and `balanced` split the encoder across GPU and NPU. `npu-prioritized` moves one additional validated encoder stage to NPU. `lowest-memory` uses the mapped CPU reference. Profiles set component defaults; `--component vae_encoder=GPU` overrides one placement. Unverified assignments fail. For CPU generator or decoder assignments, select `--gpu-backend openvino`. Actual component devices, timings, progress, estimated remaining time, and cancellation errors are reported explicitly. Ctrl-C retains checksum-protected chunks; `--resume` reuses valid completed work. Output keeps the original sample rate and exact sample count. Configuration persists in `config/default.json`; select another file with `--config PATH` before the command.

`compact` uses Q8 generator/Qwen weights; Vulkan `balanced` uses an F16 generator with Q8 Qwen. On a matched 15-second fixture, compact took 60 seconds versus 75 for F16 and reduced measured system memory pressure by about 2 GiB. Linux file cache, shared GPU allocations, process RSS, and swap are distinct; retain whole-system telemetry when benchmarking. Accelerator jobs are serialized to control shared-memory pressure. `benchmark` measures synthetic operator capabilities, while `benchmark-audio` executes trained AuK. Quality evaluation is separate from timing.

Optional `--postprocess original-phase --suppression-strength 0.8` applies a classical spectral suppression mask derived from AuK output to the original audio phase. It is complementary processing, with separate metadata. On one difficult fixture it improved speaker similarity while reducing noise, but did not fix the recognized-word errors. It is opt-in. AuK inference alone does not perform filler-word removal or pause shortening; later reviewed stages handle those edits. Generic studio quality and artifact-free podcast editing are not established guarantees.

The reusable Python API exposes progress dictionaries and cooperative cancellation:

```python
from threading import Event
from auk_local.editor import EditOptions, edit_file

cancel = Event()
report = edit_file("recording.wav", "Remove background noise", "cleaned.wav",
                   EditOptions(device="hybrid"), progress=print, cancel=cancel)
```

Run API consumers under `scripts/with-hardware.sh .venv/bin/python your_script.py` to select the local Intel libraries. Neural inference never silently falls back to another processor. Native build hashes prevent using an outdated binary after changing the source patch.

```bash
.venv/bin/python -m unittest discover -s tests
scripts/with-hardware.sh .venv/bin/python scripts/capability_suite.py
.venv/bin/python scripts/build_flow_probe.py --probe broadcast
scripts/with-hardware.sh .venv/bin/python scripts/test_vulkan_broadcast.py
```

For optional CPU noise suppression with RNNoise, install its pinned local library and use the separate `denoise` command.

```bash
.venv/bin/python scripts/setup_rnnoise.py
./auk-local denoise --input recording.wav --output suppressed.wav --strength 0.4
```

### Fedora KDE desktop app

Run `./auk-gui` to open the Qt editor. It uses Fedora's system Python with PySide6 and runs inference in the existing project environment. The window provides file pickers, WAV and FLAC output, editable instruction presets, device and precision selection, progress, cancellation, and chunk recovery. Run `scripts/install_desktop.sh` to add **Talk Talk** to your desktop and personal application menu.

On a computer without an Intel NPU, setup prepares the CPU reference path and Noise Removal selects **CPU reference**. This path is slower and uses substantial memory; the GPU and NPU profiles require compatible devices.

A short bell plays when processing, analysis, transcription, rendering, export,
or still generation completes successfully. Background file loading, automatic
pause-rule updates, preview playback, failed jobs, and cancelled jobs stay quiet.

The **Stills** tab follows Voice Leveling. First transcribe audio in Filler Words,
then open **Settings → Stills** to select the AI provider (currently OpenAI), enter
the prompt and image model names, and browse to your API key file.
**Generate Prompts** uses Dream_TTV's sentence splitter, full-document
planning, visual continuity, and validated batches to create one standalone prompt
per transcript sentence. Click a sentence to inspect its prompt; Ctrl/Shift-click
to select multiple stills. Select two or more consecutive rows and click
**Combine** to make one still covering their text in order. Combined stills save
with the project and can be combined again with adjacent rows. Existing prompts
are joined into one illustration prompt; click **Generate Selected** to create
the combined image. You can also combine rows before generating prompts.
**Generate Missing** fills in missing images across the transcript, creating any
missing prompts first. It skips completed images and replaces missing files.
**Generate Selected** and **Generate All** generate
pending images. **Generate Selected** creates missing prompts for the selected
rows automatically before generating their images. **Regenerate** creates another
version of the selected images and keeps earlier versions. Double-click a gallery
image to open it.

Prompt generation uses OpenAI structured output. Images use OpenAI's Images API
(default `gpt-image-2`; projects using the previous `gpt-image-1.5` default on
OpenAI are upgraded automatically). Image errors show the service's explanation
along with guidance for the relevant settings. The API key file must contain only the key; its full
folder and file path is saved with the project. The key is read from that file
when generation starts and stays in memory. Leave the file field blank to use
`OPENAI_API_KEY`. Prompt
requests send the full text shown in Stills. Stills omits words marked for
approved, enabled removal unless excluded from the edit. This works before
rendering audio and leaves the original transcript intact. Image requests send the illustration
prompt. These services may charge for API usage. See the
[Images API reference](https://developers.openai.com/api/reference/resources/images/methods/generate).

Project settings, prompts, and image history save automatically. Files live in
the project's `stills/` folder, including resumable prompt checkpoints and review
Markdown. Generate Prompts resumes matching saved progress; changing the
transcript, prompt model, endpoint, or art direction starts a new storyboard.
Earlier images remain in the gallery. Cancel stops after the current request
returns (up to 180 seconds for prompts or 300 seconds for an image), preserving
completed work. Audio rendering and export remain separate from still generation.

### Video timeline and Kdenlive export

The final **Video** tab uses the current verified **Voice Leveling** output.
Generate sentence stills in **Stills**, then click **Build Timeline from Stills +
Leveled Audio**. The timeline places images using retained word timestamps on the
edited audio timeline, including shortened pauses. Fully removed sentences are
omitted. The first still covers leading audio, each still holds until the next
sentence starts, and the last covers the end. Missing stills stop the build and
identify the sentence to generate. A changed audio artifact requires rebuilding.

Click the thumbnail timeline or drag the playback slider to seek. **Play / Pause**
previews narration with moving stills. Every still starts with a camera movement;
choose zoom in/out, horizontal, vertical or diagonal pans, or a static hold in its
row. Choose an earlier generated image version or edit a still's start time in
seconds; cuts snap to video frames and remain consecutive. The timeline zoom
slider controls horizontal magnification. Cuts, versions and movements save with
the project. Rebuilding resets cuts and selects the latest generated images while
preserving camera choices for the same transcript.

**Export to Kdenlive…** lets you choose a destination folder. It creates a new
`Talk Talk Video/` package (numbered if already present), containing a native
`.kdenlive` project and a `media/` folder with the selected stills and leveled
narration. Images have separate editable Transform keyframes and narration has
its own audio track. The preview and export share camera geometry. Output is
1920 × 1080 at 30 fps, with images cropped to fill the frame. Move the whole
package together; media paths are relative. Existing exports are preserved and
cancelled or failed packages are removed. Open the project in Kdenlive 23.04 or
newer to continue editing or render a video file.

The package also includes `Title_&_About.txt`: five title options and an
About paragraph ready to copy into an online video post. Export uses the prompt
text model from Stills (rather than the image model), with the leveled narration
as context. This makes an additional AI request using your Stills connection and
API key settings. Any nonempty About length is accepted. Invalid titles or empty
About text get one correction
attempt; if generation fails, the export reports the error and removes the
incomplete package so you can retry.

The native exporter was adapted from `/home/cport/Git/prose_to_video`. Automated
checks cover edited-word timing, camera framing, GUI edits/reopening, cancellation,
and an MLT render after relocating the package and deleting the original media:

```bash
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m unittest discover -s tests -p 'test_video.py' -v
```

### Unwanted Sounds pipeline stage

The Qt app now has Noise Removal and Unwanted Sounds tabs. Install the isolated,
CPU-only YAMNet detector with `scripts/setup_detection.sh`, then run `./auk-gui`.
AuK output automatically becomes the next tab's input. Review approximate sound
events on the waveform and table, adjust decisions, and export/import JSON.
This stage never edits audio. See [Stage 2 setup, behavior and verification](docs/stage-2-unwanted-sounds.md).

### Filler Words pipeline stage

The third tab provides local CrisperWhisper 2.0 verbatim transcription, timed
filler candidates, a persistent custom dictionary, interactive transcript review,
and temporary audio edit previews. Click **Transcribe Audio** and accept the
first-run download to install the separate CPU environment and selected model.
Transcription starts automatically after setup. For command-line setup, run
`scripts/setup_transcription.sh`. Small with the specialized
CTranslate2 INT8 backend is the measured default; Medium, Turbo, PyTorch CPU and
optional English forced alignment are selectable. Standard model weights use a
non-commercial research license. Both detector tabs use the unchanged denoised
recording. See [Stage 3 implementation and verification](docs/stage-3-filler-words.md)
for setup, measurements, tests, manual review instructions and remaining limits.


### Stage 4 Pauses

The fourth tab detects speech locally with pinned Silero VAD 6.2 ONNX CPU inference, combines cached scores with existing word timestamps and upstream decisions, and proposes configurable pause reductions without editing input audio. Install its isolated runtime with `scripts/setup_pauses.sh`, then launch `./auk-gui`. Analyze Speech Activity once, Detect Pauses, adjust presets/limits, review boundaries and targets, and audition original or shortened context. [Implementation and validation report](docs/stage-4-pauses.md).

### Stage 5 Audio Editing

The fifth tab compiles reviewed unwanted-sound, filler and pause decisions into a
source-sample edit plan, resolves overlapping edits, and renders a separate local
lossless WAV. It provides conflict review, temporary full previews, mapped A/B
waveforms/playback, configurable transitions, timeline JSON and a derived
transcript. The rendered artifact is registered for future Voice Leveling;
Stage 6 consumes that artifact in the Voice Leveling tab. See [Stage 5 implementation, measurements and listening instructions](docs/stage-5-audio-editing.md).


### Stage 6 Voice Leveling

The sixth tab provides local FFmpeg dynamic leveling, independent compression,
two-pass loudness normalization, mapped speech/reduced-sound protection, persistent
presets, full-context previews, synchronized A/B waveforms and loudness/gain graphs.
Open **Settings → Voice Leveling…** to configure presets, the leveling method,
normalization, compression, and speech protection. Changes save automatically.
It writes a separate verified lossless WAV with exact timing, registers it for the
future Export stage and reports peak/protection constraints that prevent target
loudness. Run `./auk-gui`. See [implementation, settings, measured evidence and
listening instructions](docs/stage-6-voice-leveling.md). Stage 7 provides Export and pipeline automation.


### Stage 7 Export and complete pipeline automation

The seventh tab exports verified lossless pipeline artifacts to WAV, FLAC, MP3,
AAC/M4A, Ogg Vorbis and Opus when the local FFmpeg encoder is available. Editable
persistent presets, metadata, independently measured output validation, cleaned
transcripts/subtitles, timeline mappings, edit decisions and hashed portable
bundles support downstream video workflows. The default source is current Stage 6;
stale output never selects an earlier source silently. Global pipeline controls
provide manual, assisted and automatic service execution with persistent review
stops, conservative decisions, cancellation and resume.

```bash
./auk-gui
./audio-cleanup capabilities
./audio-cleanup create --project episode.json --input recording.wav
./audio-cleanup run --project episode.json --mode assisted
./audio-cleanup export --project episode.json --export-preset 'Video Narration' --output-dir output
```

The Stage 6 short-recording regression is measured and flagged. Its optional
`retain-edited` quality fallback explicitly records retention of Stage 5 audio;
no preset is silently changed. See the [Stage 7 implementation report](docs/stage-7-export-automation.md)
for settings, CLI/JSON configuration, measurements, bundles, listening locations,
manual testing and remaining acceptance gaps. Numerical validation does not
establish audible quality.

### Installation and isolated environments

Run existing setup scripts from this repository, without modifying host drivers:

```bash
scripts/setup_all.sh             # AuK, project-local Intel runtimes and models
scripts/setup_detection.sh       # .venv-detection: YAMNet CPU
scripts/setup_transcription.sh   # .venv-transcription: CrisperWhisper CPU
scripts/setup_pauses.sh          # .venv-pauses: Silero ONNX CPU
```

AuK/DSP use `.venv`; the Qt desktop uses Fedora's Python/PySide6. Preserve all four
environments and model caches for offline operation. FFmpeg and FFprobe must be
installed on the host; Export introduces no new AI models or Python dependencies.
`./audio-cleanup capabilities` inspects encoders and environment paths without
running model inference. Earlier stage reports document pinned model hashes,
licenses and detailed installation. Setup can require network access; normal
processing and export are entirely local once installed.

Voice Leveling quality refinement keeps all seven stages and the existing default.
See [Phrase-Aware Leveling and quality guards](docs/stage-6-voice-leveling.md),
[recording, annotation and listening instructions](tests/fixtures/real_audio/README.md),
and [measured refinement results](docs/quality-refinement-results.md).
