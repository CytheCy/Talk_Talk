# Stage 7: Export and pipeline automation

Implemented locally with existing FFmpeg/FFprobe, NumPy, SoundFile and Qt. No
packages, drivers, model weights, or isolated model environments were replaced.
Launch with `./auk-gui`; seven tabs preserve the previous stage interfaces.

## Architecture

- `auk_local/exporting.py`: encoder discovery, validated configuration, editable
  project presets, source verification, metadata, subtitles, independent decode
  measurement, atomic bundles, standalone files and SHA-256 verification.
- `auk_local/export_gui.py`: seventh tab, worker processes and global pipeline
  controls. CPU export stays out of Qt's event thread. Other stage tabs are
  disabled during export; all tabs are disabled during orchestration.
- `auk_local/automation.py`: service orchestration with stage-specific dependency
  signatures, on-disk checkpoints, review points, cached result verification,
  conservative approval policies, cooperative cancellation, process groups and a
  nonblocking project lock shared by CLI export/orchestration operations.
- `auk_local/cleanup_cli.py` and `audio-cleanup`: GUI-free JSON command interface.
- Stage 6 engine 1.8 adds a consistency guard, an explicit fallback and avoids
  cross-phrase balancing when fewer than two speech phrases exist.

Pipeline JSON remains version 2 with additive settings, automation and export
records. Companion JSON uses version 1, retaining existing stable word/event IDs
and source hashes. A bundle manifest inventories relative file paths, sizes and
SHA-256 hashes, audio configuration, decoded measurements, validation, source
provenance, timing limitations and processing versions. A manifest does not hash
itself. `verify_bundle()` checks all inventoried files and prevents path traversal.

## Formats and presets

Actual installed encoders: `pcm_s16le`, `pcm_s24le`, `pcm_s32le`, `pcm_f32le`,
`flac`, `libmp3lame`, `aac`, `libvorbis`, `libopus`. Only discovered encoders appear
in Export. Availability is necessary, but particular bitrate/rate combinations
can still be rejected by an encoder (for example high Vorbis bitrates at 24 kHz).
Errors include FFmpeg's explanation; encoding never changes settings silently.

| Preset | Container / codec | Rate | Channels | Encoding |
|---|---|---|---|---|
| Master Recording | WAV / PCM | preserve | preserve | 24 bit |
| Podcast | MP3 / LAME | 48 kHz | mono | 128 kbps |
| High-Quality Podcast | MP3 / LAME | 48 kHz | preserve | 192 kbps |
| Video Narration | WAV / PCM | 48 kHz | preserve | 24 bit |
| Lossless Archive | FLAC | preserve | preserve | compression 5, 24 bit |
| Web Audio | Opus | 48 kHz | mono | 96 kbps VBR |
| Custom | editable | editable | editable | editable |

Create presets by Duplicate; edit and Save; rename, delete custom presets,
import/export versioned JSON, and restore built-in defaults. Presets and selection
are project-persistent. These are starting points, not publishing certifications.
Zero rate/channels means preserve. Export never reruns leveling or normalizes by
default. Triangular dithering is requested when converting floating or wider PCM
to integer PCM/FLAC. WAV bit depth selects its integer PCM encoder; floating WAV
uses `pcm_f32le`. File-size estimates are approximate; FLAC is shown as variable.
Stereo downmix requires acknowledging a cancellation/level-change warning.
Cover artwork is supported for MP3, M4A and FLAC; select its path in Artwork.

## Source, validation and quality

Default source is the currently registered valid Stage 6 artifact. Earlier
original, denoised or edited artifacts require explicit selection. Missing/stale
sources never cause fallback. Every export hashes the lossless source before and
after processing; lossy pipeline inputs are refused. Project artifacts cannot be
overwritten by standalone export.

Validation independently probes and decodes every encoded file and measures
integrated loudness, true peak, clipping, speech variation where mapped evidence
exists, channels, sample rate, duration, samples, metadata and size. WAV with
unchanged rate/channels must retain exact sample count. Other lossless duration
tolerance is one sample; lossy tolerance is max(120 ms, 2048/rate). Opus uses its
48 kHz playback clock. Lossy validation always reports player-dependent encoder
delay/padding uncertainty even when FFmpeg's decoded count is exact. Lossless WAV
remains the frame-accurate video authority. No universal playback-delay correction
is claimed. Container duration and decoded duration delta are both recorded.

States are Passed, Passed with warnings, Failed, and unavailable measurements
are null/Not measured. Corrupt or incompatible sources and failed codec/timing
checks block publication. Unmet targets, transcript uncertainty, conflicts,
clipping and excessive peaks require explicit warning acceptance. An optional
corrective export applies conservative uniform attenuation (1 dB extra headroom)
to a separate encode; it never edits Stage 6. The resulting file is measured again.
Numerical improvement is not a claim of superior audible quality.

Incomplete outputs live in private temporary directories and are removed on
ordinary failure/cancellation. Completed bundles are published by directory
rename; standalone files by same-filesystem hard link after validation. Collisions
offer cancel, rename or explicit overwrite. Overwrite retains the previous output
with a `.previous-<timestamp>` suffix. Previous successful exports are never
silently deleted. Abrupt SIGKILL/power loss can leave a private directory for
manual inspection/removal; completed exports remain separate.

## Transcript and companions

Enable each companion independently: TXT, Markdown, timestamped TXT, word JSON,
SRT, WebVTT, original verbatim transcript (TXT, Markdown, word JSON, SRT and WebVTT), timeline, master edits/decisions,
measurements and report. Cleaned words come from the Stage 5 derived transcript
copied unchanged by Stage 6; source timestamps are never relabeled as edited.
Partially removed/ambiguous crossfade words retain review flags and source times.
Unmapped words are omitted from subtitles and retained with null timing in word
JSON. Subtitles clamp overlapping intervals into monotonic, positive intervals;
maximum words and seconds per cue are configurable. Original transcript exports use `original.*` filenames and are explicitly labeled
`source` in JSON/manifest; they use the Stage 3 denoised timeline. The separate
`leveling.json` companion exports the persisted voice settings and output record.

Example bundle (actual bundles under `artifacts/stage7/end-to-end/exports`):

```text
real-speech/
  real-speech.wav
  real-speech.mp3
  real-speech.txt
  real-speech.srt
  real-speech.vtt
  real-speech.words.json
  real-speech.original.json
  real-speech.timeline.json
  real-speech.edits.json
  real-speech.measurements.json
  real-speech.report.md
  real-speech.manifest.json
```

Summary uses persisted plan rows/decisions and actual sample-count differences,
so overlapping removed time is not double-counted. Applied operation counts count merged operations once; included event-decision
counts are reported separately with distinct stable IDs. Proposed, applied, rejected and
unresolved are distinct. Original loudness is unavailable unless an original
measurement exists; it is not inferred from Stage 5. History contains available
stage settings, versions and timings; missing historic device/timing information
is not fabricated.

## Automation and CLI

Global controls: Run, Pause After Current Stage, Resume, Cancel, Restart Failed.
The JSON configuration editor exposes enabled stages, review stops and policies.
Manual mode leaves execution to individual tabs/CLI stages. Assisted/automatic
use the same orchestrator, with configured review stops. Stage status persists
across restarts. Changing a stage-specific dependency invalidates its signature;
valid cached stages are retained. Interrupted running checkpoints become Cancelled
and retry on resume. A disabled dependency must have an existing valid artifact;
otherwise execution fails with a dependency error.

Review stop values: `noise`, `unwanted`, `fillers`, `pauses`, `editing`, `leveling`,
`before-editing`, `before-export` (or `before-<stage>`). Quality warnings stop unless
`confirm_quality` is explicitly true. `uncertain` is `preserve` (default) or `review`.
Automatic approval flags are `approve_vocal_fillers`, `approve_sounds`,
`approve_pauses`, and `sound_score`. All default false. Uncertain boundaries,
speech overlap, conflicts and context-dependent fillers cannot gain automatic
approval. Scores are ranking thresholds, not calibrated probabilities. Existing
explicit manually reviewed decisions are retained. Scoped `manual_rules` may match source_id, stage, category, action and a positive
maximum_duration; they apply only to unambiguous candidates. Speech overlap and
review flags still block their approval.

```bash
./audio-cleanup capabilities
./audio-cleanup create --project episode.json --input recording.wav
./audio-cleanup status --project episode.json
./audio-cleanup stage --project episode.json --stage noise
./audio-cleanup run --project episode.json --mode automatic --config automation.json
./audio-cleanup run --project episode.json --config automation.json --resume
./audio-cleanup export --project episode.json --export-preset 'Video Narration' --output-dir output
./audio-cleanup export --project episode.json --source edited --standalone --output-dir output
./audio-cleanup validate --project episode.json --file output/recording/recording.wav
./audio-cleanup report --project episode.json --output report.json
```

`--preset natural-narration` selects the existing Stage 6 preset. Export preset
names match the table (including spaces). JSON stdout is machine-readable; progress
JSON goes to stderr. `--output` additionally writes the result JSON. Exit codes:
0 success, 1 failure, 3 review required, 130 cancellation. No GUI opens. Missing
model environments are reported by subprocess startup and do not install models.
See `artifacts/stage7/automatic.json` for a measured, explicitly warning-accepting
configuration; choose policies for your material instead of copying it blindly.

## Regression investigation and measured evidence

Reproduce with `.venv/bin/python scripts/investigate_stage6.py`.
`artifacts/stage7/regression.json` contains full before/after measurements, mapped
speech evidence, filter chains, normalization modes and representative WAVs.
The cached Stage 5 recording has 106,368 samples at 24 kHz and one speech phrase.
Consequently its consistency metric uses 400 ms active windows, not comparison
between multiple phrases. The VAD is source-mapped through the Stage 5 timeline.

| Operation | Speech variation dB |
|---|---:|
| Stage 5 input | 8.715 |
| Dynamic only | 10.151 |
| Compression only | 8.326 |
| Loudness only | 7.773 |
| Speech-aware envelope only, identity candidate | 8.715 |
| Combined / Balanced Narration | 10.129 |
| Natural Narration | 7.572 |
| Strong Leveling | 12.762 |

The isolated identity-envelope test separates protection from FFmpeg dynamic
processing. Dynamic processing is the contributor in this ablation; non-speech
caps and smoothing subsequently constrain the gain near mapped boundaries.
Compression alone improves this metric. Short loudnorm can use dynamic fallback;
its actual mode is recorded. Cross-phrase balancing now requires at least two
phrases, although that safeguard does not resolve this particular regression.
Protection limits remain intact. No fixture-specific preset substitution occurs.

The new guard flags worsening of at least max(1 dB, 10% of input variation).
Default `fallback=none` retains the selected render and reports the warning.
Explicit `fallback=retain-edited` retains Stage 5 audio byte-for-byte when the guard
fires, recording requested settings, rejected measurements, reason and delivered
behavior. `fallback-evidence.json` proves exact retention on the cached recording.
The original algorithmic regression remains present in Balanced/Strong; mitigation
is explicit guard/fallback or user selection of a gentler preset, not a claim of
universal quality resolution.

Fresh real-speech automatic/CLI Stages 1–7 took 42.97 s (first run), with 28.83 s
AuK, 0.94 s YAMNet, 7.60 s CrisperWhisper, 0.87 s pause analysis, 0.50 s editing,
1.60 s leveling and 2.26 s export. Whole-command maximum RSS including child
processes was 891,560 KiB (870.66 MiB); this is not accelerator/device memory.
A second fresh run with explicit fallback took 42.49 s, maximum RSS 891,724 KiB.
Final-run settings and per-stage timings are persisted with its project.

Near-two-hour repeated-speech export of WAV+MP3 including independent validation
took 87.42 s. Python peak RSS 221.84 MiB; peak child RSS 137.77 MiB. WAV size
506,995,338 bytes, MP3 112,666,797 bytes. Both decoded to exactly 168,998,400
samples on this build, duration delta zero. True peaks were -2.9 dBTP (WAV) and
-3.3 dBTP (MP3). WAV passed; MP3 passed with timing uncertainty warning.
`stress-evidence.json` records full results and verified source integrity.
This fixture does not establish genuine long-form narration quality.

`workflows.json` records manual individual-stage cache reuse, assisted stop and
resume after reopening the project, fully automatic execution, cancellation of a
real long export (exit 130), temporary cleanup and integrity of successful bundles.
The manual check reuses independently rendered stage artifacts; a fresh human
click-through of every stage has not been performed.

## Tests, listening and remaining gaps

Baseline: 127 unit tests and 25 offscreen Qt tests passed before changes.
Final coverage: all 127 existing unit cases and 29 Stage 7 cases pass (156 total).
The last full-suite invocation ran 155 cases before the merged-summary test was
added; the final focused invocation ran all 29 Stage 7 cases. Three targeted
resume/policy checks were repeated after the live-worker status correction.
All 28 Qt integration tests passed. New tests
exercise actual encoding across all six formats, metadata, conversion, sample
counts, hashes, bundles, subtitles, atomic cleanup, collisions, preset CRUD,
conservative decisions, review/resume, dependencies, locks and CLI. Final logs
are `artifacts/stage7/unit-tests-final.log` and `gui-tests-final-lock.log`.

For manual testing: launch `./auk-gui`; open real speech; run/review the six prior
tabs; verify Export selects Stage 6; choose companions/formats; export; inspect
validation; audition WAV and compressed output; test a stereo downmix, warning
confirmation, cancellation and resume. Try stale leveling settings and ensure
Export refuses that source. Verify the exported subtitle against spoken words.

Representative listening material: `artifacts/stage7/regression/*/leveled.wav`,
`artifacts/stage7/speech-aware-only.wav`, `artifacts/stage7/fallback/*/leveled.wav`,
and actual fresh bundles. Earlier contextual listening clips remain in
`artifacts/stage6/listening-samples`. No human listening occurred during this work.

Remaining validation gaps: project summary/history is shown as expandable JSON
rather than a dedicated graphical dashboard; encoder controls do not enumerate
every admissible bitrate/rate combination (unsupported combinations fail with the
encoder error). Original subtitles intentionally retain source timestamps under
explicit original filenames, so they are not synchronized to edited audio.
SIGKILL/power-loss cleanup, universal player delay behavior, human-annotated pause
accuracy, human listening and genuine long narration quality remain unverified.

Project mutations are serialized across CLI operations. A GUI holds a project
lease for its lifetime; another GUI or external CLI writer must close/wait before
using that project. Direct GUI worker children may acquire the operation lock.
GUI action guards prevent starting export/pipeline while another stage is busy.
Manual operation across the earlier six tabs retains their existing controls.
Cover-art tests verify actual attached pictures in MP3, M4A and FLAC.
