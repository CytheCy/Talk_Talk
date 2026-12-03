# Stage 5: Audio Editing implementation and validation

Stage 5 adds the fifth Qt tab and a local, deterministic rendering engine. It applies reviewed decisions to the unchanged denoised recording and registers a separate WAV as the future Voice Leveling input. Voice Leveling is not implemented. No packages, hardware drivers, inference environments, models, or model caches were installed or changed.

## Components and behavior

- `auk_local/edit_plan.py`: shared compiler, render settings, source-sample timeline, derived transcript. Half-open integer sample intervals use `Decimal(str(seconds)) * sample_rate`, rounded half up, independently at every boundary. No cumulative floating-point timestamp subtraction. Compilation verifies the source hash, actual frame count/rate/channels, event identity, duration, finite timestamps, actions, gains, duplicate IDs, transcript identity, and VAD identity. Even disabled malformed/stale events must be corrected before compilation succeeds.
- `auk_local/audio_editing.py`: cancellable FFmpeg decode and streaming NumPy/libsndfile rendering in blocks of at most 65,536 frames. Intermediate audio is floating-point WAV/RF64. Default output is 32-bit IEEE float WAV; PCM32 and float64 inputs use float64 intermediates/output to preserve their precision. Interleaved channel order, sample rate, and channel count are retained. Unmodified retained samples are copied exactly. No normalization, compression, voice leveling, or speech regeneration occurs.
- `auk_local/editing_worker.py`: isolated `.venv` subprocess with JSON requests/progress/results and cooperative SIGTERM cancellation. The system Qt interpreter requires no new NumPy or soundfile installation.
- `auk_local/editing_gui.py`: master table, sorting, text filters across all columns, independent Include overrides, conflict review by exclusion, links to originating events, settings/presets, progress/elapsed time, full previews, rendering/cancellation, two waveforms, source/output transport, mapped A/B switching, context playback and consecutive-junction audition. Includes numeric timestamp sorting, source conflicts, output junction markers, scrolling and zoom. Restores actual waveform data on reopening a current output. Before preview, output is explicitly a projected timeline with junctions; it has no fabricated amplitude waveform.
- `Pipeline` preserves stale output metadata on upstream decision/settings changes, archives prior outputs when replaced, and exposes `leveling_input` only for current completed output. Changing denoised audio discards the current plan and downstream registrations while retaining previously rendered files/history. Detection/transcription state remains intact when rendering settings change.
- Unwanted Sounds now has explicit Approve/Reject controls, matching the review semantics already present in Fillers and Pauses. Existing detections and decisions are preserved; checking Include alone does not resolve a review-required proposal.

The Standard preset uses 10 ms crossfades, 3 ms boundary fades, 5 ms gain ramps and a 30 ms speech margin. Conservative increases the margin to 60 ms and excludes automatic speech-overlapping proposals. Custom exposes all settings. Changing a preset never enables detections. Manual settings changes select Custom. Zero-crossing adjustment is optional and moves transition-window boundaries inward by at most 1 ms toward low joint channel amplitude; it never expands an approved removal or consumes protected speech.

## Conflict rules

1. Only enabled, approved, resolved events participate. Legacy manually modified unwanted-sound decisions qualify only when they are not rejected or review-required. Render exclusions are stored separately and never modify upstream decisions.
2. Union overlapping, nested and adjacent removals. Every contributing event ID remains in the operation; original event/stage/category metadata remains in plan rows. No interval is removed twice.
3. Recompute pause cuts after previous removals, subtracting their intersecting sample lengths from the requested savings. Allocate centered cuts in surviving available spans, longest first. Transcript words and Silero speech, expanded by the configured margin, protect pause boundaries. Keep spans also protect allocation. An unattainable pause target is a blocking conflict.
4. Keep conflicts with overlapping removal, silence or gain changes. No action overrides an included explicit Keep. Resolve by excluding one decision or editing/reviewing it in its originating tab, then rebuild.
5. Removal intersecting a transcript word without an approved removal associated with that word is a blocking conflict. Authorized partial word cuts remain flagged in the derived transcript.
6. Gain adjustments wholly inside removals are redundant. Elsewhere, overlapping gain envelopes use the minimum gain, never multiplied gains. Conflicting manually modified gain/silence decisions block rendering. A manual removal overlapping manual duration-preserving silence also blocks rendering.
7. Rendering rejects unresolved destructive conflicts and accidental empty output. There is no empty-output confirmation flow; empty output is always refused.

The table distinguishes proposed decisions, included approved decisions, rendering operations, removal unions, and global time saved. Per-row removal savings are attributed once in deterministic source order; crossfade savings appear in the global total.

## Transitions, duration and mapping

Crossfades are configurable from 0–50 ms, with linear or equal-power curves. They adapt to half the available adjacent retained spans and shrink to avoid protected words/speech/Keep margins. Silent joins skip crossfading. Each overlap removes exactly its integer crossfade frame count from output duration. When there is no crossfade, configured duration-neutral entry/exit fades apply where protected boundaries permit. Silence uses entry fade-out/exit fade-in ramps; gain reductions use the gain transition setting. These ramps occur within the approved interval. Equal-power fades can have higher instantaneous peaks on correlated material; floating output avoids integer clipping, but Stage 5 applies no limiter.

Output frames equal retained source frames minus crossfade overlaps. WAV frame count must match exactly; FFprobe decimal duration must agree within one source sample. The real output is validated before publication.

`Timeline.source_to_output`, `output_to_source`, `source_time` and `output_time` return lists. Removed samples return no position. An output crossfade can return two source contributions. Sample queries use half-open frame domains; the endpoint beyond the last frame is not itself a sample. `map_interval` maps retained portions. Versioned timeline JSON stores source/output frame counts, removed regions, retained affine segments, crossfade lengths, junctions and mapped event intervals. `Timeline.from_dict` restores a standalone mapping. Crossfade regions are never advertised as uniquely reversible.

Derived transcript JSON has output `start`/`end`, original `source_start`/`source_end`, mapped interval fragments, source word metadata and edit-review flags. Fully removed words are omitted only when approved removals explicitly associate their IDs. Partially removed, unmapped without justification, or crossfade-ambiguous words remain flagged. Source transcripts and original timestamps remain unchanged in pipeline state.

## Artifacts, caching and recovery

Desktop artifacts live at `$XDG_STATE_HOME/auk-local/editing/`, normally `~/.local/state/auk-local/editing/`:

- `edited-UUID/edited.wav`, `plan.json`, `timeline.json`, `transcript.json`, `manifest.json`;
- temporary auditions use `preview-UUID/` and are explicitly labeled;
- `.preview-cache/` retains verified source decodes and processed gain/fade blocks.

The manifest records output/source identifiers and hashes, plan hash, settings, creation timestamp, sample count/duration/rate/channels/PCM format, FFmpeg/engine/dependency versions and mapping/transcript paths. A complete artifact directory is atomically renamed into place only after file checks succeed. Originals and denoised sources are never output destinations. UUIDs prevent unrelated-file overwrites. Disk-space checks, subprocess failure reporting, permission-error handling, cancellation and temporary-directory cleanup retain the previously accepted artifact.

Full preview keys include source identity, plan hash, settings and FFmpeg/engine/NumPy/soundfile versions. Changed source/decisions/settings cannot reuse an old full preview. Changed plans reuse verified source decoding and applicable processed blocks; assembling a new complete WAV still requires sequential output I/O. Caches and historical renders are retained on disk rather than deleted on invalidation. Clear Rendered Output clears the current registration and retains its artifact/history. There is no automatic disk-quota/LRU eviction; users can remove old preview/history directories when no job is active.

Plan JSON export includes source identity, settings, exclusions and the compiled plan. Import restores validated settings/exclusions and recompiles from canonical current upstream events rather than trusting imported rendering instructions. Use the existing upstream JSON import/export to transfer event decisions themselves.

## Measured evidence

Evidence is under `artifacts/stage5/`; `scripts/verify_stage5.py` reproduces renders, integrity checks, synthetic examples and the stress test after the real model results are available.

- Before changes, the existing unit suite passed **90 tests** (`baseline-tests.log`). Final verification passed **113 unit tests** and **20 Qt integration tests** across Stages 2–5 (`unit-tests.log`, `all-gui-tests.log`).
- A fresh five-second single-speaker `artifacts/reference/input-5s.wav` was denoised with hybrid GPU/NPU encoding and Vulkan Q8 generator/Qwen/decoder. Actual Stage 1 report: **24.23 s total**, **22.26 s inference**, with device evidence in `auk.log` and `denoised.wav.json`.
- Actual isolated YAMNet, CrisperWhisper small CT2, and Silero ONNX ran on that new denoised file (`yamnet.log`, `crisper.log`, `silero.log`, associated JSON). It yielded **zero unwanted-sound candidates, zero filler candidates, nine transcript words and two pause proposals**. The harness explicitly approved the two pauses for engineering validation; this is not human approval of pause quality.
- Consolidated real render: **106,368 frames at 24 kHz = 4.432 s**, from 120,000 source frames. Cuts remove 13,152 frames and two 240-frame crossfades account for the remaining 480-frame difference. FFprobe and libsndfile checks passed. Derived word timestamps and a standalone mapping are beside the WAV. A persisted pipeline registers this WAV as `leveling_input`.
- Two-hour stress fixture: **1,440 repetitions of five-second speech**, mono 24 kHz, **1,440 removal decisions**, **168,998,400 output frames = 7,041.6 s**. Compilation took **1.197 s**, rendering/validation **4.754 s**. Python peak RSS was **44.72 MiB**. GNU time reported **66,768 KiB maximum RSS** for the verification process/children, and **11.38 s** wall time including fixture hashing, other renders and verification. These are distinct measurements; neither represents GPU memory. This run uses repeated speech, not genuine two-hour narration.
- `input-integrity.json` records original and denoised hashes verified unchanged across Stage 5. Original SHA256: `2f2404d1722d290bd67ccb8126ffdc596f41627d5b0323c76e9852b317bb6730`; denoised SHA256: `d620ee7bddb73cc3abeba3ebc7841efff344a517155cfb987da2da6b5357cb28`.
- Exact sample tests include untouched float32, PCM32/float64 stereo, known-amplitude gains and ramps, edge cuts, nested/adjacent unions, Keep/manual conflicts, speech protection, recalculated pauses, short surviving spans, silent audio, thousands of proposals, timeline ambiguity, derived words, cancellation during writing, stale identity, corruption, insufficient disk/permission failures, cache reuse/invalidation and persistence.
- Qt tests cover five tabs, existing stages, real workers, conflict exclusion, JSON/settings round-trip, restoration, cancellation, mapped A/B position preservation and successful audio decoding/playback transport. The actual real-pipeline output also completed a separate Qt transport check (`real-playback.json`). Offscreen Qt cannot verify sound reaching speakers or audible quality. `gui.png` records the fifth-tab layout.

## Manual listening and remaining validation

Launch `./auk-gui`, load or produce denoised audio, review upstream actions and explicitly approve them, then open Audio Editing. Build the plan; inspect conflicts and open their originating events or exclude decisions. Refresh after changes. Preview All Edits, switch source/output at corresponding positions, click waveforms, zoom/scroll, and audition selected edits or consecutive junctions with adjustable context. Render Edited Audio accepts a separate verified artifact. Change a decision or rendering setting and confirm OUTDATED status and disabled rendering until rebuild. Reopen the app to verify restored output/waveforms.

For immediate listening:

- `artifacts/stage5/listen-real-pauses.wav`: actual speech with the two engineering-approved pause edits;
- `listen-filler-synthetic.wav`, `listen-cough-synthetic.wav`: tone-burst removal examples, **not detected real fillers/coughs**;
- `listen-pause-synthetic.wav`: known silent pause shortened;
- `listen-breath-synthetic.wav`: known-amplitude volume reduction, **not a real breath**;
- `listen-nearby-synthetic.wav`: nearby remove/silence/gain edits;
- `synthetic-actions-source.wav`: unchanged comparison for those synthetic examples.

Audible quality, naturalness, protected consonant perception, actual speaker playback and human-annotated pause accuracy remain unverified. The real fixture contains no detected cough/sniff/breath/filler, so those real-sound examples cannot be claimed. Genuine long-form narration still needs an end-to-end run and listening review. There is no multichannel speaker-layout metadata acceptance test beyond preserving channel count/order. The compiler uses straightforward interval scans for some provenance/conflict calculations; thousands of edits were measured, but adversarial dense hundreds-of-thousands of overlapping proposals have not been stress-tested. Crossfade safety relies on the available transcript/VAD boundaries; incorrectly aligned upstream evidence still requires listening. No automatic cache eviction or non-destructive undo history browser is provided.
