# Stage 6: Voice Leveling

Stage 6 adds a sixth Qt tab and a local CPU processing worker. It accepts only the
current completed Stage 5 artifact through `Pipeline.leveling_input`. Source,
denoised and edited audio are never output destinations. Stage 7 is not implemented;
`Pipeline.export_input` exposes only a current, successfully validated leveled WAV.

## Architecture and dependencies

`auk_local/leveling.py` implements parameter validation, built-in/custom presets,
FFmpeg capability checks, DSP, measurements, protection, caching and atomic artifact
publication. `leveling_worker.py` runs in the existing project `.venv`, using JSON
requests/results and SIGTERM cancellation. `leveling_gui.py` uses the existing Qt
waveforms and playback stack. No packages, models, drivers or inference environments
were installed or modified. Dependencies are the existing FFmpeg/FFprobe, NumPy,
SoundFile and system PySide6 installations.

The installed FFmpeg is **8.1.3**. Required filters `dynaudnorm`, `acompressor`,
`loudnorm`, `ebur128` and `astats` are available. Actual installed filter help was
inspected before implementation. See [FFmpeg filter documentation](https://ffmpeg.org/ffmpeg-filters.html)
and `artifacts/stage6/ffmpeg-capabilities.json`.

The interface offers separate basic and expandable advanced settings for dynamic
normalization, compression, two-pass loudness normalization and speech protection.
Every setting has a tooltip. Settings and custom presets persist. Custom presets
can be saved, edited by saving under the same name, renamed, deleted, imported and
exported as JSON. Reset selects Balanced Narration. Stereo selections use −16 LUFS;
mono uses −19 LUFS. Explicit custom targets remain configurable.

## Numerical presets and filters

All built-in values are saved in `artifacts/stage6/built-in-presets.json`. The code's
`PRESETS` dictionary is authoritative. All presets share these defaults unless
listed below:

| Setting | Default |
|---|---:|
| Analysis frame | 250 ms |
| Gaussian smoothing | 15 frames |
| Phrase leveling strength | 0.7 |
| Maximum dynamic gain | 12 dB |
| RMS target | −16.5 dBFS |
| Signal threshold | −40 dBFS |
| Dynamic peak headroom | −1 dBFS |
| Channel coupling | enabled |
| Compressor threshold | −18 dBFS |
| Ratio | 3:1 |
| Attack / release | 15 / 200 ms |
| Knee | 9 dB |
| Makeup | 0 dB |
| Detection | RMS |
| Integrated target | −19 mono / −16 stereo LUFS |
| True peak ceiling | −1.5 dBTP |
| LRA target | 11 LU |
| Loudnorm policy | prefer linear; report dynamic fallback |
| Protect non-speech / reduced sounds | both enabled |
| Final quiet-speech gain limit | 12 dB |
| Final non-speech gain limit | 0 dB |
| Minimum VAD probability | 0.5 |
| Boundary smoothing | 150 ms |
| Output | float32 lossless WAV/RF64 |

| Preset | Overrides |
|---|---|
| Natural Narration | phrase strength 0.4, max dynamic/final speech gain 6 dB, RMS −20 dBFS, smoothing 21 frames, ratio 1.7:1 |
| Balanced Narration | defaults above |
| Strong Leveling | phrase strength 1.0, max dynamic/final speech gain 15 dB, RMS −15 dBFS, smoothing 9 frames, ratio 4:1, dynamic headroom −2 dBFS |
| Loudness Only | dynamic normalization and compressor disabled; safety/protection remain active |

Decibel amplitudes convert to linear values using `10 ** (dB / 20)`; compressor
knee uses the same conversion into FFmpeg's linear knee factor. Balanced starts at:

```
dynaudnorm=f=250:g=15:m=3.9810717055349722:r=0.14962356560944334:t=0.01:p=0.8912509381337456:n=1
acompressor=threshold=0.12589254117941673:ratio=3:attack=15:release=200:knee=2.8183829312644537:makeup=1.0:detection=rms
loudnorm=I=-19:TP=-1.5:LRA=11
```

The first loudnorm measurement runs on a complete float WAV **after** dynamic
normalization and compression. The second pass receives measured I, TP, LRA,
threshold and target offset. Its complete filter string and actual normalization
mode are recorded in the manifest. FFmpeg's linear-to-dynamic fallback is explicitly
reported. No trim, pad, time stretch or speech generation occurs.

## Speech protection and timing

Cached Silero scores are mapped through Stage 5's retained source/output segments,
including crossfade contributions. Derived transcript word intervals are used when
matching VAD is unavailable. Stage 5 Silence/Reduce Volume operations are mapped
separately and take priority. Without speech evidence, unknown regions use the
conservative non-speech gain limit. Without the edit plan, whole-file positive gain
is blocked to protect unknown prior reductions. Limitations appear in metadata and
warnings. No upstream inference is automatically rerun.

The FFmpeg chain supplies candidate gain. A configurable downward phrase cap also
addresses dynaudnorm's tendency to amplify louder phrases. Speech intervals separated
by at most 300 ms are grouped; groups shorter than 400 ms are excluded. A phrase
reference is the smaller of the RMS setting and the speech phrase P10 plus the
configured quiet-speech gain allowance. Above this reference, gain is capped by
`(reference_RMS / phrase_RMS) ** leveling_strength`. Strength is 0.4 Natural, 0.7
Balanced and 1.0 Strong. It is independently adjustable in Dynamic Voice Normalization.
A source-transient cap retains 0.5 dB sample-peak margin before final true-peak checks.
These refinements were added after controlled speech exposed weaknesses in ordinary
dynaudnorm plus compressor processing. The final integrated gain remains constrained
by the configured total amplification limits; a very wide input range may therefore
finish below the LUFS target.

The protection layer measures a linked
RMS candidate/input ratio every 20 ms, limits it by region, smooths in log gain,
expands reduced-sound protection and applies a bidirectional gain slew constraint.
Linear interpolation supplies a continuous bounded scalar envelope applied to the
**edited input samples themselves**. This retains sample positions, polarity,
exact zeros, stereo relationships and approved reductions. It also avoids borrowing
resampled signal samples from loudnorm. This is a measured candidate-derived
protection envelope, not a claim to expose FFmpeg's internal instantaneous gain.
The graph shows the actual scalar anchors applied by this implementation, including
any final uniform correction; visual rendering samples the anchors for efficiency.

The final envelope is linked across channels even if dynaudnorm's candidate
coupling is disabled. Compressor attack/transient shaping is represented through
20 ms RMS gain estimates and smoothing rather than copied sample-for-sample from
FFmpeg. This prioritizes protected regions and exact timing; listening must establish
whether the resulting phrase and transient behavior is suitable for a recording.

An independent EBU R128 pass measures the protected output. A final **uniform** gain
correction may reconcile measured integrated loudness with the target, bounded by
remaining speech/non-speech/reduction gain headroom and the measured true-peak
ceiling. True-peak safety includes 0.12 dB margin because FFmpeg's EBU summary is
rounded to 0.1 dB. The corrected WAV is measured again. A remaining loudness miss
above 0.5 LU is reported. Protection and peak limits take priority over target LUFS.
This can mean Loudness Only does not apply unrestricted whole-file amplification
when protection is enabled; disable protection explicitly to request that behavior.

Candidate and input frame count/rate/channels must match. Any mismatch fails with
no automatic duration repair. Final WAV frame count and FFprobe duration must agree
with Stage 5. Timeline and derived transcript JSON are copied unchanged. Impulse
fixtures check the first, middle and last sample positions. Output is an amplitude
transformation of the original edited sample stream, so no inferred latency
compensation or blind trimming is needed.

## Measurements, UI, previews and persistence

Input and actual output have independent EBU R128 integrated loudness, 400 ms
momentary and 3 s short-term timelines, loudness range and oversampled true peak.
Streaming sample analysis records sample peak, RMS, samples at/above full scale,
frames, duration, rate and channel count. Fixed 400 ms windows with at least 50%
mapped speech and energy above −70 dBFS provide speech RMS P10/P90 and variation.
Phrase-level RMS P10/P90 is the primary consistency statistic when at least two
speech phrases are available; otherwise fixed 400 ms windows are used. The manifest
explicitly records the method, both phrase percentiles, fixed-window percentiles,
window variation and per-phrase values. The GUI reports both spreads. Speech-active
EBU momentary values provide a separate loudness percentile variation.
Silent, too-short and insufficient-speech statistics are explicitly unavailable.
Clipped sample count uses `abs(sample) >= 1`, a full-scale indicator rather than
an assertion that floating-point values were truncated.

Both waveforms use the shared fixed ±1 amplitude scale. Cursor, click-to-seek, zoom
and horizontal scroll are synchronized with the loudness and applied-gain graphs.
The latter marks the speech gain bound; loudness displays the target. Speech and
protected regions are shaded. Low/high positions relative to the target show quiet
and loud areas. The table includes before/after/change/target and highlights LUFS,
peak and clipping compliance. Momentary/short-term curves are saved; the UI plots
momentary loudness. Timeline graph data is decimated for responsive painting.

A/B switches input/output at the same time position. Loudness matching attenuates
the louder side to the quieter side's measured integrated level, with no real-time
speech processing. Shift-drag either waveform to select a region, or enter start/end
seconds. Audition supports selection, current position, whole file, quiet/loud
speech, largest adjacent speech-level transition and mapped reduced-sound context.
The reduced-breath option uses the first mapped reduction and can include other
reduced sound categories; it cannot certify a detected sound as a breath.

Previews are full-recording renders, then regions are played with their full filter
context. They are labeled full-recording previews; excerpts are not independently
normalized. This is accurate but a first long preview costs a full render. Cache
keys include source hash, settings, speech/protection data, FFmpeg capability/version
and processing engine version. Cache hits also verify output hashes. Cache metadata,
analysis, output metadata and current artifact identity persist in pipeline JSON.

Changing Stage 5 or settings marks downstream results stale without touching upstream
detections. A result whose request signature changed during processing stays on
disk but is not activated. Previous renders and previews remain until explicitly
removed. Clear Rendered Output clears registration and retains history/files. There
is no automatic cache eviction; inspect disk usage before repeated long renders.

Artifacts are UUID directories under `$XDG_STATE_HOME/auk-local/leveling/` (normally
`~/.local/state/auk-local/leveling/`). Each contains `leveled.wav`, `manifest.json`,
`gain.json`, `timeline.json` and `transcript.json`. Manifests include all required
identities/hashes/settings/versions, timestamps, processing time, measurements,
normalization mode, filter configurations, evidence provenance and warnings. Files
are published by atomic directory rename only after validation. Disk space is checked
before allocating intermediates. Failures/cancellation clean private temporary files;
private work directories left by dead worker processes are reclaimed on the next
render. Successful historical files are never removed by recovery.

The worker bounds audio memory by blocks; interval prefix indexes avoid quadratic
speech lookup on long recordings. Analysis/graph metadata grows with recording
length, so total memory is not constant with duration. Cancellation polls FFmpeg,
measurement and envelope loops. Incomplete/failed artifacts are not registered.

## Validation and evidence

Measured final results are appended below by the verification procedure. The complete
machine-readable evidence is `artifacts/stage6/verification.json`; test logs are in
the same directory. The harness explicitly labels automated pause approvals and
controlled gain changes. These are not human review or natural pause validation.

## Manual use and remaining validation

Launch from the repository with `./auk-gui`. Process/review Stages 1–4, render Stage 5,
then open Voice Leveling. Analyze, choose a preset, preview and audition with actual
volume and loudness matching, then Render Leveled Audio. Confirm peak/LUFS warnings
and speech consistency measurements before using the output. Cancel during a long
preview to check responsiveness. Restart to inspect persisted settings/results.

Listen to `artifacts/stage6/listening-samples/*-before.wav` and `*-after.wav` for
quiet/loud speech, transitions, synthetic attenuated breath, silence and junctions.
Also audition the full real output and controlled fixture to hear context. Human
listening, speaker identity/perceived naturalness, annotated pause accuracy and
genuine long-form narration remain **unverified**. Repeated speech stress testing
checks engineering behavior, not genuine long narration quality. VAD/transcript
mistakes can restrict desired speech amplification or misclassify a soft sound.
The algorithm cannot distinguish noise from voice within the same speech samples.
Preset measurements guide engineering defaults; they do not establish an optimal
subjective setting for every speaker.

Reproduce automated validation with:

```bash
.venv/bin/python -m unittest discover -s tests
QT_QPA_PLATFORM=offscreen /usr/bin/python3 -m unittest discover -s scripts -p 'test_stage*_gui.py'
.venv/bin/python scripts/verify_stage6.py
```

The last command performs fresh hardware AuK, isolated YAMNet, CrisperWhisper and
Silero, then Stages 5–6, controlled real-speech preset comparisons and a two-hour
repeated-speech test. It writes separate artifacts. `--reuse-upstream` reuses the
fresh Stage 1–4 evidence for downstream revalidation without rerunning AI inference.

## Final automated test results

Before implementation: **113 unit tests** and **20 offscreen GUI integration tests**
passed. After implementation: **127 unit tests** passed in **61.61 seconds**, and
**25 offscreen GUI integration tests** passed in **80.82 seconds**. This includes the
existing stages plus real Stage 6 worker execution, Stage 5 handoff, previews/cache,
A/B position, preset JSON persistence, restored output waveforms, stale registration,
clearing and cancellation. Existing five-tab count assertions were updated to six.
No existing test behavior was removed.

Engine tests cover capability detection/missing filters, validation/conversions,
presets, filter enablement, two-pass metadata and fallback, feasible target tolerance,
quiet/loud leveling, silence/noise/reduced-sound protection, amplification bounds,
transients, independent peak/clipping measurements, sample count, first/middle/last
impulses, byte-identical transcript/timeline copies, mono/stereo and 8/16/24/44.1/48
kHz fixtures, silent/short/extremely quiet audio, cache invalidation/integrity,
pipeline persistence, conservative missing-plan fallback, disk failure and cooperative
cancellation with incomplete-artifact cleanup. Real tests compare input hashes and
exercise actual FFmpeg; this is not a human perceptual quality test.

## Measured final engine results (stage6-1.7)

The fresh hardware/inference run used the five-second reference recording. AuK,
YAMNet, CrisperWhisper small CT2 and Silero completed in their existing environments;
`fresh-auk.log`, `fresh-yamnet.log`, `fresh-crisper.log` and `fresh-silero.log` retain
execution evidence. Subsequent Stage 6 tuning reused those newly generated upstream
results; it did not repeat AI inference on every settings change. Two test-harness
approved pause edits produced 106,368 samples (4.432 s), and Stage 6 retained every
sample position. Stage 6 rendering took 1.515 seconds. Both timestamp/mapping files
are unchanged copies.

| Fresh Stage 5 → 6 measurement | Before | After |
|---|---:|---:|
| Integrated loudness | −27.7 LUFS | −19.7 LUFS |
| True peak | −9.8 dBTP | −2.3 dBTP |
| Loudness range | 2.1 LU | 1.1 LU |
| RMS | −28.29 dBFS | −20.24 dBFS |
| Speech-active 400 ms P90−P10 | 8.72 dB | 10.13 dB |
| Clipped/full-scale samples | 0 | 0 |
| Sample count | 106,368 | 106,368 |

This short recording does **not** demonstrate better short-window consistency. Its
integrated result misses −19 LUFS by 0.7 LU and is flagged. It is evidence of fresh
pipeline execution, exact timing, integrity and verified output measurement.

A separate fixture repeats the same 15-second real speaker recording at controlled
quiet/medium/loud gains, with actual Silero activity measured on that fixture,
synthetic noise explicitly labeled as a breath and reduced by 18 dB, silence and
three Stage 5 cut junctions. This is controlled real speech, not natural long narration.
Every input has phrase spread 23.73 dB, 400 ms speech-window spread 26.61 dB and
integrated loudness −26.7 LUFS. Results are:

| Preset | Phrase P90−P10 | 400 ms P90−P10 | Final LUFS | True peak |
|---|---:|---:|---:|---:|
| Natural Narration | 13.78 dB | 19.22 dB | −34.0 | −11.0 dBTP |
| Balanced Narration | 9.18 dB | 20.31 dB | −34.0 | −12.3 dBTP |
| Strong Leveling | 16.13 dB | 21.35 dB | −29.7 | −3.4 dBTP |
| Loudness Only | 25.40 dB | 29.93 dB | −21.1 | −1.8 dBTP |

Balanced reduces phrase spread by **14.55 dB**, and window spread by **6.30 dB**.
These are substantial improvements, but the remaining spread is audible-quality
work still requiring listening. All these difficult-fixture outputs miss the LUFS
target under the configured gain/protection constraints and report that limitation.
They also report FFmpeg's dynamic fallback. Strong is more aggressive in its
parameters, but performs worse than Balanced on this fixture. Preset names are
intent descriptions, not measured guarantees or a monotonic quality ranking.
Loudness Only is not evidence of successful dynamic leveling.

The stress source is two hours of repeated five-second speech. Stage 5's 1,440 cuts
leave **7,041.6 s (1 h 57 min 21.6 s)** for Stage 6, with **168,998,400 samples at
24 kHz mono**. Final render time was **207.83 s** (about **33.9× real time**; total
verification call 209.03 s). Peak Python RSS was **185.11 MiB**; observed child
high-water RSS was also 185.11 MiB. The latter is getrusage child high-water memory,
not an exclusive FFmpeg allocation measurement. Audio reads/writes remain bounded
blocks; retained timeline/gain/measurement metadata contributes to memory.

Stress loudness changed −27.7 → −20.3 LUFS and true peak −9.8 → −2.9 dBTP, with
zero clipped samples. Repeated identical phrases start with zero phrase spread;
output phrase spread is 0.51 dB, so this stress test is **not** a consistency-improvement
example. It validates throughput, all 1,440 edit junctions, final measurements and
exact unchanged sample count on a near-two-hour edited input. Testing an edited
input longer than two hours and genuine long narration remains outstanding.

All final test artifacts were rechecked against stored output hashes, frame counts,
peak ceilings and clipping counts. Original, prior denoised and prior edited hashes
also match the Stage 5 evidence; fresh upstream sources remain unchanged. Full hashes
and paths are recorded in `verification.json` under `prior_upstream_integrity` and
`integrity`. No human listening or annotated pause accuracy has been claimed.

### Saved outputs

- Fresh leveled WAV: `/home/cport/Git/Talk_Talk/artifacts/stage6/fresh-leveled/leveled-856f66f9-7a22-4619-9fb2-cbbb879a16cc/leveled.wav`
- Stress leveled WAV: `/home/cport/Git/Talk_Talk/artifacts/stage6/stress-output/leveled-45d05adf-e509-4c60-a9d8-4effcc7d303e/leveled.wav`
- All preset outputs: paths in `artifacts/stage6/verification.json` → `preset_comparison`.
- Listening excerpts: `artifacts/stage6/listening-samples/`.
- Registered pipeline state: `artifacts/stage6/verified-pipeline.json` (API evidence; ordinary GUI use starts with its own Stage 5 render).
- GUI screenshots: `artifacts/stage6/gui.png` and `voice-leveling-tab.png`.

## Experimental quality refinement

The existing Voice Leveling tab now selects Existing Dynamic Normalization,
Phrase-Aware Leveling, Loudness Only, No Leveling, or optional Automatic Selection.
The existing default remains Balanced Narration / Existing Dynamic Normalization.
Three additional Phrase-Aware narration presets preserve natural emphasis at
0.55 / 0.35 / 0.10 and permit 6 / 9 / 12 dB amplification. All retain safety caps.
DSP controls relevant only to the selected method are hidden in the GUI.

Phrase-Aware Leveling reads derived word timestamps in output time, maps cached
Silero VAD through Stage 5, and excludes approved reductions and explicitly
uncertain words. It joins VAD activity across short pauses; punctuation only splits
with a real gap of at least 120 ms, while gaps of 350 ms split without punctuation.
Each phrase uses a trimmed speech-active energy estimate on 10 ms blocks, excluding
silence and unaligned non-speech. Complete speech-active 400 ms windows also
provide median perceptually weighted EBU R128 momentary loudness when available;
this is reported as context, not treated as phrase integrated LUFS.

The requested speech RMS target is limited by a robust attainable quiet-speech
reference so confident louder phrases do not gain volume while uncertain quiet
fragments cannot be boosted. Gains preserve configurable natural emphasis and
are bounded in both directions. Short phrases, explicit uncertainty and very
quiet / possible whispered speech do not receive amplification. The -45 dBFS
whisper heuristic is deliberately conservative and cannot classify vocal style.

A linked scalar envelope preserves stereo imaging and applies to the original
samples. Gain stays constant inside phrases except for safety ramps at protected
boundaries. Conservative cap expansion, anticipation and bidirectional slew limits
smooth those ramps. True-peak validation follows rendering; final uniform loudness
correction obeys remaining protection and peak headroom. Safety may constrain the
requested target. No inference, resynthesis, resampling or timing repair runs here.

Loudness Only applies a single uniform gain and respects protection. If residual
non-speech cannot be boosted, the target may remain unmet. No Leveling copies the
Stage 5 file byte-for-byte, including its existing level and peaks.

The versioned guard distinguishes critical timing, clipping, peak, excessive gain
and protection failures from warnings about variation regression, large loss of
dynamics and unmet loudness. Fixed analysis intervals intersect cached speech and
word evidence and subtract reductions. Phrase RMS and speech-active window
P10–P90 spreads, EBU R128 integrated LUFS/LRA/true peak, sample clipping,
pointwise protection gain and transition rates are recorded. A one-phrase file
has no meaningful inter-phrase spread; its reported `speech_variation_db` explicitly
uses the window fallback. Comparisons must retain `speech_variation_method`.

Automatic Selection requires an explicit nonempty list of authorized methods.
It rejects critical failures and material regression in any variation measure,
then ranks remaining candidates by warning count and phrase/window spread.
This is a transparent numerical policy, not a naturalness classifier. Rejected
attempts, chosen method and reasons are persisted. If none pass, exact Stage 5 is
retained. Cancellation and resource failures are not converted into fallback.
The existing opt-in `retain-edited` fallback also remains available independently.

CLI example (quotes are required around method names):

```sh
./audio-cleanup stage --project project.json --stage leveling \
  --leveling-method 'Phrase-Aware Leveling'
./audio-cleanup stage --project project.json --stage leveling \
  --leveling-method 'Automatic Selection' \
  --authorize-leveling 'Existing Dynamic Normalization' \
  --authorize-leveling 'Phrase-Aware Leveling' \
  --authorize-leveling 'Loudness Only'
```

See [manual fixtures and listening workflow](../tests/fixtures/real_audio/README.md).
Engine changes invalidate automation leveling cache signatures; preview keys also
include transcript, timeline and edit-plan fingerprints. Existing projects remain
readable and previously rendered artifacts remain on disk.
