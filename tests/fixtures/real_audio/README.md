# Manual real-audio validation

Keep consented recordings here (or reference absolute paths in a case manifest).
Do not commit private speech. No manually verified annotations ship with the repo.
The included manifests point to local artifacts and require those artifacts; they
are examples, not portable downloadable test assets.

Record unprocessed mono or stereo WAV at 48 kHz / 24 bit, with fixed microphone
position and input gain; disable device auto gain and noise suppression if possible.
Leave peak headroom. Record at least three speakers / environments, then one
continuous 30–120 minute take. Keep original files immutable. Include:

- Quiet, conversational, loud and whispered speech; sudden volume changes.
- Filler words (um, uh, repeated words), coughs, sniffs, throat clearing.
- Normal breaths, quiet consonants, short and long pauses.
- Traffic and air conditioning, including speech overlapping those sounds.
- Deliberate dramatic emphasis that should remain expressive.

Speak naturally; add a spoken slate naming each condition. Record several seconds
of background alone. Note microphone, room, gain settings and recording duration.
Avoid treating a duplicated excerpt as genuine long-form quality evidence.

## Case manifest

Each case has `name`, `original` (path), `description`, optional `config` (existing
seven-stage automation JSON), and optional `listening_centers` (objects with
`label` and `seconds` on the Stage 5 timeline). Use safe simple names. For cached
comparisons also supply `stage5_manifest`, `vad`, and `denoised`. For complete
actual-volume/AuK comparisons supply all three original/denoised/edited inputs.
Add `annotations` and, for cached comparisons, `predictions` (JSON list of actual
Stage 2–4 events) to measure reference accuracy.

Fresh entire pipeline, including inference and export:

```sh
.venv/bin/python scripts/validate_real_audio.py --full \
  --cases tests/fixtures/real_audio/full-cases.json \
  --output artifacts/manual-validation
```

Cached DSP comparisons (no new inference):

```sh
.venv/bin/python scripts/validate_real_audio.py \
  --cases tests/fixtures/real_audio/cases.json \
  --output artifacts/manual-comparison
```

The command uses the existing inference environments, hardware path and review
policy. Each full run creates a new project; ambiguity remains preserved. Failure
stops the command visibly. `comparison.json` contains measurements, actual source
hashes, quality guards, per-method elapsed time and sampled process-tree RSS.
`comparison.md` is the compact table. Run performance measurements with other
work idle. RSS includes descendants and can double-count shared pages; sampling
can miss brief peaks. It is not whole-pipeline inference memory.

## Manual annotations

Copy `annotations.example.json` and replace the hash with the SHA256 of the
original recording. Timestamps are seconds on the original timeline. All listed
families in `complete_families` must be exhaustively annotated, including negative
regions; otherwise omit the family. Do not insert guessed model-derived labels.
Use `family` values `unwanted`, `fillers`, `pauses`, and exact application category
names (e.g. `Coughing`). `protected_speech` contains manually checked intervals of
speech that must survive; omit intentionally removable filler intervals. The
schema example declares no complete families and contains no accuracy claims.

Scoring matches same-category intervals one-to-one with IoU >= 0.3, reports
precision/recall with undefined denominators as null, matched endpoint absolute
error, and intersection of protected speech with compiled removal intervals.
Unannotated families remain explicitly unmeasured. Speech attenuation and subtle
consonant damage still require listening; removal duration alone cannot detect them.

## Listening

Open each output `<case>/listening/index.html` in a browser, or serve the output
with `python3 -m http.server --directory artifacts/manual-validation 8000` and
visit localhost:8000. Use headphones at a fixed comfortable playback volume.
Compare actual-volume files first, then matched files in shuffled order. Matched
files are attenuated to the quietest integrated loudness; they never gain boost.
Clips cover measured quiet/loud regions, volume changes, phrase boundaries,
mapped edit junctions and protected reductions. Add manual centers for breaths
and quiet consonants when model labels do not identify them.

Original/denoised clip centers map back through the edit timeline; surrounding
context may differ where audio was removed. Full recordings retain their own
unaltered timebases. Check lost words/consonants, pumping, harshness, breath
naturalness, edit clicks, noise surges, emotional emphasis and fatigue. Log listener,
date, recording hash, blind ordering and preference with reasons. Every generated
comparison currently requires this human evaluation; do not equate reduced RMS
variation with natural sound.
