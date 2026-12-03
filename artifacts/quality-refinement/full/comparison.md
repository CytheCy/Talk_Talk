# Measured leveling comparison

Human listening is pending. Lower variation is not proof of better subjective quality.

| Recording / method | Phrase P90−P10 dB | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | 8.41 | 8.41 | -19.70 | 1.00 | -2.20 | 0 | 1.96 | 125.83 |
| short-regression / Phrase-Aware Leveling | 5.66 | 5.66 | -22.90 | 0.80 | -6.00 | 0 | 1.38 | 100.82 |
| short-regression / Loudness Only | 6.01 | 6.01 | -20.70 | 0.80 | -3.60 | 0 | 2.23 | 152.55 |
| short-regression / No Leveling | 5.48 | 5.48 | -27.70 | 2.10 | -9.80 | 0 | 1.43 | 99.91 |
| short-regression / Phrase-Aware Natural Narration | 5.48 | 5.48 | -24.50 | 1.10 | -8.00 | 0 | 1.46 | 97.82 |
| short-regression / Phrase-Aware Balanced Narration | 5.66 | 5.66 | -22.90 | 0.80 | -6.00 | 0 | 1.38 | 102.60 |
| short-regression / Phrase-Aware Strong Leveling | 6.19 | 6.19 | -20.70 | 0.80 | -3.60 | 0 | 1.45 | 100.00 |

short-regression: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/full/short-regression/listening/index.html. Full pipeline seconds: 44.81606463499702.

| natural-15s / Existing Dynamic Normalization | 8.00 | 11.77 | -21.30 | 8.90 | -2.10 | 0 | 2.85 | 138.77 |
| natural-15s / Phrase-Aware Leveling | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.67 | 101.36 |
| natural-15s / Loudness Only | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.54 | 102.17 |
| natural-15s / No Leveling | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.72 | 101.13 |
| natural-15s / Phrase-Aware Natural Narration | 3.01 | 7.56 | -33.10 | 5.50 | -12.00 | 0 | 1.60 | 101.33 |
| natural-15s / Phrase-Aware Balanced Narration | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.73 | 101.55 |
| natural-15s / Phrase-Aware Strong Leveling | 2.44 | 7.25 | -33.70 | 5.70 | -12.10 | 0 | 1.70 | 101.17 |

natural-15s: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/full/natural-15s/listening/index.html. Full pipeline seconds: 85.1825539929996.

