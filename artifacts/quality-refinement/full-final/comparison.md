# Measured leveling comparison

Human listening is pending. Lower variation is not proof of better subjective quality.

| Recording / method | Phrase P90−P10 dB (window fallback if <2 phrases) | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | 8.41 | 8.41 | -19.70 | 1.00 | -2.20 | 0 | 2.04 | 127.02 |
| short-regression / Phrase-Aware Leveling | 5.66 | 5.66 | -22.90 | 0.80 | -6.00 | 0 | 1.40 | 97.84 |
| short-regression / Loudness Only | 5.48 | 5.48 | -27.70 | 2.10 | -9.80 | 0 | 1.41 | 101.64 |
| short-regression / No Leveling | 5.48 | 5.48 | -27.70 | 2.10 | -9.80 | 0 | 1.37 | 94.57 |
| short-regression / Phrase-Aware Natural Narration | 5.48 | 5.48 | -24.50 | 1.10 | -8.00 | 0 | 1.36 | 98.46 |
| short-regression / Phrase-Aware Balanced Narration | 5.66 | 5.66 | -22.90 | 0.80 | -6.00 | 0 | 1.38 | 102.61 |
| short-regression / Phrase-Aware Strong Leveling | 6.19 | 6.19 | -20.70 | 0.80 | -3.60 | 0 | 1.33 | 102.06 |
| natural-15s / Existing Dynamic Normalization | 8.00 | 11.77 | -21.30 | 8.90 | -2.10 | 0 | 2.78 | 153.32 |
| natural-15s / Phrase-Aware Leveling | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.70 | 100.91 |
| natural-15s / Loudness Only | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.51 | 103.48 |
| natural-15s / No Leveling | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.50 | 101.18 |
| natural-15s / Phrase-Aware Natural Narration | 3.01 | 7.56 | -33.10 | 5.50 | -12.00 | 0 | 1.65 | 101.51 |
| natural-15s / Phrase-Aware Balanced Narration | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.65 | 101.05 |
| natural-15s / Phrase-Aware Strong Leveling | 2.44 | 7.25 | -33.70 | 5.70 | -12.10 | 0 | 1.59 | 101.16 |

short-regression: selected **Loudness Only**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/full-final/short-regression/listening/index.html. Full pipeline seconds: None.


natural-15s: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/full-final/natural-15s/listening/index.html. Full pipeline seconds: None.

