# Measured leveling comparison

Human listening is pending. Lower variation is not proof of better subjective quality.

| Recording / method | Phrase P90−P10 dB | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | 9.57 | 9.57 | -19.70 | 1.10 | -2.30 | 0 | 1.81 | 125.86 |
| short-regression / Phrase-Aware Leveling | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.27 | 103.41 |
| short-regression / Loudness Only | 7.83 | 7.83 | -27.70 | 2.10 | -9.80 | 0 | 1.28 | 101.68 |
| short-regression / No Leveling | 7.83 | 7.83 | -27.70 | 2.10 | -9.80 | 0 | 1.40 | 100.16 |
| short-regression / Phrase-Aware Natural Narration | 6.95 | 6.95 | -24.40 | 1.10 | -8.00 | 0 | 1.32 | 101.52 |
| short-regression / Phrase-Aware Balanced Narration | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.34 | 102.55 |
| short-regression / Phrase-Aware Strong Leveling | 8.48 | 8.48 | -20.70 | 0.80 | -3.60 | 0 | 1.26 | 92.00 |

short-regression: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/final/short-regression/listening/index.html. Full pipeline seconds: None.

| controlled-real-speech / Existing Dynamic Normalization | 9.25 | 19.52 | -34.00 | 8.50 | -12.30 | 0 | 5.03 | 144.42 |
| controlled-real-speech / Phrase-Aware Leveling | 11.76 | 14.75 | -39.40 | 14.60 | -15.70 | 0 | 2.08 | 104.07 |
| controlled-real-speech / Loudness Only | 23.76 | 26.75 | -26.70 | 24.60 | -3.70 | 0 | 2.03 | 102.31 |
| controlled-real-speech / No Leveling | 23.76 | 26.75 | -26.70 | 24.60 | -3.70 | 0 | 2.00 | 101.98 |
| controlled-real-speech / Phrase-Aware Natural Narration | 14.14 | 17.21 | -37.00 | 16.10 | -13.00 | 0 | 2.26 | 104.21 |
| controlled-real-speech / Phrase-Aware Balanced Narration | 11.76 | 14.75 | -39.40 | 14.60 | -15.70 | 0 | 2.52 | 104.45 |
| controlled-real-speech / Phrase-Aware Strong Leveling | 11.76 | 15.12 | -39.80 | 15.10 | -15.70 | 0 | 2.13 | 104.01 |

controlled-real-speech: selected **Existing Dynamic Normalization**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/final/controlled-real-speech/listening/index.html. Full pipeline seconds: None.

