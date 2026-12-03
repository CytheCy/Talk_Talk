# Measured leveling comparison

Human listening is pending. Lower variation is not proof of better subjective quality.

| Recording / method | Phrase P90−P10 dB | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | 9.57 | 9.57 | -19.70 | 1.10 | -2.30 | 0 | 1.95 | 126.22 |
| short-regression / Phrase-Aware Leveling | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.37 | 99.27 |
| short-regression / Loudness Only | 7.52 | 7.52 | -20.60 | 0.80 | -3.60 | 0 | 2.13 | 131.18 |
| short-regression / No Leveling | 7.83 | 7.83 | -27.70 | 2.10 | -9.80 | 0 | 1.43 | 94.19 |
| short-regression / Phrase-Aware Natural Narration | 6.95 | 6.95 | -24.40 | 1.10 | -8.00 | 0 | 1.27 | 102.73 |
| short-regression / Phrase-Aware Balanced Narration | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.31 | 102.14 |
| short-regression / Phrase-Aware Strong Leveling | 8.48 | 8.48 | -20.70 | 0.80 | -3.60 | 0 | 1.35 | 102.49 |

short-regression: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/short-regression/listening/index.html. Full pipeline seconds: None.

| controlled-real-speech / Existing Dynamic Normalization | 9.25 | 19.52 | -34.00 | 8.50 | -12.30 | 0 | 4.47 | 128.16 |
| controlled-real-speech / Phrase-Aware Leveling | 26.78 | 30.42 | -23.30 | 16.60 | -1.90 | 0 | 1.95 | 104.13 |
| controlled-real-speech / Loudness Only | 25.46 | 29.28 | -21.10 | 22.90 | -1.80 | 0 | 4.45 | 127.36 |
| controlled-real-speech / No Leveling | 23.76 | 26.75 | -26.70 | 24.60 | -3.70 | 0 | 1.75 | 102.05 |
| controlled-real-speech / Phrase-Aware Natural Narration | 25.79 | 28.75 | -24.40 | 24.60 | -2.10 | 0 | 2.04 | 104.25 |
| controlled-real-speech / Phrase-Aware Balanced Narration | 26.78 | 30.42 | -23.30 | 16.60 | -1.90 | 0 | 1.97 | 104.21 |
| controlled-real-speech / Phrase-Aware Strong Leveling | 28.23 | 31.27 | -22.10 | 12.40 | -1.90 | 0 | 2.03 | 104.10 |

controlled-real-speech: selected **Existing Dynamic Normalization**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/controlled-real-speech/listening/index.html. Full pipeline seconds: None.

