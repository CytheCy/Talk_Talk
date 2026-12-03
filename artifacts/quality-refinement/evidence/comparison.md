# Measured leveling comparison

Human listening is pending. Lower variation is not proof of better subjective quality.

| Recording / method | Phrase P90−P10 dB (window fallback if <2 phrases) | Active-window P90−P10 dB | LUFS | LRA | dBTP | Clipped | Seconds | Peak tree MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short-regression / Existing Dynamic Normalization | 9.57 | 9.57 | -19.70 | 1.10 | -2.30 | 0 | 2.16 | 125.93 |
| short-regression / Phrase-Aware Leveling | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.45 | 90.30 |
| short-regression / Loudness Only | 7.83 | 7.83 | -27.70 | 2.10 | -9.80 | 0 | 1.47 | 101.73 |
| short-regression / No Leveling | 7.83 | 7.83 | -27.70 | 2.10 | -9.80 | 0 | 1.38 | 97.81 |
| short-regression / Phrase-Aware Natural Narration | 6.95 | 6.95 | -24.40 | 1.10 | -8.00 | 0 | 1.48 | 102.30 |
| short-regression / Phrase-Aware Balanced Narration | 7.32 | 7.32 | -22.80 | 0.90 | -6.00 | 0 | 1.54 | 102.57 |
| short-regression / Phrase-Aware Strong Leveling | 8.48 | 8.48 | -20.70 | 0.80 | -3.60 | 0 | 1.40 | 102.64 |
| controlled-real-speech / Existing Dynamic Normalization | 9.25 | 19.52 | -34.00 | 8.50 | -12.30 | 0 | 4.52 | 154.20 |
| controlled-real-speech / Phrase-Aware Leveling | 11.76 | 14.75 | -39.40 | 14.60 | -15.70 | 0 | 2.10 | 104.90 |
| controlled-real-speech / Loudness Only | 23.76 | 26.75 | -26.70 | 24.60 | -3.70 | 0 | 1.83 | 102.69 |
| controlled-real-speech / No Leveling | 23.76 | 26.75 | -26.70 | 24.60 | -3.70 | 0 | 1.82 | 101.89 |
| controlled-real-speech / Phrase-Aware Natural Narration | 14.14 | 17.21 | -37.00 | 16.10 | -13.00 | 0 | 2.19 | 104.16 |
| controlled-real-speech / Phrase-Aware Balanced Narration | 11.76 | 14.75 | -39.40 | 14.60 | -15.70 | 0 | 2.09 | 104.05 |
| controlled-real-speech / Phrase-Aware Strong Leveling | 11.76 | 15.12 | -39.80 | 15.10 | -15.70 | 0 | 2.05 | 104.30 |
| natural-15s / Existing Dynamic Normalization | 8.00 | 11.77 | -21.30 | 8.90 | -2.10 | 0 | 2.69 | 135.11 |
| natural-15s / Phrase-Aware Leveling | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.56 | 101.68 |
| natural-15s / Loudness Only | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.41 | 101.76 |
| natural-15s / No Leveling | 3.58 | 7.85 | -32.30 | 6.10 | -11.90 | 0 | 1.52 | 100.87 |
| natural-15s / Phrase-Aware Natural Narration | 3.01 | 7.56 | -33.10 | 5.50 | -12.00 | 0 | 1.58 | 101.34 |
| natural-15s / Phrase-Aware Balanced Narration | 2.76 | 7.42 | -33.40 | 5.40 | -12.00 | 0 | 1.57 | 101.05 |
| natural-15s / Phrase-Aware Strong Leveling | 2.44 | 7.25 | -33.70 | 5.70 | -12.10 | 0 | 1.50 | 101.32 |

short-regression: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/evidence/short-regression/listening/index.html. Full pipeline seconds: None.


controlled-real-speech: selected **Existing Dynamic Normalization**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/evidence/controlled-real-speech/listening/index.html. Full pipeline seconds: None.


natural-15s: selected **Phrase-Aware Leveling**. Listening: /home/cport/Git/Talk_Talk/artifacts/quality-refinement/evidence/natural-15s/listening/index.html. Full pipeline seconds: None.

