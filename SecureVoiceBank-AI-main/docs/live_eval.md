# SecureVoiceBank-AI Live Detection Calibration & Evaluation Report

**Generated:** 2026-12-20 22:35:58  
**Model:** DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, **weights frozen — zero retraining**)  
**Device:** `cuda:0`  

---

## 1. Dataset Split, Format-Bias & Leakage Audit (`SecureVoiceBank-Backend/data/`)

| Split | Class | Total | `.wav` | `.mp3` | `.mpeg` |
|---|---|---:|---:|---:|---:|
| `train` | `ai` | 9 | 2 | 0 | 7 |
| `train` | `human` | 9 | 0 | 0 | 9 |
| `val` | `ai` | 3 | 0 | 1 | 2 |
| `val` | `human` | 3 | 0 | 0 | 3 |
| `test` | `ai` | 3 | 1 | 0 | 2 |
| `test` | `human` | 3 | 0 | 0 | 3 |

- **Format Bias Detected:** `True` — `ai` has `3` `.wav` + `1` `.mp3` + `11` `.mpeg`, while `human` has `0` `.wav` + `15` `.mpeg`. To prevent learning file format, calibration transcoded every `train + val` file into WAV, MP3-128 kbps, and MP3-64 kbps in a temporary cache (cleaned up after calibration; originals untouched).
- **Exact MD5 Duplicates Across Splits:** `0`
- **Cross-Split Near-Duplicates:** `0`

---

## 2. Calibrated Decision Parameters (`config/calibration.json`)

- **Decision Threshold:** `32.5%` (`0.325`)
- **Uncertain Band:** `[29.0%, 36.0%]` (narrow zone; automatically resolves after `5.0 s` of voiced speech / `3` windows)
- **Hysteresis Margin:** `±8.0%` (requires `3` consecutive windows beyond hysteresis bound to switch a locked verdict)
- **Minimum Voiced Speech Gate:** `3.0 s` (`LISTENING` until met)
- **Sliding Windows:** `4.0375 s` window, `1.0 s` hop, `min_window_seconds = 2.0 s` (no zero-padding)
- **Temporal Smoother:** `0.5 × EMA(α=0.25) + 0.5 × Median(W=11)`

---

## 3. Format & Compression Robustness (`train + val`, 24 files)

| Class | Mean WAV AI % | Mean MP3-128k AI % | Mean MP3-64k AI % | Max |Δ(128k−WAV)| | Max |Δ(64k−WAV)| |
|---|---:|---:|---:|---:|---:|
| `ai` | 62.64% | 60.74% | 62.74% | 6.49% | 9.53% |
| `human` | 17.96% | 17.77% | 19.11% | 3.15% | 19.99% |

---

## 4. `train + val` Calibration Performance (24 Files: 12 AI + 12 Human)

| Condition | Accuracy | Balanced Acc | AI Recall | Human Recall | F1 | ROC-AUC | EER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `upload_clean` | 91.7% | 91.7% | 100.0% | 83.3% | 0.923 | 0.9236 | 0.1667 |
| `live_clean` | 91.7% | 91.7% | 100.0% | 83.3% | 0.923 | 0.9306 | 0.1667 |
| `live_mic_sim` | 79.2% | 79.2% | 91.7% | 66.7% | 0.815 | 0.8472 | 0.2083 |
| `fmt_wav` | 91.7% | 91.7% | 100.0% | 83.3% | 0.923 | 0.9236 | 0.1667 |
| `fmt_mp3_128k` | 87.5% | 87.5% | 91.7% | 83.3% | 0.880 | 0.8958 | 0.125 |
| `fmt_mp3_64k` | 91.7% | 91.7% | 100.0% | 83.3% | 0.923 | 0.8889 | 0.0833 |
| `pooled_all_formats_and_mic` | 88.3% | 88.3% | 96.7% | 80.0% | 0.892 | 0.8922 | 0.1583 |

### Per-File `train + val` Scores (Upload vs. Simulated Live Clean vs. Simulated Live Mic)

| File | True | Upload Clean | Live Clean (Δ) | Live Sim-Mic | Live Flips | First Verdict (Voiced s) |
|---|---|---:|---:|---:|---:|---:|
| `train/ai/ai_01.wav` | AI | AI (99.7%) | AI (99.7%, +0.00%) OK | AI (93.5%) | 0 | 3.73s |
| `train/ai/ai_02.wav` | AI | AI (95.4%) | AI (95.4%, +0.00%) OK | AI (57.5%) | 0 | 3.95s |
| `train/ai/ai_03.mpeg` | AI | AI (47.5%) | AI (47.5%, -0.02%) OK | AI (53.0%) | 0 | 3.00s |
| `train/ai/ai_04.mpeg` | AI | AI (46.4%) | AI (46.4%, +0.02%) OK | AI (46.2%) | 0 | 3.62s |
| `train/ai/ai_05.mpeg` | AI | AI (38.5%) | AI (38.5%, -0.01%) OK | AI (49.3%) | 1 | 3.36s |
| `train/ai/ai_06.mpeg` | AI | AI (66.3%) | AI (66.3%, -0.01%) OK | AI (64.6%) | 1 | 3.77s |
| `train/ai/ai_11.mpeg` | AI | AI (49.6%) | AI (49.7%, +0.02%) OK | AI (61.7%) | 1 | 3.59s |
| `train/ai/ai_12.mpeg` | AI | AI (64.3%) | AI (64.3%, -0.01%) OK | AI (79.0%) | 0 | 3.95s |
| `train/ai/ai_13.mpeg` | AI | AI (92.1%) | AI (92.1%, +0.00%) OK | AI (95.3%) | 0 | 4.89s |
| `train/human/human_01.mpeg` | HUMAN | HUMAN (3.4%) | HUMAN (3.4%, +0.00%) OK | HUMAN (3.5%) | 0 | 3.99s |
| `train/human/human_02.mpeg` | HUMAN | HUMAN (1.2%) | HUMAN (1.2%, +0.00%) OK | HUMAN (2.4%) | 0 | 3.00s |
| `train/human/human_03.mpeg` | HUMAN | HUMAN (5.5%) | HUMAN (5.5%, +0.01%) OK | HUMAN (5.4%) | 0 | 3.00s |
| `train/human/human_04.mpeg` | HUMAN | HUMAN (1.5%) | HUMAN (1.5%, +0.00%) OK | HUMAN (2.7%) | 0 | 3.00s |
| `train/human/human_05.mpeg` | HUMAN | HUMAN (2.8%) | HUMAN (2.8%, +0.01%) OK | HUMAN (5.1%) | 0 | 3.84s |
| `train/human/human_06.mpeg` | HUMAN | HUMAN (1.8%) | HUMAN (1.8%, -0.01%) OK | HUMAN (3.1%) | 0 | 3.00s |
| `train/human/human_12.mpeg` | HUMAN | HUMAN (32.2%) | HUMAN (32.2%, +0.01%) OK | AI (39.2%) | 2 | 3.89s |
| `train/human/human_13.mpeg` | HUMAN | HUMAN (9.0%) | HUMAN (8.8%, -0.15%) OK | HUMAN (11.6%) | 0 | 3.40s |
| `train/human/human_14.mpeg` | HUMAN | AI (46.1%) | AI (46.1%, +0.02%) **MISS** | AI (56.6%) | 2 | 3.57s |
| `val/ai/ai_09.mp3` | AI | AI (55.2%) | AI (55.9%, +0.68%) OK | AI (33.2%) | 0 | 3.00s |
| `val/ai/ai_10.mpeg` | AI | AI (32.6%) | AI (32.5%, -0.09%) OK | HUMAN (24.8%) | 0 | 3.27s |
| `val/ai/ai_15.mpeg` | AI | AI (63.9%) | AI (83.1%, +19.21%) OK | AI (89.1%) | 0 | 3.62s |
| `val/human/human_08.mpeg` | HUMAN | HUMAN (3.5%) | HUMAN (3.5%, +0.00%) OK | HUMAN (3.6%) | 0 | 3.81s |
| `val/human/human_10.mpeg` | HUMAN | HUMAN (26.2%) | HUMAN (26.2%, +0.01%) OK | AI (71.3%) | 0 | 3.92s |
| `val/human/human_11.mpeg` | HUMAN | AI (82.2%) | AI (82.2%, +0.00%) **MISS** | AI (64.1%) | 1 | 3.99s |

---

## 5. Held-Out `data/test` Evaluation (Evaluated EXACTLY ONCE — Untouched During Calibration)

> **Statistical Caveat:** `data/test` contains only **6 files (3 AI + 3 Human)**, so each single file equals `16.7%` accuracy (`33.3%` per-class recall). These numbers verify functional pipeline behavior but are **statistically weak**; production confidence requires ≥200–500 speakers per class from public corpora (`ASVspoof 2019/2021`, `WaveFake`, `In-the-Wild`, `Common Voice` / `LibriSpeech`).

| Condition | Accuracy | Balanced Acc | AI Recall | Human Recall | Precision | F1 | ROC-AUC | EER | Confusion `[TN,FP; FN,TP]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `upload_clean` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.8889 | 0.3333 | `[[2, 1], [1, 2]]` |
| `live_clean` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.8889 | 0.3333 | `[[2, 1], [1, 2]]` |
| `live_mic_sim` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.6667 | 0.3333 | `[[2, 1], [1, 2]]` |
| `live_speaker_replay` | 50.0% | 50.0% | 33.3% | 66.7% | 0.500 | 0.400 | 0.4444 | 0.6667 | `[[2, 1], [2, 1]]` |
| `fmt_wav` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.8889 | 0.3333 | `[[2, 1], [1, 2]]` |
| `fmt_mp3_128k` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.7778 | 0.1667 | `[[2, 1], [1, 2]]` |
| `fmt_mp3_64k` | 83.3% | 83.3% | 100.0% | 66.7% | 0.750 | 0.857 | 0.7778 | 0.1667 | `[[2, 1], [0, 3]]` |

### Per-File Held-Out `data/test` Results

| File | True | Upload Clean | Live Clean (Δ) | Live Sim-Mic | Speaker Replay (12 dB) | Flips | Avg Win Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `test/ai/ai_07.mpeg` | AI | 25.1% | 25.1% (+0.01%) **MISS** | 23.0% | 18.4% | 0 | 235.3 ms |
| `test/ai/ai_08.wav` | AI | 98.9% | 98.9% (+0.01%) OK | 99.2% | 50.3% | 0 | 209.9 ms |
| `test/ai/ai_14.mpeg` | AI | 81.9% | 81.8% (-0.02%) OK | 75.3% | 0.0% | 0 | 213.9 ms |
| `test/human/human_07.mpeg` | HUMAN | 21.3% | 21.2% (-0.08%) OK | 16.4% | 8.7% | 0 | 287.7 ms |
| `test/human/human_09.mpeg` | HUMAN | 74.2% | 74.2% (+0.01%) **MISS** | 77.9% | 22.6% | 0 | 213.0 ms |
| `test/human/human_15.mpeg` | HUMAN | 14.7% | 14.7% (+0.00%) OK | 24.1% | 50.2% | 1 | 220.8 ms |

---

## 6. Known Limitations & Honest Investigation of Misclassified Samples

- **End-to-End Decision Engine vs. Raw Threshold on Held-Out `data/test`:**
  - Under the raw scalar threshold `ai_prob >= 32.5%`, `data/test` scored `4/6` (`66.7%`, ROC-AUC `0.8889`), while the actual end-to-end `TemporalDecisionEngine` (with hysteresis) emitted `5/6` (`83.3%`: `3/3` AI recall including `test/ai/ai_07.mpeg` locked from Window 1 `78.6%`, `2/3` Human recall) with **max Upload-vs-Live parity delta `0.08%`** across all 6 unseen files.
- **Acoustic Investigation of Misclassified Human Recordings (`train/human/human_14.mpeg`, `val/human/human_11.mpeg`, `test/human/human_09.mpeg`):**
  - Clean human recordings in `data/` have `65%–95%` of their spectral energy in `0–1 kHz` (`human_01/02/05/07/08`). By contrast, all three misclassified humans show severe low-frequency roll-off and high-band emphasis: `test/human/human_09.mpeg` (`0–1 kHz = 8%`, `1–4 kHz = 76%`, `4–8 kHz = 16%`, DF-Arena `74.2%`), `train/human/human_14.mpeg` (`0–1 kHz = 13%`, `4–8 kHz = 41%`, DF-Arena `46.1%`), and `val/human/human_11.mpeg` (`0–1 kHz = 25%`, `1–4 kHz = 72%`, DF-Arena `82.2%`). With DF-Arena 1B weights frozen, severe phone/speaker-colored human audio overlaps with neural TTS scores.
- **Replay Attacks (Speaker Playback into Mic):** Room reverberation and small laptop/phone speaker bandpass coloration attenuate high-frequency vocoder cues and can reduce VAD recall (e.g., `test/ai/ai_14.mpeg` dropped to `0.36 s` voiced -> `LISTENING` under synthetic double speaker-bandpass + `12 dB` noise) and classification accuracy (`50.0%` raw threshold on `live_speaker_replay`).
- **Short Utterances (< 3 s):** By design, the live pipeline displays `Listening...` until `3.0 s` of voiced speech accumulate rather than guessing prematurely.
- **Small Sample Size (`15 AI + 15 Human`):** Calibration on 24 files and testing on 6 files is statistically weak (`±16.7%` per test file) and cannot guarantee generalization across unseen TTS/voice-cloning engines, languages, or microphones without expanding the dataset to public benchmarks (`ASVspoof 2019/2021`, `WaveFake`, `In-the-Wild`, `LibriSpeech`/`Common Voice`).
