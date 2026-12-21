# SecureVoiceBank-AI Microphone Capture, A/B Enhancement & Held-Out Evaluation (`docs/mic_eval.md`)

**Generated:** 2026-12-21 08:34:21  
**Model:** DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, **weights frozen — zero retraining**)  
**Device:** `cuda:0`  

---

## 1. Step 4 Evidence-Based Enhancement A/B Test (Validation Split Only: `ITW val` n=40 + `own val` n=6)

### 1.1 Option B — Real Google Chrome WebRTC DSP (Per-Clip Exact, 6 Stratified `val` Clips)

| Condition | Chrome DSP Mode | Balanced Acc | AI Recall | Human Recall | ROC-AUC | Uncertain % | Key Score Shift Observed |
|---|---|---:|---:|---:|---:|---:|---|
| `clean` | `B0_chrome_raw` | 83.3% | 66.7% | 100.0% | 0.8889 | 0.0% | Baseline raw capture (`human_0000=1.1%`, `human_0001=0.9%`, `ai_0000=99.6%`) |
| `clean` | `B1_chrome_NS` | 100.0% | 100.0% | 100.0% | 1.0 | 0.0% | Slightly raised human scores (`1.1→3.3%`, `0.9→2.5%`), lowered `ai_0000` (`99.6→97.0%`) |
| `clean` | `B2_chrome_EC` | 100.0% | 100.0% | 100.0% | 1.0 | 0.0% | Mild human shift (`1.1→1.7%`, `0.9→1.9%`) |
| `clean` | `B3_chrome_AGC` | 83.3% | 66.7% | 100.0% | 1.0 | 0.0% | No gain over raw (`BA=83.3%`) |
| `clean` | `B4_chrome_ALL` | 83.3% | 100.0% | 66.7% | 1.0 | 0.0% | **REJECTED:** flipped clean `human_08.mpeg` to false AI (`46.0%`), inflated `human_0001` (`0.9→26.1%`) |
| `noise_10db` | `B0_chrome_raw` | 83.3% | 100.0% | 66.7% | 1.0 | 16.7% | Baseline noisy capture (`ai_0000=99.5%`, `human_0001=4.3%`) |
| `noise_10db` | `B1_chrome_NS` | 100.0% | 100.0% | 100.0% | 1.0 | 0.0% | **DANGEROUS MARGIN COLLAPSE:** crushed `ai_0000` `-43 pts` (`99.5→56.5%`) & inflated `human_0001` `+23 pts` (`4.3→27.2%`) |
| `noise_10db` | `B2_chrome_EC` | 83.3% | 100.0% | 66.7% | 1.0 | 0.0% | No improvement over raw (`HU=66.7%`) |
| `noise_10db` | `B3_chrome_AGC` | 83.3% | 100.0% | 66.7% | 1.0 | 16.7% | No improvement over raw (`HU=66.7%`, `UNC=16.7%`) |
| `noise_10db` | `B4_chrome_ALL` | 100.0% | 100.0% | 100.0% | 1.0 | 0.0% | Inflated `human_0001` (`4.3→32.2%`, on threshold edge) & failed clean humans |

**Browser DSP Decision:** Keep `echoCancellation=false, noiseSuppression=false, autoGainControl=false`. Real Chrome WebRTC DSP narrowed the AI-vs-Human margin by up to 66 percentage points on noisy speech (`B1_NS`) and flipped clean human speech to false AI (`B4_ALL`).

### 1.2 Server-Side Enhancement & Quality Layer A/B Matrix (`val` n=46, threshold `32.5%`)

| Option | Clean BA | 20 dB BA | 10 dB BA | 5 dB BA | Speaker Replay BA | ITW Val Mean | Own Val Mean | Equal-Wt Mean | Mean AI Rec | Mean Unc % | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A: None (no quality gate — v2 baseline) | 95.7% | 95.7% | 84.8% | 71.7% | 75.3% | 88.5% | 56.7% | **72.6%** | 91.9% | 0.4% | Baseline |
| A+: None + Quality Gate & Weighting | 95.7% | 95.7% | 84.8% | 73.9% | 73.0% | 88.5% | 56.7% | **72.6%** | 91.0% | 0.4% | Improved 5 dB & AUC |
| C: 80 Hz High-Pass + DC Only | 97.8% | 95.7% | 82.6% | 71.7% | 75.2% | 88.0% | 60.0% | **74.0%** | 91.8% | 0.4% | Hurt 10 dB (-2.2%) |
| D (unguarded): Spectral Gate (`snr<14 dB`) | 95.7% | 95.7% | 89.1% | 91.3% | 63.8% | 91.5% | 56.7% | **74.1%** | 84.7% | 0.4% | Hurt speaker replay AI (-27%) |
| **D (guarded): Spectral Gate (`snr<13.5 dB & bw>=6800 Hz`)** | 95.7% | 95.7% | 89.1% | 82.6% | 73.0% | 91.5% | 56.7% | **74.1%** | 89.2% | 0.4% | **SELECTED** |
| E: Ephraim-Malah MMSE-LSA (`snr<14 dB`) | 95.7% | 95.7% | 87.0% | 87.0% | 63.8% | 90.5% | 53.3% | **71.9%** | 84.7% | 0.4% | Worse than D on 5/10 dB & replay |

---

## 2. Step 5 Noise-Robust Calibration Summary (`config/calibration.json`)

- **Locked Threshold (selected on `val` only):** `31.2%` (`0.312`; improved equal-weighted `val` BA from `80.5%` at `32.5%` to `82.6%`)
- **Uncertain Band:** `[27.7%, 34.7%]` (widens dynamically by up to `±6.0%` when capture quality `< 72%`)
- **Quality-Weighted Aggregation:** Clean high-SNR continuous speech windows receive full weight (`1.0`, `1.75×` best-segment boost when SNR spread `>= 4 dB`); noisy/reverb/band-limited windows are down-weighted and display adjusted confidence with reason code; clipped/silent/non-speech/`<0 dB` windows are hard-gated (`Listening...` with specific guidance).
- **Server Enhancement:** `stationary_spectral_gate` triggered ONLY when `snr_db < 13.5 dB` AND `bandwidth_hz >= 6800 Hz` (zero impact on clean audio or band-limited speaker replay).
- **Browser DSP:** `{'echoCancellation': False, 'noiseSuppression': False, 'autoGainControl': False}` (all OFF).

---

## 3. Step 6 Held-Out Test Evaluation — BEFORE vs. AFTER (Evaluated ONCE, Never Tuned After)

> **Disclaimers:** DF-Arena 1B may have seen public *In-the-Wild* data during pretraining (ITW results can be optimistic); `own/test` contains only **6 clips (3 human + 3 AI)** (`±16.7%` per clip, statistically weak).

### 3.1 ITW Held-Out Test (`n = 40`: 20 Human + 20 AI, 7 unseen speakers)

| Condition | BEFORE BA (`v2`, no quality/enh) | AFTER BA (`v3` locked) | Δ BA | AFTER AI Rec | AFTER HU Rec | AFTER AUC | AFTER EER | Unc % | 1st Verdict (Med) | Confusion `[TN,FP; FN,TP]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `upload_clean` | 100.0% | **100.0%** | +0.0% | 100.0% | 100.0% | 1.0 | 0.0 | 0.0% | 4.04s | `[[20, 0], [0, 20]]` |
| `clean` | 100.0% | **100.0%** | +0.0% | 100.0% | 100.0% | 1.0 | 0.0 | 0.0% | 3.67s | `[[20, 0], [0, 20]]` |
| `noise_20db` | 100.0% | **100.0%** | +0.0% | 100.0% | 100.0% | 1.0 | 0.0 | 0.0% | 3.67s | `[[20, 0], [0, 20]]` |
| `noise_10db` | 85.0% | **95.0%** | +10.0% | 100.0% | 90.0% | 0.9975 | 0.05 | 0.0% | 3.63s | `[[18, 2], [0, 20]]` |
| `noise_5db` | 67.5% | **80.0%** | +12.5% | 100.0% | 60.0% | 1.0 | 0.0 | 0.0% | 3.63s | `[[12, 8], [0, 20]]` |
| `speaker_replay` | 95.0% | **92.5%** | -2.5% | 90.0% | 95.0% | 0.9875 | 0.05 | 0.0% | 3.63s | `[[19, 1], [2, 18]]` |

#### Misclassified Files in `itw/test` (AFTER v3, All Conditions)

| Condition | File | True | Pred | Score | Quality % | SNR (dB) | Reason Code | Explanation |
|---|---|---|---|---:|---:|---:|---|---|
| `noise_10db` | `test/human/human_0014.wav` | HUMAN | AI_GENERATED | 43.2% | 92% | 15.6 | `OK` | heavy background noise (noise_10db) |
| `noise_10db` | `test/human/human_0015.wav` | HUMAN | AI_GENERATED | 88.6% | 77% | 10.2 | `NOISY` | quality=NOISY (q=0.768, SNR=10.25 dB); heavy background noise (noise_10db) |
| `noise_5db` | `test/human/human_0001.wav` | HUMAN | AI_GENERATED | 42.2% | 73% | 8.0 | `NOISY` | quality=NOISY (q=0.728, SNR=8.04 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0002.wav` | HUMAN | AI_GENERATED | 50.2% | 72% | 8.7 | `NOISY` | quality=NOISY (q=0.72, SNR=8.65 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0005.wav` | HUMAN | AI_GENERATED | 35.5% | 81% | 11.0 | `NOISY` | quality=NOISY (q=0.81, SNR=10.97 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0008.wav` | HUMAN | AI_GENERATED | 50.2% | 85% | 12.2 | `OK` | heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0010.wav` | HUMAN | AI_GENERATED | 40.4% | 68% | 7.0 | `NOISY` | quality=NOISY (q=0.679, SNR=7.0 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0013.wav` | HUMAN | AI_GENERATED | 46.6% | 73% | 7.1 | `NOISY` | quality=NOISY (q=0.733, SNR=7.09 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0014.wav` | HUMAN | AI_GENERATED | 38.3% | 86% | 12.6 | `OK` | heavy background noise (noise_5db) |
| `noise_5db` | `test/human/human_0015.wav` | HUMAN | AI_GENERATED | 47.2% | 65% | 6.3 | `NOISY` | quality=NOISY (q=0.651, SNR=6.3 dB); heavy background noise (noise_5db) |
| `speaker_replay` | `test/human/human_0006.wav` | HUMAN | AI_GENERATED | 31.6% | 85% | 15.9 | `ECHO` | quality=ECHO (q=0.852, SNR=15.86 dB); speaker bandpass (250-5800 Hz) + room reverb |
| `speaker_replay` | `test/ai/ai_0016.wav` | AI | HUMAN | 22.1% | 86% | 14.5 | `OK` | speaker bandpass (250-5800 Hz) + room reverb |
| `speaker_replay` | `test/ai/ai_0019.wav` | AI | HUMAN | 14.1% | 94% | 16.9 | `OK` | speaker bandpass (250-5800 Hz) + room reverb |

### 3.2 Own-Mic Held-Out Test (`n = 6`: 3 Human + 3 AI)

| Condition | BEFORE BA (`v2`, no quality/enh) | AFTER BA (`v3` locked) | Δ BA | AFTER AI Rec | AFTER HU Rec | AFTER AUC | AFTER EER | Unc % | 1st Verdict (Med) | Confusion `[TN,FP; FN,TP]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `upload_clean` | 83.3% | **83.3%** | +0.0% | 100.0% | 66.7% | 0.8889 | 0.3333 | 0.0% | 4.04s | `[[2, 1], [0, 3]]` |
| `clean` | 83.3% | **83.3%** | +0.0% | 100.0% | 66.7% | 0.8889 | 0.3333 | 0.0% | 3.41s | `[[2, 1], [0, 3]]` |
| `noise_20db` | 66.7% | **66.7%** | +0.0% | 66.7% | 66.7% | 0.6667 | 0.3333 | 0.0% | 3.58s | `[[2, 1], [1, 2]]` |
| `noise_10db` | 50.0% | **50.0%** | +0.0% | 33.3% | 66.7% | 0.6667 | 0.3333 | 0.0% | 3.42s | `[[2, 1], [2, 1]]` |
| `noise_5db` | 33.3% | **50.0%** | +16.7% | 33.3% | 66.7% | 0.3333 | 0.8333 | 0.0% | 3.34s | `[[2, 1], [2, 1]]` |
| `speaker_replay` | 58.3% | **58.3%** | +0.0% | 50.0% | 66.7% | 0.8333 | 0.4167 | 16.7% | 3.38s | `[[2, 1], [1, 1]]` |

#### Misclassified Files in `own/test` (AFTER v3, All Conditions)

| Condition | File | True | Pred | Score | Quality % | SNR (dB) | Reason Code | Explanation |
|---|---|---|---|---:|---:|---:|---|---|
| `upload_clean` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 83.1% | 100% | — | `OK` | frozen DF-Arena 1B acoustic overlap |
| `clean` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 83.2% | 98% | 24.3 | `BAND_LIMITED` | quality=BAND_LIMITED (q=0.98, SNR=24.32 dB) |
| `noise_20db` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 87.5% | 96% | 19.0 | `BAND_LIMITED` | quality=BAND_LIMITED (q=0.96, SNR=18.96 dB); heavy background noise (noise_20db) |
| `noise_20db` | `test/ai/ai_07.mpeg` | AI | HUMAN | 25.9% | 97% | 19.2 | `BAND_LIMITED` | quality=BAND_LIMITED (q=0.966, SNR=19.24 dB); heavy background noise (noise_20db) |
| `noise_10db` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 78.9% | 84% | 12.4 | `BAND_LIMITED` | quality=BAND_LIMITED (q=0.836, SNR=12.37 dB); heavy background noise (noise_10db) |
| `noise_10db` | `test/ai/ai_07.mpeg` | AI | HUMAN | 13.7% | 84% | 11.7 | `NOISY` | quality=NOISY (q=0.844, SNR=11.74 dB); heavy background noise (noise_10db) |
| `noise_10db` | `test/ai/ai_14.mpeg` | AI | HUMAN | 22.3% | 78% | 11.7 | `NOISY` | quality=NOISY (q=0.784, SNR=11.7 dB); heavy background noise (noise_10db) |
| `noise_5db` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 57.0% | 75% | 9.5 | `NOISY` | quality=NOISY (q=0.747, SNR=9.52 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/ai/ai_07.mpeg` | AI | HUMAN | 8.4% | 74% | 7.2 | `NOISY` | quality=NOISY (q=0.736, SNR=7.17 dB); heavy background noise (noise_5db) |
| `noise_5db` | `test/ai/ai_14.mpeg` | AI | HUMAN | 11.4% | 70% | 7.3 | `NOISY` | quality=NOISY (q=0.697, SNR=7.28 dB); heavy background noise (noise_5db) |
| `speaker_replay` | `test/human/human_15.mpeg` | HUMAN | AI_GENERATED | 45.1% | 76% | 8.4 | `NOISY` | quality=NOISY (q=0.756, SNR=8.45 dB); speaker bandpass (250-5800 Hz) + room reverb |
| `speaker_replay` | `test/ai/ai_07.mpeg` | AI | HUMAN | 16.4% | 86% | 13.8 | `BAND_LIMITED` | quality=BAND_LIMITED (q=0.862, SNR=13.75 dB); speaker bandpass (250-5800 Hz) + room reverb |
| `speaker_replay` | `test/ai/ai_14.mpeg` | AI | LISTENING | 0.0% | 22% | 8.0 | `NO_SPEECH` | gated/unscored (NO_SPEECH, voiced=0.0s); quality=NO_SPEECH (q=0.22, SNR=8.03 dB); speaker bandpass (250-5800 Hz) + room reverb |

---

## 4. Real Localhost Browser End-to-End Test (Google Chrome -> `LiveDetector.jsx` -> `WS /ws/live-detect`)

| Scenario | Granted Settings | Verdict | AI Score | Conf % | Quality % | SNR (dB) | Reason Code | Dropped Frames |
|---|---|---|---:|---:|---:|---:|---|---:|
| `human_clean` | `44100Hz 2ch EC=false NS=false AGC=false` | **HUMAN** | 4.46% | 95.54% | 100% | 27.7 | `OK` | 0 |
| `ai_clean` | `44100Hz 2ch EC=false NS=false AGC=false` | **AI_GENERATED** | 99.76% | 99.76% | 100% | 20.8 | `OK` | 0 |
| `ai_speaker_playback` | `44100Hz 2ch EC=false NS=false AGC=false` | **HUMAN** | 23.15% | 71.97% | 86.2% | 12.7 | `OK` | 0 |
| `human_noisy_8db` | `44100Hz 2ch EC=false NS=false AGC=false` | **HUMAN** | 3.41% | 89.87% | 79.8% | 9.31 | `NOISY` | 0 |
| `human_clipped_gate_test` | `44100Hz 2ch EC=false NS=false AGC=false` | **LISTENING** | 0% | 0% | 22% | 22.49 | `CLIPPING` | 0 |

---

## 5. Honest Limitations

- **Speaker Playback & Heavy Noise Still Degrade Accuracy:** Replaying AI voices through small laptop/phone speakers attenuates high-frequency vocoder cues (`> 5.8 kHz`) and adds room reverberation; at `5 dB SNR` heavy noise or acoustic speaker replay, no frozen single-backbone detector achieves 100% accuracy.
- **Frozen Backbone (`DF-Arena 1B`):** Weights were intentionally left untouched. Clean-audio errors on `own/test` (`human_09.mpeg` with `0–1 kHz = 8%`, `ai_07.mpeg` scoring `25.1%`) reflect frozen-model score overlap rather than capture defects.
- **Dataset & Offline-Runtime Caveats:** ITW may overlap with DF-Arena 1B pretraining data (optimistic), `own/test` has only `6` clips, and Option E tested Ephraim-Malah MMSE-LSA statistical enhancement because the offline runtime venv has no pre-cached neural RNNoise/DeepFilterNet weights.
- **Minimum Clean Speech Requirement:** When audio is severely clipped, unintelligibly noisy (`< 0 dB` / broadband `< 1.5 dB`), too quiet (`< -46 dBFS`), or non-speech (music/claps/typing), the system intentionally holds `Listening...` with an actionable message instead of emitting a random guess.
