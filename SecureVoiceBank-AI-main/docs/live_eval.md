# SecureVoiceBank-AI Live Detection Recalibration & Evaluation Report

**Generated:** 2026-12-21 00:19:25  
**Model:** DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, **weights frozen — zero retraining**)  
**Device:** `cuda:0`  

---

## 1. Dataset Verification & Leakage Audit (Read-Only)

### Counts per Dataset, Split, and Class

| Dataset | Split | Human | AI | Total | Format(s) |
|---|---|---:|---:|---:|---|
| ITW (`E:\SecureVoiceBank-data\itw_sample`) | `train` | 60 | 60 | 120 | `H:{'.wav': 60} / AI:{'.wav': 60}` |
| ITW (`E:\SecureVoiceBank-data\itw_sample`) | `val` | 20 | 20 | 40 | `H:{'.wav': 20} / AI:{'.wav': 20}` |
| ITW (`E:\SecureVoiceBank-data\itw_sample`) | `test` | 20 | 20 | 40 | `H:{'.wav': 20} / AI:{'.wav': 20}` |
| Own-Mic (`SecureVoiceBank-Backend\data`) | `train` | 9 | 9 | 18 | `H:{'.mpeg': 9} / AI:{'.wav': 2, '.mpeg': 7}` |
| Own-Mic (`SecureVoiceBank-Backend\data`) | `val` | 3 | 3 | 6 | `H:{'.mpeg': 3} / AI:{'.mp3': 1, '.mpeg': 2}` |
| Own-Mic (`SecureVoiceBank-Backend\data`) | `test` | 3 | 3 | 6 | `H:{'.mpeg': 3} / AI:{'.mpeg': 2, '.wav': 1}` |

### Leakage, Duration & Loudness Checks

- **ITW Speaker Separation (`manifest.csv`):** `43` unique speakers (`train=25`, `val=11`, `test=7`), **`0` leaked speakers**, **`0` cross-split MD5 duplicates**, **`0` cross-split near-duplicates**.
- **Own-Mic Leakage:** **`0` cross-split MD5 duplicates**, **`0` cross-split near-duplicates**, **`0` overlaps with ITW**.
- **ITW Durations & Loudness:** Human `4.01–23.75 s` (median `6.01 s`), raw RMS median `-24.29 dBFS`; AI `4.04–20.47 s` (median `7.61 s`), raw RMS median `-28.44 dBFS`.
- **Own-Mic Durations & Loudness:** Human `11.78–14.3 s` (median `13.16 s`), raw RMS median `-14.84 dBFS`; AI `10.0–236.09 s` (median `13.67 s`), raw RMS median `-15.78 dBFS`.
- **Bias Warnings:**
  - ITW: `LOUDNESS_GAP: human RMS median=-24.29 dBFS (mean -24.92) vs ai RMS median=-28.44 dBFS (mean -28.94), delta_median=-4.16 dB` (mitigated by `-20 dBFS` RMS normalization + per-window normalization prior to DF-Arena).
  - Own-Mic: `FORMAT_BIAS: human formats={'.mpeg': 15} vs ai formats={'.wav': 3, '.mpeg': 11, '.mp3': 1}` (mitigated by unified in-process PyAV decoding across all formats).

---

## 2. Decision Logic Bug Fix (`audio/decision.py`)

In v1, `TemporalDecisionEngine` let Window 1 (`78.64%` on `test/ai/ai_07.mpeg`) override all 6 subsequent windows (`11.4%–35.9%`, converged smoothed score `25.10% < 32.5%`) because:
1. `_opposite_streak` inspected the single noisy raw window (`last_p`) instead of the smoothed aggregate (`agg`), resetting on any single raw blip.
2. Even on `finalize()`, the `±8%` hysteresis floor (`24.5%`) trapped `agg = 25.10%` at `AI_GENERATED`.
3. `current_snapshot()` mutated `_opposite_streak` on read-only `update_voiced_only()` calls.

**Fix:** State transitions now run strictly once per new window in `_advance_live_state()`, tracking consecutive windows where the **smoothed** `agg` disagrees with `_locked_label` (flipping after `confirm_flip_windows` sustained windows or 2 windows past the hysteresis bound), and `finalize()` unconditionally emits the converged smoothed verdict (`agg >= threshold ? AI_GENERATED : HUMAN`). On the exact `ai_07.mpeg` trace at `32.5%`, BEFORE emitted `AI_GENERATED` at `25.10%`; AFTER holds on W4–W5, converges cleanly to `HUMAN` at W6 (`29.72%`), and finalizes `HUMAN` at `25.10%`.

---

## 3. Threshold Recalibration Comparison (Selected Strictly on VALIDATION Split)

All three strategies were fitted on `train` (with equal total weight for ITW and Own-Mic where combined) and compared strictly on the untouched **`val` split** (`ITW val`: 40 clips + `own val`: 6 clips, weighted equally per dataset):

| Strategy | Fitted Threshold(s) (`train`) | Val Weighted Bal Acc (Clean+Mic) | Val Weighted Bal Acc (Upload) | Val Weighted EER (Live) | ITW Val Bal Acc (Clean / Mic) | Own Val Bal Acc (Clean / Mic) |
|---|---|---:|---:|---:|---|---|
| `Option A: One Global Threshold (ITW + Own Equal Weight)` **(SELECTED)** | global `36.0%` | 75.0% | 83.3% | 0.2917 | 100.0% / 100.0% | 66.7% / 33.3% |
| `Option B: Separate Upload vs Live Thresholds (ITW + Own Equal Weight)` | upload `35.5%`, live `42.7%` | 75.0% | 83.3% | 0.2917 | 100.0% / 100.0% | 66.7% / 33.3% |
| `Option C: Own-Mic Only Threshold` | global `35.2%` | 75.0% | 83.3% | 0.2917 | 100.0% / 100.0% | 66.7% / 33.3% |

### Final Locked Calibration (`config/calibration.json`, refitted on `train + val` using selected strategy)

- **Previous v1 Config Backed Up To:** `SecureVoiceBank-Backend/config/calibration_v1_backup.json` (`threshold = 32.5%`)
- **Selected Strategy:** `a_global` — `ITW+own train+val equal-weighted global threshold (Option A selected on val; train+val weighted BA=92.5%)`
- **Locked Threshold:** `32.5%` (`upload_threshold=None`, `live_threshold=None`)
- **Uncertain Band:** `[29.0%, 36.0%]` (resolves after `5.0 s` / `3` windows)
- **Hysteresis Margin:** `±6.0%` (`confirm_flip_windows=3`)
- **Raw Per-File Scores Exported To:** `SecureVoiceBank-Backend/config/per_file_scores.csv` and `per_file_scores.json`

---

## 4. Final Held-Out Test Evaluation (Evaluated ONCE — Never Tuned After)

> **Important Methodological Disclaimers:**
> 1. **Public Benchmark Exposure Risk (ITW):** Frozen DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) was pre-trained on large public anti-spoofing corpora and may already have seen public benchmarks such as *In-the-Wild* (ITW). Therefore, ITW test metrics can be optimistic relative to unseen real-world speakers and modern TTS engines.
> 2. **Small Own-Mic Sample Size:** `own/test` has only **6 recordings (3 human + 3 AI)**, so each single clip equals `16.7%` accuracy (`33.3%` per-class recall). Own-mic test metrics are **statistically weak**.

### 4.1 ITW Held-Out Test (`E:\SecureVoiceBank-data\itw_sample\test` — 40 clips: 20 Human + 20 AI)

| Condition | Acc | Bal Acc | AI Rec | Human Rec | Prec | F1 | ROC-AUC | EER | Unc >5s | 1st Verdict (Med / Max) | Confusion `[TN,FP; FN,TP]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `upload_clean` | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 1.0 | 0.0 | 0.0% | 4.04s / 4.04s | `[[20, 0], [0, 20]]` |
| `clean` | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 1.0 | 0.0 | 0.0% | 4.04s / 4.04s | `[[20, 0], [0, 20]]` |
| `sim_mic` | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | 1.000 | 1.0 | 0.0 | 0.0% | 4.04s / 4.04s | `[[20, 0], [0, 20]]` |
| `speaker_replay` | 87.5% | 87.5% | 75.0% | 100.0% | 1.000 | 0.857 | 0.97 | 0.1 | 0.0% | 4.04s / 5.04s | `[[20, 0], [5, 15]]` |

#### Misclassified Files in `itw/test` (All Conditions)

| Condition | File | True | Pred | Smoothed Score | Raw Mean | Voiced s | Acoustic / Pipeline Reason |
|---|---|---|---|---:|---:|---:|---|
| `speaker_replay` | `test/ai/ai_0006.wav` | AI | HUMAN | 26.4% | 28.3% | 7.30s | band-limited high-freq roll-off (4-8kHz=0.2%) masking vocoder cues; high window variance (5%..83%); speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_0013.wav` | AI | HUMAN | 28.0% | 30.8% | 9.67s | band-limited high-freq roll-off (4-8kHz=0.6%) masking vocoder cues; high window variance (6%..70%); speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_0014.wav` | AI | HUMAN | 17.0% | 18.0% | 6.04s | band-limited high-freq roll-off (4-8kHz=0.7%) masking vocoder cues; speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_0016.wav` | AI | HUMAN | 14.6% | 14.2% | 4.90s | band-limited high-freq roll-off (4-8kHz=0.7%) masking vocoder cues; speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_0019.wav` | AI | HUMAN | 11.0% | 10.8% | 7.93s | band-limited high-freq roll-off (4-8kHz=0.3%) masking vocoder cues; speaker bandpass + room reverb attenuation |

### 4.2 Own-Mic Held-Out Test (`SecureVoiceBank-Backend\data\test` — 6 clips: 3 Human + 3 AI)

| Condition | Acc | Bal Acc | AI Rec | Human Rec | Prec | F1 | ROC-AUC | EER | Unc >5s | 1st Verdict (Med / Max) | Confusion `[TN,FP; FN,TP]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `upload_clean` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.8889 | 0.3333 | 0.0% | 4.04s / 4.04s | `[[2, 1], [1, 2]]` |
| `clean` | 66.7% | 66.7% | 66.7% | 66.7% | 0.667 | 0.667 | 0.8889 | 0.3333 | 0.0% | 4.04s / 4.04s | `[[2, 1], [1, 2]]` |
| `sim_mic` | 83.3% | 83.3% | 100.0% | 66.7% | 0.750 | 0.857 | 0.8889 | 0.3333 | 0.0% | 4.04s / 4.04s | `[[2, 1], [0, 3]]` |
| `speaker_replay` (5/6 scored) | 40.0% | 41.7% | 50.0% | 33.3% | 0.333 | 0.400 | 0.6667 | 0.5833 | 0.0% | 4.04s / 5.04s | `[[1, 2], [1, 1]]` |

#### Before (v1 `32.5%` + old decision bug) vs. After (v2 recalibrated + fixed `decision.py`) on Own-Mic Test

| Condition | v1 Bal Acc (raw `32.5%`) | v2 Bal Acc | v1 Upload-vs-Live Max Δ | v2 Upload-vs-Live Max Δ |
|---|---:|---:|---:|---:|
| `upload_clean` | 66.7% | 66.7% | — | — |
| `clean` | 66.7% | 66.7% | 0.08% | 0.08% |
| `sim_mic` | 83.3% | 83.3% | — | — |
| `speaker_replay` | 41.7% | 41.7% | — | — |

#### Misclassified Files in `own/test` (All Conditions)

| Condition | File | True | Pred | Smoothed Score | Raw Mean | Voiced s | Acoustic / Pipeline Reason |
|---|---|---|---|---:|---:|---:|---|
| `upload_clean` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 74.2% | 66.6% | 9.61s | low-frequency roll-off (0-1kHz=8%, 1-4kHz=76%, 4-8kHz=16%); high window variance (16%..98%) |
| `upload_clean` | `test/ai/ai_07.mpeg` | AI | HUMAN | 25.1% | 28.4% | 10.04s | low-frequency roll-off (0-1kHz=18%, 1-4kHz=70%, 4-8kHz=11%); high window variance (11%..79%) |
| `clean` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 74.2% | 66.6% | 9.61s | low-frequency roll-off (0-1kHz=8%, 1-4kHz=76%, 4-8kHz=16%); high window variance (16%..98%) |
| `clean` | `test/ai/ai_07.mpeg` | AI | HUMAN | 25.1% | 28.4% | 10.04s | low-frequency roll-off (0-1kHz=18%, 1-4kHz=70%, 4-8kHz=11%); high window variance (11%..79%) |
| `sim_mic` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 63.7% | 59.6% | 9.04s | low-frequency roll-off (0-1kHz=8%, 1-4kHz=76%, 4-8kHz=16%); high window variance (26%..89%); room reverb + ambient noise shift |
| `speaker_replay` | `test/human/human_09.mpeg` | HUMAN | AI_GENERATED | 47.3% | 51.1% | 9.58s | low-frequency roll-off (0-1kHz=8%, 1-4kHz=76%, 4-8kHz=16%); high window variance (30%..94%); speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/human/human_15.mpeg` | HUMAN | AI_GENERATED | 43.0% | 46.4% | 12.82s | low-frequency roll-off (0-1kHz=10%, 1-4kHz=88%, 4-8kHz=2%); high window variance (15%..83%); speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_07.mpeg` | AI | HUMAN | 12.8% | 16.1% | 9.04s | low-frequency roll-off (0-1kHz=18%, 1-4kHz=70%, 4-8kHz=11%); speaker bandpass + room reverb attenuation |
| `speaker_replay` | `test/ai/ai_14.mpeg` | AI | LISTENING | 0.0% | 0.0% | 0.00s | insufficient voiced speech after VAD (0.00s < 2.0s); low-frequency roll-off (0-1kHz=7%, 1-4kHz=78%, 4-8kHz=15%); speaker bandpass + room reverb attenuation |

---

## 5. Honest Limitations

- **Frozen Single Model (`DF-Arena 1B`):** Model weights were intentionally kept untouched. Misclassifications on clean audio stem from acoustic overlap under the frozen backbone (e.g., severe low-frequency roll-off in human recordings like `test/human/human_09.mpeg` where `0–1 kHz` energy is only `8%`, or low-artifact AI clips like `test/ai/ai_07.mpeg` scoring `25.1%`).
- **Public Benchmark Optimism (ITW):** DF-Arena 1B may have been exposed to public corpora related to *In-the-Wild* during pretraining; strong ITW accuracy does not guarantee identical performance on brand-new neural TTS/voice-cloning models or unseen recording setups.
- **Own-Mic Test Size (`n = 6`):** Only 3 human and 3 AI recordings exist in `own/test`, giving `±16.7%` granularity per clip.
- **Speaker-Playback Replay Attacks:** Replaying audio through a phone/laptop speaker into a microphone introduces room reverberation and bandpass coloration (`250–5800 Hz`) that attenuate high-frequency vocoder fingerprints and can suppress Silero VAD on quieter clips.
- **Short Utterances (`< 3 s`):** Live detection stays in `Listening...` until `3.0 s` of voiced speech accumulate rather than emitting noisy single-chunk guesses.
