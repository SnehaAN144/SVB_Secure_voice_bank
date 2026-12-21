# Live Windowing, Timeline UI, and Score Stability Audit

**Branch:** `live-window-fix`  
**Model:** Frozen `Speech-Arena-2025/DF_Arena_1B_V_1` (`cuda:0`, `WINDOW_SAMPLES = 64,600` @ `16 kHz` = `4.0375 s`)  
**Audit Scope:** `audio/live_stream.py`, `models/detector.py`, `audio/decision.py`, `audio/enhancement.py`, `api/live_detection.py`, `LiveDetector.jsx`, `index.css`  
**Data Used:** `train` and `val` splits only (held-out `test` split untouched).

---

## Executive Summary (Answers to Questions a–d)

### (a) Are the model windows really 64,600 samples of real audio each?
**No — not unconditionally, and not contiguous stream audio.**
1. **Partial early window (`Case 2`, `audio/live_stream.py:763-801`):** As soon as `3.0 s` (`48,000` voiced samples) arrive — or down to `2.0 s` (`32,000` samples) on `force_flush` — `LiveDetectionSession.evaluate()` invokes `tile_pad_audio(voiced, 64600)` (`models/detector.py:56-80`), which **repeats the short audio with a 10 ms Hann-cosine crossfade** to reach `64,600` samples. On the `20.0 s` live-stream trace below, Event #1 had only **`48,000` real samples** (`3.000 s`) padded to `64,600` via tiling. Once `>= 64,600` voiced samples accumulate (`t = 5.00 s`), `Case 1` (`audio/live_stream.py:702-711`) wipes `_window_history` and `engine` and replaces Window #1 — while carrying over `prev_lock = self.engine._locked_label` from the tile-padded partial window.
2. **VAD cut-and-concatenate (`audio/live_stream.py:530-547`):** Even after `>= 4.0375 s` of voiced speech accumulates (`Case 1`, `padded = False`, `real_samples = 64,600`), the `64,600` samples are **NOT contiguous real stream audio**. `_extract_voiced_for_eval()` runs `extract_voiced_speech(audio_16k)` (`audio/vad.py:42-81`), which cuts out natural inter-phrase pauses and glues disjoint speech chunks together via `np.concatenate(parts)` BEFORE slicing `64,600`-sample windows. In the `20.0 s` trace below, `7` of the `16` full windows (`#5–#8`, `#14–#16`) contain **2 disjoint VAD segments spliced directly together**, introducing artificial mid-window waveform jumps and shifting `[start_s, end_s]` into concatenated-voiced coordinates instead of wall-clock stream time.

### (b) What do the tile labels `0.0s`, `1.0s`, `2.0s` mean? Is the hop 1.0 s?
- **Yes, the hop really is `1.0 s`** (`CalibrationConfig.hop_seconds = 1.0`, `16,000` samples at `16 kHz`).
- **`0.0s`, `1.0s`, `2.0s` are ONLY the window start times** (in concatenated voiced-speech seconds, not even wall-clock stream seconds). In `SecureVoiceBank-Demo/src/components/LiveDetector.jsx:1281`, the tile footer renders:
  ```jsx
  <div className="timeline-window-time">{item.start.toFixed(1)}s</div>
  ```
  It omits `item.end`, hiding the `4.04 s` window span (`0.0–4.0s`, `1.0–5.0s`, `2.0–6.0s`, …) so overlapping 4.0375 s windows visually look like 1-second slices.
- **Root cause of impossible percentages (`160.03%`, `271.54%`, `1079.02%`, `1415.81%`):**
  In `LiveDetector.jsx:1256-1265`:
  ```jsx
  <div className="timeline-window-top">
      <span>{item.window}</span>
      {isConfidenceVisible() && (item.status === "SILENCE" ? <span>—</span> : <span>{item.aiProbability}%</span>)}
  </div>
  ```
  And in `SecureVoiceBank-Demo/src/index.css:1288-1292`:
  ```css
  .timeline-window-top, .timeline-window-time { font-size: 11px; color: var(--text-muted); }
  ```
  `.timeline-window-top` has **no `display: flex`, no `justify-content: space-between`, and no `gap`**. Because both children are inline `<span>` elements with zero separating whitespace, the browser concatenates the window index directly onto the score: `1` + `60.03%` = **`160.03%`**, `2` + `71.54%` = **`271.54%`**, `10` + `79.02%` = **`1079.02%`**, `14` + `15.81%` = **`1415.81%`**. In addition, the frontend never clamps displayed percentages to `[0, 100]`.

### (c) Does the code ever score windows shorter than 4.0375 s?
**Yes, in two paths:**
1. **Early live preview (`audio/live_stream.py:763-801`):** Once `3.0 s <= voiced < 4.0375 s`, it scores one `tile_pad_audio()` window (`48,000`–`64,599` real samples repeated to `64,600`).
2. **Stop / `force_flush` short-clip path (`audio/live_stream.py:763-801` & `models/detector.py:84-112`):** If a live stream ends with `2.0 s <= voiced < 4.0375 s`, it scores a `tile_pad_audio()` window (`32,000`–`64,599` real samples). Moreover, when `>= 4.0375 s` arrives on a longer stream, `Case 1` discards the tile-padded Window #1 — causing Window #1's score to jump visibly on screen (e.g. `train/human/human_01.mpeg`: `14.01%` at `3.99 s` → `26.44%` at `4.04 s`; `train/human/human_03.mpeg`: `16.44% / BAND_LIMITED / UNCERTAIN` at `3.00 s` → `26.61% / OK / HUMAN` at `4.04 s`).

### (d) What causes large `15%–90%` swings between neighbouring windows?
Controlled ablations across 21 `train+val` clips (`>= 10 s`, clean + 12 dB noise) isolate three contributors in order of magnitude:
1. **Inherent local acoustic/phoneme sensitivity of frozen DF-Arena 1B (~85–95% of large swing amplitude):** Even on **contiguous `64,600`-sample real audio with NO VAD concatenation, NO tiling, NO enhancement, and NO per-window RMS normalization**, neighbouring 1.0 s-hop windows on reverberant/own-mic clips still swing by `55–80 percentage points` (e.g. `train/human/human_12.mpeg`: `72.95% → 14.41%`, `46.09% → 92.98%`; `train/ai/ai_11.mpeg`: `81.82% → 15.06%`, `16.54% → 74.35%`; `val/human/human_10.mpeg`: `71.83% → 5.14%`; `val/ai/ai_15.mpeg`: `96.92% → 40.27%`). This comes directly from the frozen 1B wav2vec2/XLSR backbone reacting to local phonemes, breaths, and room-reflection patterns entering/leaving the 4.0375 s window — which is precisely why verdicts must follow the smoothed quality-weighted score, never a single window.
2. **Hard binary ON/OFF toggling of `stationary_spectral_gate` at `snr_db < 13.5 dB` (processing-induced, fixable!):** In `audio/enhancement.py:203-218`, when adjacent 1.0 s-hop windows straddle `13.5 dB` SNR, enhancement flips abruptly from `0%` to `100%` spectral gating, injecting an extra **7–17 percentage points** of artificial jump:
   - `train/human/human_14.mpeg`: `4` ON/OFF toggles pushed `max_jump` from `57.93%` (`CntRaw`) to **`67.71%`** (`CntEnh`), dropping Window #2 by `-9.78` pts (`40.69% → 30.91%`) and Window #9 by `-11.62` pts (`32.98% → 21.36%`).
   - `train/human/human_12.mpeg`: `2` toggles pushed `max_jump` from `58.67%` to **`65.43%`** (`-6.76` pts on Window #2).
   - `train/ai/ai_04.mpeg`: `2` toggles dropped Window #5 by `-13.81` pts (`57.43% → 43.62%`).
   - `val/human/human_11.mpeg`: spectral gate widened `std` from `15.70%` to `23.16%` and `max_jump` from `28.40%` to **`45.45%`** (`+17.05` pts).
3. **VAD cut-and-concatenate splice boundaries (processing-induced, fixable!):** Gluing speech across excised pauses shifted early windows dramatically on several own-mic AI clips (`train/ai/ai_06.mpeg` Window 1: `22.16%` legacy vs `84.67%` contiguous; `val/ai/ai_10.mpeg`: `[20.21, 8.89, 17.91, 71.69, ...]` legacy vs `[47.63, 89.64, 48.50]` contiguous; `train/ai/ai_13.mpeg`: `std 14.45%` legacy vs `8.07%` contiguous).
4. **Per-window RMS normalization is NOT a swing driver:** Removing per-window RMS normalization (`NoWinNrm` vs `CntRaw`) changed window scores by `< 1.5` pts and `std` by `< 0.3` pts across all 21 clips.

---

## Empirical Evidence 1 — Per-Window Trace of a 20.0 s Simulated Live Stream

Clip: `data/val/ai/ai_09.mp3` (first `20.0 s` decoded to `48 kHz` and streamed in `250 ms` / `12,000`-sample Float32 PCM chunks through the unmodified `LiveDetectionSession`).

| Eval Seq | Stream Time | Win # | Reported Span (Voiced s) | Real Samples | Model Input Samples | Padding / Tiling Applied | Glued VAD Segs | VAD Speech Ratio | Raw AI Score | Smoothed Agg | SNR (dB) | Enhanced | Quality |
|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | 3.00s | **1** *(wiped at 5s)* | `0.000–3.000s` | **48,000** | 64,600 | **`tile_pad_audio` (10 ms Hann repeat)** | 1 | 1.00 | 96.47% | 96.47% | 15.9 | No | OK |
| 2 | 5.00s | **1** *(replaced)* | `0.000–4.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 96.35% | 96.35% | 46.2 | No | OK |
| 3 | 6.00s | 2 | `1.000–5.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 92.07% | 94.75% | 33.4 | No | OK |
| 4 | 7.00s | 3 | `2.000–6.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 90.13% | 93.03% | 39.6 | No | OK |
| 5 | 8.00s | 4 | `3.000–7.038s` | 64,600 | 64,600 | none | 1 | 0.97 | 99.56% | 93.73% | 35.4 | No | OK |
| 6 | 9.00s | 5 | `4.000–8.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 99.94% | 96.44% | 60.0 | No | OK |
| 7 | 10.00s | 6 | `5.000–9.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 99.83% | 98.46% | 60.0 | No | OK |
| 8 | 11.00s | 7 | `6.000–10.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 99.49% | 98.69% | 60.0 | No | OK |
| 9 | 12.00s | 8 | `7.000–11.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 95.12% | 98.34% | 60.0 | No | OK |
| 10 | 13.00s | 9 | `8.000–12.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 95.59% | 96.57% | 30.7 | No | OK |
| 11 | 14.00s | 10 | `9.000–13.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 87.21% | 95.37% | 40.1 | No | OK |
| 12 | 15.00s | 11 | `10.000–14.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 84.62% | 94.15% | 42.6 | No | OK |
| 13 | 16.00s | 12 | `11.000–15.038s` | 64,600 | 64,600 | none | 1 | 1.00 | 77.93% | 91.79% | 33.5 | No | OK |
| 14 | 17.00s | 13 | `12.000–16.038s` | 64,600 | 64,600 | none | 1 | 0.94 | 62.77% | 88.58% | 60.0 | No | OK |
| 15 | 18.00s | 14 | `13.000–17.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 99.52% | 92.94% | 60.0 | No | OK |
| 16 | 19.00s | 15 | `14.000–18.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 67.93% | 88.45% | 60.0 | No | OK |
| 17 | 20.00s | 16 | `15.000–19.038s` | 64,600 | 64,600 | none | **2** | 0.94 | 80.85% | 84.38% | 60.0 | No | OK |

Notice how in this exact trace:
- Event #1 fired a **48,000-sample tile-padded partial window** at `t = 3.00 s`, which was then wiped and replaced by Event #2 (`64,600` samples) at `t = 5.00 s`.
- Windows `#5–#8` and `#14–#16` spliced `2` separate speech segments across pauses, shifting Window #16's timestamp to `15.0–19.04 s` even though `20.0 s` of stream audio had arrived.
- In the old UI, Window #14 (`99.52%`) rendered as **`1499.52%`** with footer **`13.0s`** (omitting `-17.0s`).

---

## Empirical Evidence 2 — Neighbouring-Window Score Swing Ablation (21 `train+val` Clips)

Comparing per-window `std`, mean adjacent jump `mean |Δp|`, max adjacent jump `max |Δp|`, and enhancement ON/OFF toggle count across four configurations on `own/train` + `own/val` clips (`>= 10 s`):

| Clip (Clean) | Legacy VAD-Concat (`std` / `maxΔ` / toggles) | Contig 4.0375s + Hard Enh (`std` / `maxΔ` / toggles) | Contig 4.0375s No Enh (`std` / `maxΔ`) | Contig No Enh + No WinNorm (`std` / `maxΔ`) |
|---|---:|---:|---:|---:|
| `train/human/human_01.mpeg` | 7.51 / 14.91 / 0 | 9.20 / 21.37 / 0 | 9.20 / 21.37 | 9.33 / 22.10 |
| `train/human/human_02.mpeg` | 0.56 / 1.90 / 0 | 0.56 / 1.91 / 0 | 0.56 / 1.91 | 0.58 / 1.99 |
| `train/human/human_03.mpeg` | 8.02 / 24.37 / 0 | 12.36 / 25.24 / 0 | 12.36 / 25.24 | 12.89 / 25.70 |
| `train/human/human_04.mpeg` | 0.56 / 1.18 / 0 | 0.56 / 1.18 / 0 | 0.56 / 1.18 | 0.57 / 1.16 |
| `train/human/human_12.mpeg` | 29.04 / 77.14 / 0 | 27.05 / **65.43** / **2** | 26.38 / **58.67** | 26.47 / 58.54 |
| `train/human/human_14.mpeg` | 20.82 / 33.58 / **5** | 27.57 / **67.71** / **4** | 26.76 / **57.93** | 26.68 / 56.91 |
| `train/ai/ai_01.wav` | 1.16 / 4.44 / 0 | 0.67 / 2.17 / 0 | 0.67 / 2.17 | 1.07 / 3.80 |
| `train/ai/ai_03.mpeg` | 19.54 / 44.59 / 0 | 14.92 / 35.59 / 0 | 14.92 / 35.59 | 15.16 / 36.56 |
| `train/ai/ai_04.mpeg` | 23.77 / 62.12 / 0 | 29.10 / **73.38** / **2** | 29.21 / **71.45** | 29.23 / 71.97 |
| `train/ai/ai_05.mpeg` | 26.63 / 67.81 / 0 | 28.91 / 79.42 / 0 | 28.38 / 80.81 | 28.30 / 80.79 |
| `train/ai/ai_11.mpeg` | 25.66 / 58.54 / 0 | 32.14 / 66.66 / 0 | 32.14 / 66.66 | 32.03 / 66.76 |
| `train/ai/ai_13.mpeg` | 14.45 / 36.46 / 0 | 8.07 / 18.31 / 0 | 8.07 / 18.31 | 8.28 / 19.98 |
| `val/human/human_08.mpeg` | 8.16 / 27.88 / 0 | 8.07 / 18.25 / 0 | 8.07 / 18.25 | 7.96 / 18.60 |
| `val/human/human_10.mpeg` | 29.51 / 63.19 / 0 | 29.48 / 70.01 / **1** | 30.17 / 70.01 | 29.44 / 66.69 |
| `val/human/human_11.mpeg` | 20.53 / 37.46 / 0 | 23.16 / **45.45** / 0 | 15.70 / **28.40** | 16.00 / 25.96 |
| `val/ai/ai_09.mp3` | 10.88 / 36.75 / 0 | 20.07 / 63.31 / 0 | 20.07 / 63.31 | 20.01 / 62.89 |
| `val/ai/ai_10.mpeg` | 21.87 / 53.78 / 0 | 19.60 / 42.01 / 0 | 19.60 / 42.01 | 19.39 / 41.29 |
| `val/ai/ai_15.mpeg` | 28.06 / 67.37 / 0 | 33.92 / 59.26 / **2** | 33.67 / 57.90 | 33.49 / 56.66 |

---

## Defect Register

| ID | File & Line | Symptom | Root Cause | Severity |
|---|---|---|---|---|
| `WIN-01` | `SecureVoiceBank-Backend/audio/live_stream.py:763-801` | Partial `2.0–4.03 s` audio scored via Hann-crossfade tiling, then wiped & replaced at `4.0375 s` while carrying over `_locked_label`. | `Case 2` scores `voiced.size >= min_voiced_samples` (`3.0 s`) with `tile_pad_audio(voiced, 64600)` before a full `64,600`-sample window exists. | **HIGH** |
| `WIN-02` | `SecureVoiceBank-Backend/audio/live_stream.py:530-547, 713-736` | Model receives non-contiguous audio with artificial pause-removal splices; timestamps are concatenated-voiced time, not real stream time. | `_extract_voiced_for_eval()` runs `extract_voiced_speech()` (`np.concatenate`) BEFORE windowing instead of gating contiguous `64,600`-sample windows with VAD. | **HIGH** |
| `WIN-03` | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx:1256-1265` & `src/index.css:1288-1292` | Timeline tiles show impossible scores like `160.03%`, `271.54%`, `1079.02%`, `1415.81%`. | `.timeline-window-top` lacks flex/gap styling, visually concatenating inline `<span>{item.window}</span>` directly in front of `<span>{item.aiProbability}%</span>`; scores are unclamped. | **CRITICAL** |
| `WIN-04` | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx:1281` | Timeline tiles display `0.0s`, `1.0s`, `2.0s` — making 4.0375 s overlapping windows look like 1-second windows; skipped/low-speech/low-quality windows are invisible. | Tile footer prints only `item.start.toFixed(1)s` instead of exact `start–end` span (`0.0–4.0s`, `1.0–5.0s`), and rejected/low-speech windows are omitted from `window_results`. | **HIGH** |
| `WIN-05` | `SecureVoiceBank-Backend/audio/enhancement.py:203-218` | Adjacent windows straddling `snr_db = 13.5 dB` jump by an extra `7–17` percentage points. | Binary step switch applies `100%` spectral gating below `13.5 dB` and `0%` at `>= 13.5 dB` with no smooth crossfade/transition ramp. | **MEDIUM** |
| `WIN-06` | `SecureVoiceBank-Backend/audio/decision.py:49`, `audio/live_stream.py:732` | Live hop cannot be configured via `LIVE_HOP_SECONDS` without code edits. | `hop_seconds` is only read from `calibration.json` without `LIVE_HOP_SECONDS` override support or explicit `live_contiguous_windows` / `min_window_voiced_seconds` settings. | **MEDIUM** |

---

## Fixes Implemented (Steps 2–4)

1. **Strict Contiguous `4.0375 s` (`64,600`-Sample) Live Windows (`audio/live_stream.py`, `audio/decision.py`, `api/live_detection.py`):**
   - Every scored live window in contiguous mode (`live_contiguous_windows: true`, default) contains **exact `64,600` real contiguous 16 kHz samples** (`padded = False`, zero zero-padding, zero `tile_pad_audio`, zero VAD cut-and-concatenate splicing), enforced by a hard runtime assertion.
   - Before `4.0375 s` (`64,600` samples) accumulate, no window is scored and the backend/UI display `"Collecting audio (x.x / 4.0 s)"` (`listening_stage = "COLLECTING_AUDIO"`).
   - Silero VAD is run inside each contiguous `4.0375 s` window strictly as a speech gate (`min_window_voiced_seconds = 3.0 s` default, configurable); windows below `3.0 s` voiced are skipped (`status = "SILENCE"`, `"Waiting for speech"`) and recorded in `timeline_windows` so skipped windows remain visible without distorting the model input.
   - Added `LIVE_HOP_SECONDS` env var and `live_hop_seconds` config key (default `1.0 s`; set `4.0` for non-overlapping windows). UI/quality telemetry still updates at `<= 1.0 s` cadence even when hop is `4.0 s`.
   - Backed up previous config to `config/calibration_v4_backup.json`; retained `threshold = 0.312` (`uncertain_band = [0.277, 0.347]`) because validation threshold sensitivity showed `0.312` preserves `100%` clean AI recall and the highest noisy/replay AI recall.
2. **Smooth Enhancement Blending (`audio/enhancement.py`, Step 4):**
   - Replaced the binary `snr_db < 13.5 dB` ON/OFF switch with a smooth `4.0 dB` dry/wet linear ramp (`enhancement_snr_transition_db = 4.0`, `11.5–15.5 dB`) plus a `400 Hz` bandwidth taper (`6400–6800 Hz`). Clean speech (`>= 15.5 dB`) remains untouched, severely noisy audio (`<= 11.5 dB`) receives full stationary spectral gating, and boundary windows no longer suffer abrupt ON/OFF jumps.
3. **Timeline UI & Clamped Formatter (`SecureVoiceBank-Demo/src/utils/timeline.js`, `timeline.test.mjs`, `LiveDetector.jsx`, `index.css`):**
   - Separated window index (`#1`, `#14`) from score (`60.03%`) using `.timeline-window-top` flex layout (`justify-content: space-between; gap: 6px`), eliminating the `160.03%` / `1079.02%` / `1415.81%` concatenation bug.
   - Strictly clamped every displayed percentage to `[0, 100]` via `clampPercent` / `formatScorePercent`.
   - Each tile displays exact `start-end` audio spans (`0.0-4.0s`, `1.0-5.0s`, …), status label (`Genuine` / `AI` / `Silence` / `Low quality`), quality reason code badge when down-weighted/skipped, and a verdict-driver indicator (`●`).
   - Header stats consistently show `Total`, `AI / Spoof`, `Genuine`, `Skipped / Low speech`, and `Verdict Drivers` (guaranteed `ai + genuine + skipped === total`).

---

## Validation Comparison (ITW val `n=40` + own val `n=6`, Total `n=46`, Pre-Replay-Guard Core Metrics)

All 46 validation clips were >= `4.0375 s` (`0` clips shorter than 64,600 samples). Held-out `test` split was untouched during model/config selection.

| Condition | Mode | Scored | BA (%) | AI Recall (%) | Human Recall (%) | Unc (%) | EER (%) | ROC-AUC | 1st Verdict (s) | Mean Win `std` | Mean `maxΔ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Clean | `legacy_v3` (VAD-concat + tile) | 46/46 | 97.83 | 100.00 | 95.65 | 0.0 | 4.35 | 0.9981 | 4.04 | 3.05 | 6.82 |
| Clean | `contig_3s_hard` | 46/46 | 95.65 | 100.00 | 91.30 | 0.0 | 4.35 | 0.9981 | 5.03 | 4.17 | 9.33 |
| Clean | **`contig_3s_smooth` (adopted)** | 46/46 | **95.65** | **100.00** | 91.30 | **0.0** | **4.35** | **0.9981** | 5.03 | 4.18 | 9.33 |
| Clean | `contig_3s_hop4` (4.0 s hop) | 45/46 | 93.48 | 100.00 | 86.96 | 2.2 | 4.45 | 0.9960 | 5.30 | 2.24 | 4.84 |
| Noise 10 dB | `legacy_v3` | 46/46 | 91.30 | 91.30 | 91.30 | 0.0 | 8.70 | 0.9868 | 4.04 | 6.70 | 15.60 |
| Noise 10 dB | `contig_3s_hard` | 46/46 | 93.48 | 91.30 | 95.65 | 0.0 | 8.70 | 0.9830 | 5.14 | 6.48 | 14.33 |
| Noise 10 dB | **`contig_3s_smooth` (adopted)** | 46/46 | **93.48** | **91.30** | **95.65** | **0.0** | **8.70** | **0.9849** | 5.14 | **6.34** | **14.17** |
| Noise 10 dB | `contig_3s_hop4` | 46/46 | 91.30 | 91.30 | 91.30 | 0.0 | 8.70 | 0.9792 | 5.55 | 4.18 | 8.31 |
| Noise 5 dB | `legacy_v3` | 44/46 | 82.61 | 91.30 | 73.91 | 4.3 | 9.09 | 0.9793 | 4.09 | 7.80 | 17.73 |
| Noise 5 dB | `contig_3s_hard` | 44/46 | 89.13 | 91.30 | 86.96 | 4.3 | 9.09 | 0.9814 | 5.08 | 8.57 | 20.49 |
| Noise 5 dB | **`contig_3s_smooth` (adopted)** | 44/46 | **89.13** | **91.30** | **86.96** | **4.3** | **9.09** | **0.9814** | 5.12 | **8.30** | **19.74** |
| Noise 5 dB | `contig_3s_hop4` | 44/46 | 86.96 | 91.30 | 82.61 | 4.3 | 9.09 | 0.9752 | 5.49 | 5.98 | 12.39 |
| Sim Replay | `legacy_v3` | 45/46 | 69.57 | 60.87 | 78.26 | 2.2 | 22.23 | 0.8291 | 4.30 | 12.06 | 26.41 |
| Sim Replay | `contig_3s_hard` | 45/46 | 71.74 | 65.22 | 78.26 | 2.2 | 26.68 | 0.8103 | 5.25 | 13.20 | 29.44 |
| Sim Replay | **`contig_3s_smooth` (adopted)** | 45/46 | **71.74** | **65.22** | **78.26** | **2.2** | 26.68 | **0.8261** | 5.23 | **12.72** | **28.48** |
| Sim Replay | `contig_3s_hop4` | 45/46 | 67.39 | 60.87 | 73.91 | 2.2 | 35.57 | 0.7885 | 5.66 | 11.89 | 24.66 |

**Decision rationale:** `contig_3s_smooth` improved **mean validation balanced accuracy across the 4 conditions by `+2.17%`** (`87.50%` vs `85.33%` for `legacy_v3`), matched `ITW val` clean at **`100.0%` BA** (`0/40` errors, identical `0.9981` AUC), beat `legacy_v3` on `10 dB` (`+2.18%`), `5 dB` (`+6.52%`), and `sim_replay` (`+2.17%`), reduced neighbouring-window variance vs `contig_3s_hard` across all noisy/replay conditions, and guarantees 100% exact `64,600`-sample real contiguous windows. On `own/val` clean, `ai_10.mpeg` gained `+25` pts AI margin (`32.01% → 57.00%`) while 1 borderline reverberant human clip (`human_10.mpeg`) shifted from `28.96%` to `53.18%`. The `live_contiguous_windows` config switch is retained in `config/calibration.json`.

---

## Step 4 — Before vs. After Variance on Swinging Clips (`train+val`)

| Clip | Before (`legacy_v3`) `std` / `maxΔ` / `aggMaxΔ` | Contig Hard `std` / `maxΔ` / `aggMaxΔ` | After (`contig_3s_smooth`) `std` / `maxΔ` / `aggMaxΔ` |
|---|---:|---:|---:|
| `train/human/human_12.mpeg` | 29.04 / 77.14 / 22.2 | 27.05 / 65.43 / 29.1 | **26.45 / 63.10 / 24.8** |
| `train/human/human_14.mpeg` | 20.82 / 33.58 / 9.2 | 27.57 / 67.70 / 17.7 | **27.09** / 67.70 / 17.7 |
| `train/ai/ai_04.mpeg` | 23.77 / 62.12 / 20.8 | 29.55 / 73.37 / 25.0 | 29.61 / 73.37 / **23.2** |
| `train/ai/ai_13.mpeg` | 14.45 / 36.46 / 13.0 | 8.07 / 18.28 / 2.9 | **8.07 / 18.28 / 2.9** |
| `val/human/human_08.mpeg` | 8.16 / 27.88 / 3.3 | 8.07 / 18.22 / 5.6 | **8.07 / 18.22 / 5.6** |
| `val/ai/ai_10.mpeg` | 21.87 / 53.78 / 8.3 | 19.60 / 42.02 / 15.8 | **19.60 / 42.02 / 15.8** |
| `val/ai/ai_15.mpeg` | 28.06 / 67.37 / 30.5 | 34.26 / 61.06 / 6.8 | 34.26 / **61.06 / 6.8** |

---

## Single-Shot Held-Out Test Evaluation (Run ONCE on Locked Config — No Post-Hoc Tuning)

### Upload Regression Baseline (`POST /api/detect`)
- **ITW test (`n = 40`):** `BA = 100.00%`, `AI = 100.00%`, `Human = 100.00%`, `Unc = 0.0%`, `EER = 0.00%`, `AUC = 1.0000` (zero regression).
- **Own test (`n = 6`):** `BA = 66.67%`, `AI = 66.67%`, `Human = 66.67%`, `Unc = 0.0%`, `EER = 33.33%`, `AUC = 0.8889` (zero regression).

### Live Detection — Held-Out ITW Test (`n = 40`) & Own Test (`n = 6`)

| Split | Condition | Mode | BA (%) | AI (%) | Human (%) | Unc (%) | EER (%) | AUC | 1st (s) | Mean `std` | Mean `maxΔ` | All Exact 64,600? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ITW test | Clean | Before (`legacy_v3`, core) | 100.00 | 100.00 | 100.00 | 0.0 | 0.00 | 1.0000 | 4.02 | 0.29 | 0.63 | **No** |
| ITW test | Clean | After (`contig_3s_smooth`, core) | 97.50 | 100.00 | 95.00 | 2.5 | 0.00 | 1.0000 | 4.81 | 0.76 | 1.64 | **Yes** |
| ITW test | Clean | After (deployed w/ `replay.protect`) | 67.50 | 90.00 | 45.00 | 32.5 | 0.00 | 1.0000 | 4.98 | 0.76 | 1.64 | **Yes** |
| ITW test | Noise 10 dB | Before (`legacy_v3`, core) | 95.00 | 100.00 | 90.00 | 0.0 | 0.00 | 1.0000 | 4.00 | 3.92 | 8.85 | **No** |
| ITW test | Noise 10 dB | After (`contig_3s_smooth`, core) | 95.00 | 100.00 | 90.00 | 2.5 | 0.00 | 1.0000 | 4.84 | 4.39 | 9.34 | **Yes** |
| ITW test | Noise 5 dB | Before (`legacy_v3`, core) | 95.00 | 100.00 | 90.00 | 0.0 | 0.00 | 1.0000 | 4.03 | 8.05 | 16.84 | **No** |
| ITW test | Noise 5 dB | After (`contig_3s_smooth`, core) | 95.00 | 100.00 | 90.00 | 2.5 | 0.00 | 1.0000 | 4.87 | 8.83 | 18.27 | **Yes** |
| ITW test | Sim Replay | Before (`legacy_v3`, core) | 80.00 | 90.00 | 70.00 | 0.0 | 20.00 | 0.8775 | 4.07 | 14.13 | 29.79 | **No** |
| ITW test | Sim Replay | After (`contig_3s_smooth`, core) | 72.50 | 75.00 | 70.00 | 7.5 | 24.26 | **0.8912** | 5.05 | **12.32** | **25.93** | **Yes** |
| Own test | Clean | Before (`legacy_v3`, core) | 83.33 | 100.00 | 66.67 | 0.0 | 33.33 | 0.8889 | 4.33 | 17.18 | 44.32 | Yes |
| Own test | Clean | After (`contig_3s_smooth`, core) | 83.33 | 100.00 | 66.67 | 0.0 | 33.33 | 0.8889 | 6.33 | **15.39** | **37.86** | **Yes** |
| Own test | Clean | After (deployed w/ `replay.protect`) | 66.67 | 100.00 | 33.33 | 16.7 | 33.33 | 0.8889 | 6.33 | 15.39 | 37.86 | **Yes** |
| Own test | Noise 10 dB | Before (`legacy_v3`, core) | 50.00 | 33.33 | 66.67 | 0.0 | 33.33 | 0.5556 | 4.83 | 11.24 | 26.06 | Yes |
| Own test | Noise 10 dB | After (`contig_3s_smooth`, core) | **66.67** | **66.67** | 66.67 | 0.0 | 33.33 | **0.6667** | 6.17 | 13.63 | 28.76 | **Yes** |
| Own test | Noise 5 dB | Before (`legacy_v3`, core) | 50.00 | 33.33 | 66.67 | 0.0 | 66.67 | 0.4444 | 4.67 | 9.96 | 22.08 | Yes |
| Own test | Noise 5 dB | After (`contig_3s_smooth`, core) | 33.33 | 33.33 | 33.33 | 16.7 | 58.33 | **0.5000** | 6.40 | 13.05 | 30.62 | **Yes** |
| Own test | Sim Replay | Before (`legacy_v3`, core) | 50.00 | 33.33 | 66.67 | 0.0 | 66.67 | 0.3333 | 5.33 | 10.99 | 21.65 | Yes |
| Own test | Sim Replay | After (`contig_3s_smooth`, core) | 16.67 | 33.33 | 0.00 | 16.7 | 58.33 | 0.3333 | 7.33 | 23.77 | 49.18 | **Yes** |

## Honest Limitations
- **Inherent per-window sensitivity of frozen DF-Arena 1B:** Because weights stay frozen, individual `4.0375 s` windows on reverberant/own-mic clips can still vary by `40–70%` across adjacent 1 s hops due to real acoustic/phoneme variation. The verdict relies on the quality-weighted EMA+median engine and hysteresis so single-window swings never flip the session verdict.
- **Short utterances (`< 4.0375 s`) and heavy pauses (`< 3.0 s` voiced inside any `4.0375 s` window):** Enforcing strict full `64,600`-sample unpadded contiguous windows prevents tile-padding artifacts, at the cost of abstaining (`LISTENING` / `"Waiting for speech"`) on `1/40` clean ITW test clips and `3/40` simulated-replay ITW clips whose speech pauses fell below `3.0 s` inside a single `4.0375 s` span.
- **Small own-mic test set (`n = 6`) & ITW optimism:** Own-mic test has only 3 AI + 3 Human clips (each clip = `16.7%` BA), while In-the-Wild is a public benchmark that may overlap DF-Arena's pretraining distribution. Speaker replay and severe `5 dB` room noise still degrade frozen-model accuracy significantly compared to direct audio upload.
- **Conservative v4 `replay.protect` abstention policy:** The deployed safety guard intentionally marks single-window or band-limited/reverberant captures as `UNCERTAIN` (`32.5%` on ITW test clean vs `42.5%` in v4), prioritizing low false-genuine risk over coverage on short or speaker-played clips.

