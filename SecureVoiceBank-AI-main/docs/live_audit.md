# SecureVoiceBank-AI Live Microphone & Audio Pipeline Audit Report

**Date:** 2026-12-20  
**Scope:** End-to-end Step 1 audit of live microphone detection (`F2`), upload detection (`F1`), and audio format handling (`.wav` + `.mp3`/`.mpeg`) on unmodified commit `28bd6c9` using the project's `SecureVoiceBank-Backend/data/` splits (`train` 9+9, `val` 3+3; `test` 3+3 inspected for metadata/leakage **only**—zero model inference on `data/test`).  
**Test Environment:** Windows 11, Python `3.11` (`E:\SecureVoiceBank-runtime\venv\Scripts\python.exe`), PyTorch `2.11.0+cu128`, Transformers `5.17.0`, PyAV `18.1.1` (FFmpeg `libavcodec 62.28`, `libswresample 6.3`), NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM), DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`, snapshot `fb6ce85de12c2c5a509d89114adaf827dd75f49f`, weights frozen).

---

## 1. Executive Summary

Auditing the unmodified app (`http://127.0.0.1:8000`) against all 24 `data/train` + `data/val` recordings (plus controlled ablations on clean LibriSpeech/WaveFake audio) exposed **20 concrete defects** explaining why live microphone detection is unstable, wrong, or fails outright:

1. **27 of 30 `data/` files (`.mpeg` and `.mp3`) crash with HTTP 400 on unmodified `POST /api/detect` (`AUD-18`, CRITICAL):** `api/detection.py:27–37` only tries `soundfile` for `.wav` and falls back to external `ffmpeg` CLI (`audio/preprocessing.py:20`), which is **not installed on `PATH`** (`shutil.which("ffmpeg") == None`). Additionally, `AudioAnalyzer.jsx:135–146` rejects `.mpeg` files in the frontend picker, and `soundfile`/`libmpg123` crashes with `LibsndfileError` on `train/human/human_12.mpeg`. Meanwhile, `PyAV` (`av 18.1.1`, bundling FFmpeg `libavcodec`/`libswresample` + `libmp3lame`) is already installed in the backend venv and decodes all 30 files reliably when packet-level MP3 resync is used.
2. **Severe Upload vs. Live score divergence (up to `25.13` pts on `data/train+val`, `30.23` pts on external audio), verdict mismatches, and heavy flickering (`AUD-01`, `AUD-02`, `AUD-03`, CRITICAL):**
   - On identical 48 kHz audio across the 24 `train` + `val` files:
     - **Upload baseline (`0.45` threshold):** `20/24` correct (`83.3%`: `11/12` AI, `9/12` Human).
     - **Unmodified Live path (`0.45` threshold):** **`19/24` correct (`79.2%`: `12/12` AI, only `7/12 = 58.3%` Human recall!)**
     - **3 direct Upload-vs-Live verdict mismatches:** `human_05.mpeg` (`UP=GENUINE 29.48%` vs `LIVE=AI 50.12%`, `Δ=+20.64%`), `human_12.mpeg` (`UP=GENUINE 43.18%` vs `LIVE=AI 62.13%`, `Δ=+18.95%`), `ai_10.mpeg` (`UP=GENUINE 34.13%` vs `LIVE=AI 45.46%`, `Δ=+11.33%`).
     - **12 of 24 files (`50%`) flicker verdicts mid-stream** (up to **6 flips** in 10 windows on `val/ai/ai_09.mp3`: `[89.2, 99.8, 91.1, 32.8, 94.8, 98.2, 24.7, 76.3, 22.6, 97.4]`).
3. **Zero-padding injects `76.6%`-spoof digital silence into every live window (`AUD-01`, CRITICAL):** DF-Arena 1B expects repeat/tile padding (`np.tile` in `feature_extraction_antispoofing.py:31–36`), but `models/detector.py:162,194` zero-pads `< 64,600`-sample windows. Pure digital zeros score **`p_spoof = 0.7660`** (`logits = [+0.6905, -0.4953]`). Because `pcm-recorder-worklet.js:83` cuts stateless `4.000 s` (`64,000 < 64,600`) chunks *before* VAD, every live window is zero-padded (and upload's short final tail spikes e.g. `human_01.mpeg` W4 to `73.15%`, `human_05.mpeg` W4 to `67.30%`, `human_libri_4` W3 to `67.48%`).
4. **Stereo inter-channel phase delay (`-25` to `+2` samples at 48 kHz) & downmix clipping (`AUD-07`, `AUD-19`, HIGH):** All 26 `.mpeg` recordings are `48 kHz, 2ch, 320 kbps` MP3 with dual-mic time delays (`0.1–0.5 ms`, e.g., `human_12.mpeg` lag-0 `L–R corr = -0.424` vs lag `-11` `corr = +0.733`). Naive `(L+R)/2` causes comb-filtering (dropping `val/ai/ai_10.mpeg` from `L=58.2%` to `(L+R)/2=24.7%`), `pcm-recorder-worklet.js:50` drops channels `1..N`, and FFmpeg `libswresample` default mono downmix applies `0.7071*(L+R)` (`+3 dB` boost), pushing peaks to **`1.26`** (causing hard clipping on PCM16 export).
5. **Format bias in `data/` (`AUD-20`, HIGH):** **100% of `.wav` files are AI (`3/15`) and 100% of Human files (`15/15`) are `.mpeg`.** Calibration must therefore transcode across `.wav` and `.mp3` (`128 kbps` and `64 kbps`) so thresholds cannot overfit file format, and calibrate on realistic live-mic acoustics (reverb + room noise + speaker coloration).

---

## 2. Repository Map & End-to-End Live-Mic Flow

| Stage | Upload Path (`POST /api/detect`) | Live-Mic Path (`LiveDetector.jsx` → `POST /api/live-detect`) | Root Mismatch |
|---|---|---|---|
| **Capture / Input** | File upload (`.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`; **`.mpeg` blocked in UI**) | `getUserMedia` (`microphone.js`) → `AudioContext` (`48/44.1 kHz`) → `pcm-recorder-worklet.js` (`input[0]` only) | Live drops ch `1..N`; `OverconstrainedError` fallback silently re-enables EC/NS/AGC (`microphone.js:30`) |
| **Transport** | Single HTTP multipart upload (`api/detection.py`) | Stateless HTTP multipart `POST /api/live-detect` every `4.000 s` after Float32→Int16 truncation WAV encoding (`LiveDetector.jsx:163–233`) | Not lossless/continuous; Int16 truncation; no WS ring buffer; no fetch timeout |
| **Buffering** | Whole file in memory | Worklet accumulates non-overlapping `sampleRate * 4` (`64,000` @ 16k), unbounded JS queue, zero server buffer; `<4 s` tail discarded on Stop (`"reset"`) | Mid-phoneme cuts; zero overlap; tail lost; leading-silence offset swings scores `2.46%→25.35%` |
| **Decoding & Resampling** | Disk temp file; `.wav`→`soundfile`+`resample_poly`, non-`.wav`→`ffmpeg` CLI (**fails HTTP 400**); no MP3 delay trim | Disk temp file every 4 s; `soundfile` + **per-chunk** `resample_poly` | Two decoders/resamplers; per-chunk boundary error **`4,645×`** higher (`0.06503` vs `0.000014`); raw live audio hits disk |
| **Conditioning** | `np.mean` mono, no DC removal, no normalization | `input[0]` mono, no DC removal, no normalization | DC offset `+0.20` flips humans to `81.8%–97.2%` AI; quiet `-45 dBFS` drops AI `-38.0` pts |
| **VAD & Windowing** | Silero VAD on full file → concat speech → `≥1.0 s` → non-overlapping `64,600` (`4.0375 s`), zero-pad tail | Silero VAD per isolated `4.000 s` chunk → `≥1.0 s` → **every chunk `< 64,600` zero-padded** | Zero-padding injects `76.6%`-spoof silence; brief pauses wipe live UI to `SILENCE` |
| **Model & Scoring** | DF-Arena 1B (`cuda:0`, FP32, `4.88 GB` VRAM, `eval()` PASS, `inference_mode` PASS), mean window score, fixed `0.45` | Same DF-Arena 1B on 1 chunk, fixed `0.45`, no smoothing/hysteresis | Uncalibrated threshold; no GPU→CPU OOM fallback |
| **Decision & UI** | Final recording card (`AudioAnalyzer.jsx`) | Blanks card (`setDetectionResult(null)`) during POST and silence; renders single-window `maximum_ai_probability`; timestamps shifted `+4 s` | Severe flickering (`12/24` files flip mid-stream); guesses after `1 s` speech |

---

## 3. Dataset, Format Bias, Decoder & Leakage Audit (`SecureVoiceBank-Backend/data/`)

### 3.1 Split Counts & Format Distribution (Format Bias Check)

| Split | Class | Total | `.wav` | `.mp3` | `.mpeg` (MP3 48 kHz 2ch 320 kbps) |
|---|---|---:|---:|---:|---:|
| `train` | `ai` | 9 | **2** (`ai_01`, `ai_02`) | 0 | 7 (`ai_03`–`ai_06`, `ai_11`–`ai_13`) |
| `train` | `human` | 9 | **0** | 0 | **9** (`human_01`–`human_06`, `human_12`–`human_14`) |
| `val` | `ai` | 3 | 0 | **1** (`ai_09`, 24 kHz 1ch 48 kbps) | 2 (`ai_10`, `ai_15`) |
| `val` | `human` | 3 | **0** | 0 | **3** (`human_08`, `human_10`, `human_11`) |
| `test` *(metadata only)* | `ai` | 3 | **1** (`ai_08`, 22.05 kHz 1ch) | 0 | 2 (`ai_07`, `ai_14`) |
| `test` *(metadata only)* | `human` | 3 | **0** | 0 | **3** (`human_07`, `human_09`, `human_15`) |
| **Total** | **15 AI / 15 Human** | **30** | **3 AI / 0 Human** | **1 AI / 0 Human** | **11 AI / 15 Human** |

- **Format Bias Flag:** **100% of `.wav` (`3/3`) and `.mp3` (`1/1`) files belong to the `ai` class**, whereas **100% of `human` files (`15/15`) are `.mpeg`**. Calibration (`scripts/calibrate.py`) **must** transcode every `train`+`val` file to both WAV and MP3 (`128 kbps` and `64 kbps`) in a temporary cache directory and verify format-invariant scores.
- **Leakage Check across all 30 files:**
  - Exact MD5 duplicates: **`0`** (`{}`).
  - Cross-split spectral/duration near-duplicates (`cosine > 0.99` and `|Δdur| < 0.5 s`): **`0`** (`[]`).
  - *Caveat:* Without explicit speaker IDs in filenames, speaker overlap across splits cannot be ruled out purely by file hash; `test` has only `3 AI + 3 Human = 6` files, which is statistically weak (`±16.7%` per single file).

### 3.2 Decoder Consistency & MP3/MPEG Specifics

| File | Container / Codec | Header Dur | PyAV (FFmpeg) Samples (lead/trail zeros, bad pkts) | `soundfile` (`libmpg123`) | Alignment (`r`, lag) |
|---|---|---:|---|---|---|
| `train/ai/ai_01.wav` | WAV `pcm_s16le` 48 kHz 1ch | `47.420 s` | `2,276,160` (`47.420 s`; lz=693, tz=46; bad=0) | `2,276,160` (diff `0`) | `r=1.00000`, lag `0` |
| `train/ai/ai_03.mpeg` | MP3 `mp3float` 48 kHz 2ch 320k | `14.095 s` | `673,920` (`14.040 s`; **lz=9,600 = 200 ms**, tz=0; bad=2) | `675,072` (diff `-1152`, 2 resync warnings) | `r=1.00000`, lag `0` |
| `train/human/human_01.mpeg` | MP3 `mp3float` 48 kHz 2ch 320k | `13.554 s` | `649,728` (`13.536 s`; **lz=9,599 = 200 ms**, tz=0; bad=1) | `649,728` (diff `0`, 1 resync warning) | `r=1.00000`, lag `0` |
| `train/human/human_12.mpeg` | MP3 `mp3float` 48 kHz 2ch 320k | `14.286 s` | `684,288` (`14.256 s`; bad=1) | **CRASH: `LibsndfileError` (resync failed)** | N/A |
| `val/ai/ai_09.mp3` | MP3 `mp3float` 24 kHz 1ch 48k | `236.160 s` | `5,667,840` (`236.160 s`; lz=879, tz=5; bad=0) | `5,667,840` (diff `0`) | `r=1.00000`, lag `0` |

- **Raw `POST /api/detect` test on unmodified backend:** `ai_01.wav` → HTTP `200`, while `ai_03.mpeg`, `human_01.mpeg`, and `ai_09.mp3` all failed with **HTTP `400`** (`Could not decode audio file...`).
- **WAV vs. MP3 (`128 kbps` / `64 kbps`) Compression Check (clean PyAV decode on unmodified backend):**
  - `ai_01.wav`: WAV `98.96%` → MP3-128 `99.10%` (`+0.14%`) → MP3-64 `99.08%` (`+0.12%`).
  - `ai_02.wav`: WAV `93.97%` → MP3-128 `93.54%` (`-0.43%`) → MP3-64 `94.04%` (`+0.07%`).
  - `human_02.mpeg`: WAV `14.16%` → MP3-128 `14.78%` (`+0.62%`) → MP3-64 `14.78%` (`+0.62%`).
  - `human_04.mpeg`: WAV `10.60%` → MP3-128 `10.60%` (`+0.00%`) → MP3-64 `11.51%` (`+0.91%`).
  - `human_06.mpeg`: WAV `4.83%` → MP3-128 `4.50%` (`-0.33%`) → MP3-64 `4.56%` (`-0.27%`).
  - `human_01.mpeg`: WAV `27.78%` → MP3-128 `22.09%` (`-5.69%`) → MP3-64 `20.22%` (`-7.56%`) — shift caused by untrimmed MP3 encoder delay changing the zero-padded tail window (`73.15%`)!

---

## 4. Empirical Upload vs. Live Comparison on All 24 `data/train` + `data/val` Files

Each file was decoded once to 48 kHz mono WAV and sent identically to unmodified `POST /api/detect` (Upload) and browser-exact `4.000 s` non-overlapping `POST /api/live-detect` (Live). (`data/test` was **not** run.)

| File | True | Upload (`/api/detect`) | Live (`/api/live-detect`) | Δ (Live−Up) | Live Flips | Live Window Scores (%) |
|---|---|---|---:|---:|---:|---|
| `train/ai/ai_01.wav` *(first 40s)* | AI | `AI` (`98.72%`) | `AI` (`99.38%`) | `+0.66%` | 0 | `[99.8, 98.6, 99.9, 97.2, 99.9, ...]` |
| `train/ai/ai_02.wav` *(first 40s)* | AI | `AI` (`94.39%`) | `AI` (`97.66%`) | `+3.27%` | 0 | `[99.5, 93.2, 98.9, 99.6, 97.2, ...]` |
| `train/ai/ai_03.mpeg` | AI | `AI` (`60.96%`) | `AI` (`49.54%`) | **`-11.42%`** | **1** | `[22.31, 43.93, 82.38]` |
| `train/ai/ai_04.mpeg` | AI | `AI` (`48.60%`) | `AI` (`65.79%`) | **`+17.19%`** | **1** | `[95.72, 81.27, 20.37]` |
| `train/ai/ai_05.mpeg` | AI | `AI` (`68.96%`) | `AI` (`50.62%`) | **`-18.34%`** | **2** | `[88.92, 14.73, 48.20]` |
| `train/ai/ai_06.mpeg` | AI | `AI` (`60.46%`) | `AI` (`60.82%`) | `+0.36%` | 0 | `[52.36, 47.14, 82.95]` |
| `train/ai/ai_11.mpeg` | AI | `AI` (`53.91%`) | `AI` (`62.21%`) | `+8.30%` | 0 | `[53.34, 67.11, 66.18]` |
| `train/ai/ai_12.mpeg` | AI | `AI` (`72.75%`) | `AI` (`81.33%`) | `+8.58%` | 0 | `[93.87, 97.20, 52.92]` |
| `train/ai/ai_13.mpeg` | AI | `AI` (`76.06%`) | `AI` (`87.06%`) | `+11.00%` | 0 | `[62.97, 99.30, 98.92]` |
| `train/human/human_01.mpeg` | HUMAN | `GENUINE` (`22.64%`) | `GENUINE` (`32.19%`) | `+9.55%` | **1** | `[61.03, 32.65, 2.90]` |
| `train/human/human_02.mpeg` | HUMAN | `GENUINE` (`17.39%`) | `GENUINE` (`3.16%`) | **`-14.23%`** | 0 | `[5.82, 1.67, 2.00]` |
| `train/human/human_03.mpeg` | HUMAN | `GENUINE` (`20.11%`) | `GENUINE` (`20.84%`) | `+0.73%` | 0 | `[36.01, 5.68]` |
| `train/human/human_04.mpeg` | HUMAN | `GENUINE` (`12.54%`) | `GENUINE` (`13.21%`) | `+0.67%` | 0 | `[35.32, 2.25, 2.07]` |
| **`train/human/human_05.mpeg`** | HUMAN | **`GENUINE` (`29.48%`)** | **`AI` (`50.12%`, WRONG)** | **`+20.64%`** | **1** | `[76.23, 61.49, 12.64]` |
| `train/human/human_06.mpeg` | HUMAN | `GENUINE` (`5.82%`) | `GENUINE` (`11.93%`) | `+6.11%` | 0 | `[19.50, 9.60, 6.70]` |
| **`train/human/human_12.mpeg`** | HUMAN | **`GENUINE` (`43.18%`)** | **`AI` (`62.13%`, WRONG)** | **`+18.95%`** | **1** | `[73.95, 85.69, 26.75]` |
| `train/human/human_13.mpeg` | HUMAN | `GENUINE` (`26.99%`) | `GENUINE` (`22.02%`) | `-4.97%` | 0 | `[33.91, 6.62, 25.53]` |
| **`train/human/human_14.mpeg`** | HUMAN | **`AI` (`48.85%`, WRONG)** | **`AI` (`73.98%`, WRONG)** | **`+25.13%`** | 0 | `[93.04, 54.02, 74.88]` |
| `val/ai/ai_09.mp3` *(first 40s)* | AI | `AI` (`56.29%`) | `AI` (`72.69%`) | **`+16.40%`** | **6** | `[89.2, 99.8, 91.1, 32.8, 94.8, 98.2, 24.7, 76.3, 22.6, 97.4]` |
| **`val/ai/ai_10.mpeg`** | AI | **`GENUINE` (`34.13%`, WRONG)** | `AI` (`45.46%`) | **`+11.33%`** | **1** | `[32.43, 21.25, 82.71]` |
| `val/ai/ai_15.mpeg` | AI | `AI` (`70.64%`) | `AI` (`69.08%`) | `-1.56%` | **1** | `[86.19, 51.97, SILENCE]` |
| `val/human/human_08.mpeg` | HUMAN | `GENUINE` (`12.86%`) | `GENUINE` (`17.07%`) | `+4.21%` | 0 | `[12.28, 31.37, 7.56]` |
| **`val/human/human_10.mpeg`** | HUMAN | **`AI` (`67.44%`, WRONG)** | **`AI` (`72.78%`, WRONG)** | `+5.34%` | **1** | `[92.20, 90.10, 36.05]` |
| **`val/human/human_11.mpeg`** | HUMAN | **`AI` (`62.62%`, WRONG)** | **`AI` (`65.88%`, WRONG)** | `+3.26%` | **1** | `[70.58, 95.16, 31.91]` |

### Key Acoustic Finding on Stereo `.mpeg` Files (Why `human_12`, `human_14`, `human_10`, `human_11`, `ai_10` Degrade)
Inspecting planar `L` and `R` channels directly via PyAV revealed two independent signal-processing issues in the `.mpeg` files:
1. **Inter-channel acoustic time delay (`-25` to `+2` samples at 48 kHz = up to `0.52 ms`):** Naive `(L+R)/2` comb-filters high frequencies (`human_12.mpeg` has lag-0 `corr = -0.424` vs lag `-11` `corr = +0.733`, causing `-6 dB` phase cancellation; `val/ai/ai_10.mpeg` scores **`L = 58.2%` (AI)** vs **`(L+R)/2 = 24.7%` (GENUINE)**; `train/ai/ai_03.mpeg` scores **`L = 81.2%`** vs **`(L+R)/2 = 55.2%`**).
2. **Severe low-frequency roll-off & room/phone coloration in `human_10`, `human_11`, `human_12`, `human_14`:** Clean humans in `data/` (`human_01/02/05/08`) have `65%–95%` spectral energy below `1 kHz`, whereas `human_10/11/12/14` have only `6%–25%` energy below `1 kHz` (heavily high-passed/reverberant microphone/speaker coloration), shifting raw DF-Arena probabilities upward into the `40%–70%` band—overlapping with replayed/reverberant AI (`45%–80%`). Note that **even on clean audio** without room degradation, zero-padding the final short tail (`human_01` W4 = `73.15%`, `human_05` W4 = `67.30%`) and `libswresample` `+3 dB` clipping (`peak = 1.26`) further inflated human scores by `+15–25` pts.

---

## 5. Model Setup & Controlled Failure-Class Verification

| Check | Measured Result | Verdict |
|---|---|---|
| Device, VRAM & Load | `cuda:0` (RTX 4050, `6,141 MiB`); loads in `7.85 s`, **`4,875.7 MB`** peak FP32 VRAM (`127–143 ms` / window) | PASS (needs GPU→CPU OOM fallback) |
| `eval()`, `BatchNorm`, `no_grad`, Determinism | `model.training = False`; `0` train submodules; all 5 BN layers in eval mode; `torch.inference_mode()` active; identical probe logits | **PASS** |
| Label/index order (`0=spoof`, `1=bonafide`) | Verified correct (`human_libri_1`: `1.17%`, `[-2.13, +2.31]`; `ai_01`: `98.7%`, `[+4.54, -3.52]`). Latent fallback inversion bug in `detector.py:119–121` | **PASS (fix fallback)** |
| Zero-pad vs. native tile-pad | Digital zeros score **`p_spoof = 0.7660`** (`[+0.69, -0.50]`). `1.2–2.0 s` human segments score `4.5×–16.5×` higher AI with zero-padding (`0.430` vs `0.096`) | **FAIL (`AUD-01`)** |
| Per-chunk resampling (`48/44.1→16 kHz`) | Boundary error **`0.06503`** vs interior **`0.000014`** (**`4,645×`** spike at every 4 s splice) | **FAIL (`AUD-05`)** |
| DC offset & low mic gain | `+0.20` DC flips humans from `1.2%–1.7%` to **`81.8%–97.2%` AI**; `-45 dBFS` drops AI by **`-38.0` pts** | **FAIL (`AUD-06`)** |
| Stereo handling & browser DSP | Worklet takes `input[0]` only (`-240 dBFS` on ch1-only stereo); `microphone.js:30` fallback re-enables EC/NS/AGC (simulated DSP inflates human `p_spoof` **`12×–19×`**) | **FAIL (`AUD-07`, `AUD-08`)** |

---

## 6. Complete Defect Register (`AUD-01` – `AUD-20`)

| ID | Sev | File | Line(s) | Symptom | Root Cause |
|---|---|---|---|---|---|
| **AUD-01** | **CRITICAL** | `SecureVoiceBank-Backend/models/detector.py` | 160–163, 192–196 | Short/chunked human windows spike to `48%–73%` AI (live & upload tails). | Zero-pads `< 64,600` samples (`np.zeros`) instead of DF-Arena's native `np.tile` padding; digital zeros score `0.7660` spoof. |
| **AUD-02** | **CRITICAL** | `SecureVoiceBank-Demo/src/pcm-recorder-worklet.js`; `SecureVoiceBank-Backend/api/live_detection.py` | worklet `83–101`; `live_detection.py:23–115` | Live diverges up to `25.13` pts on `data/` (`30.23` pts external); 3 verdict mismatches; leading silence shifts scores `2.46%→25.35%`; `<4 s` tail lost on Stop. | Stateless non-overlapping `4.000 s` (`64,000 < 64,600`) chunks cut mid-phoneme *before* VAD, zero server ring buffer, `"reset"` on Stop drops buffered tail. |
| **AUD-03** | **CRITICAL** | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx`; `SecureVoiceBank-Backend/api/live_detection.py` | `LiveDetector.jsx:389,456–506,1218,1239`; `live_detection.py:97` | `12/24` `train`+`val` files flip verdicts mid-stream (up to 6 flips); UI blanks on POST and pauses; guesses after `1.0 s` speech. | Single-window binary decision with no `≥3 s` voiced gate, no `4 s / 1 s` sliding overlap, no EMA/median smoothing, no hysteresis, no `UNCERTAIN` state; displays `maximum_ai_probability`. |
| **AUD-04** | **CRITICAL** | `SecureVoiceBank-Backend/models/detector.py`; `LiveDetector.jsx`; `Settings.jsx` | `detector.py:33,311`; `LiveDetector.jsx:667`; `Settings.jsx:169` | Only `58.3%` (`7/12`) live human recall on `train`+`val`; fails under room reverb & speaker playback. | Hardcoded uncalibrated `0.45` threshold duplicated in 3 places; never calibrated for live-mic acoustics / room reverb / speaker coloration. |
| **AUD-18** | **CRITICAL** | `SecureVoiceBank-Backend/api/detection.py`; `audio/preprocessing.py`; `SecureVoiceBank-Demo/src/components/AudioAnalyzer.jsx` | `detection.py:27–37`; `preprocessing.py:20–62`; `AudioAnalyzer.jsx:135–146` | **27/30 `data/` files (`.mpeg`, `.mp3`) fail with HTTP 400** on `POST /api/detect`; frontend picker blocks `.mpeg`; `soundfile` crashes on `human_12.mpeg`. | Non-WAV files shell out to external `ffmpeg` CLI (missing on PATH) instead of one unified in-process FFmpeg/PyAV decoder with MP3 resync and encoder-delay trimming. |
| **AUD-05** | **HIGH** | `SecureVoiceBank-Backend/utils/audio_utils.py`; `api/detection.py`; `api/live_detection.py` | `audio_utils.py:10–48`; `detection.py:27–37`; `live_detection.py:28–37` | `4,645×` boundary distortion (`0.06503` vs `0.000014`) at every 4 s live splice; upload WAV vs non-WAV use different decoders/resamplers. | `resample_poly` runs per chunk with zero-padded edges; upload and live duplicate preprocessing instead of sharing ONE unified preprocessing pipeline. |
| **AUD-06** | **HIGH** | `SecureVoiceBank-Backend/utils/audio_utils.py`; `models/detector.py` | `audio_utils.py:21–35`; `detector.py:224–235` | DC offset `+0.20` flips humans to `81.8%–97.2%` AI; `-45 dBFS` drops AI `-38.0` pts. | Missing DC offset removal and amplitude/RMS normalization before VAD and inference. |
| **AUD-07** | **HIGH** | `SecureVoiceBank-Demo/src/pcm-recorder-worklet.js`; `LiveDetector.jsx` | `worklet.js:50`; `LiveDetector.jsx:163–233` | Total signal loss on ch1-only stereo; Int16 truncation distortion over HTTP WAV. | Worklet reads `input[0]` only instead of mono downmix; asymmetric Int16 truncation (`0x8000`/`0x7fff`) instead of lossless continuous PCM transport. |
| **AUD-08** | **HIGH** | `SecureVoiceBank-Demo/src/utils/microphone.js` | `2–7, 25–33` | Browser EC/NS/AGC silently re-enabled on fallback, inflating human `p_spoof` `12×–19×`. | `OverconstrainedError` falls back to `{ audio: true }` (defaulting EC/NS/AGC to `true`) without checking `track.getSettings()`. |
| **AUD-09** | **HIGH** | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx` | `314–364, 370–517, 790–847` | Unbounded queue memory/lag; hung request deadlocks stream; no device-change/disconnect recovery; post-Stop race. | No queue cap, no timeout/reconnect/watchdog, no `track.onended`/`ondevicechange` handler, no session ID guard on Stop. |
| **AUD-10** | **HIGH** | `SecureVoiceBank-Backend/models/shared.py`; `models/detector.py` | `shared.py:5`; `detector.py:44–106` | Server crashes at import on load failure; `4.88 GB / 6.14 GB` VRAM leaves minimal headroom; no GPU→CPU fallback on OOM. | Import-time singleton without FastAPI lifespan, error handling, CPU warmup, or CUDA OOM fallback. |
| **AUD-11** | **HIGH** | `SecureVoiceBank-Backend/api/live_detection.py`; `api/detection.py` | `live_detection.py:137–186`; `detection.py:127–176` | Raw live mic voice written to disk temp files every 4 s; no rate limiting or stream limits. | `NamedTemporaryFile(delete=False)` per chunk instead of in-memory buffer; no abuse/rate protection. |
| **AUD-19** | **HIGH** | Stereo `.mpeg` decoding / downmix (`utils/audio_utils.py`, PyAV `libswresample`) | `audio_utils.py:25` | Inter-channel delay (`0.1–0.5 ms`) comb-filters `(L+R)/2` (`ai_10` drops `58.2%→24.7%`); default `libswresample` mono mix boosts peaks by `+3 dB` to `1.26` (clipping). | Naive channel sum without lag/phase check or safe peak headroom scaling. |
| **AUD-20** | **HIGH** | Dataset format distribution (`data/{train,val,test}`) | N/A | Calibration could learn `.wav` vs `.mpeg` format instead of AI vs human. | `3/3` `.wav` and `1/1` `.mp3` are `ai`; `15/15` `human` are `.mpeg`. Requires cross-format WAV/MP3 transcoding during calibration. |
| **AUD-12** | **MEDIUM** | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx` | `318–326` | Timeline window timestamps shifted `+4.0 s` forward. | Uses arrival `Date.now()` as `windowStart` instead of subtracting window duration. |
| **AUD-13** | **MEDIUM** | `SecureVoiceBank-Backend/models/detector.py` | `119–125` | Latent score inversion if `"all_scores"` omits `"spoof"`. | Fallback `result.get("score", 0.0)` returns winning-class confidence. |
| **AUD-14** | **MEDIUM** | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx` | `97–115, 250–276, 640–650` | Duplicate `MediaStreamAudioSourceNode`; nodes not disconnected on Stop; unweighted session average. | Created twice on same `AudioContext`; `1.01 s` fragment weighted equal to `4.00 s` window. |
| **AUD-15** | **MEDIUM** | `SecureVoiceBank-Backend/models/detector.py`; `api/*.py` | `detector.py:251–295` | No structured logs or opt-in debug audio dump of exact model input. | Unstructured `print()` only. |
| **AUD-16** | **MEDIUM** | `SecureVoiceBank-Demo/src/components/VoIPDetector.jsx` | `421–446, 672, 866` | VoIP remote voice detection inherits stateless 4 s chunking & single-window flicker. | Shares `/api/live-detect` + 4 s `float32ToWavBlob` pipeline. |
| **AUD-17** | **MEDIUM** | `SecureVoiceBank-Backend/tests/` & `tests/` | N/A | Zero unit/integration/stress tests for resampling, VAD, windowing, smoothing, hysteresis, or upload-vs-live parity. | Only Playwright UI scripts exist (and `tests/audio/` is absent). |

---

## 7. Audit Reproduction Commands

```powershell
# 1. Dataset metadata, decoder comparison (PyAV vs soundfile vs librosa), leakage check, and Upload vs Live on data/train + data/val
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u 'C:\Users\divya\.gemini\antigravity\brain\4eb59931-f414-4cc5-8686-cff3b3c96a6f\scratch\audit_user_dataset.py'

# 2. Stereo L/R phase-delay & comb-filtering check on .mpeg files
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u 'C:\Users\divya\.gemini\antigravity\brain\4eb59931-f414-4cc5-8686-cff3b3c96a6f\scratch\diagnose_mpeg_acoustics.py'

# 3. WAV vs MP3 (128 kbps / 64 kbps) compression robustness check
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u 'C:\Users\divya\.gemini\antigravity\brain\4eb59931-f414-4cc5-8686-cff3b3c96a6f\scratch\audit_format_and_windows.py'
```
