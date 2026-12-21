# SecureVoiceBank-AI

Real-time synthetic/cloned voice detection and live VoIP social-engineering defense platform.
(https://huggingface.co/datasets/mueller91/In-The-Wild)
## Verified Features
- **F1 — Audio File Upload Analysis (`POST /api/detect`)**: Supports WAV, MP3, MPEG, M4A, FLAC, OGG, AAC, and WebM (up to 20 MB) decoded in memory via unified PyAV/FFmpeg (`audio/loader.py`). Runs DC removal, single 16 kHz polyphase resample, Silero VAD, and frozen DF-Arena 1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) in overlapping `4.04 s` windows (`1.0 s` hop, no zero-padding) with calibrated EMA+median smoothing (`config/calibration.json`).
- **F2 — Live Microphone Analysis (`WS /ws/live-detect`, fallback `POST /api/live-detect`)**: Captures raw multi-channel downmixed Float32 PCM via `AudioWorklet` (with `echoCancellation/noiseSuppression/autoGainControl: false`), streams losslessly over WebSocket into a bounded thread-safe ring buffer, resamples once to `16 kHz`, and scores **only full contiguous `4.0375 s` (`64,600`-sample) windows** with zero padding, zero tiling, and zero VAD cut-and-concatenate splicing. Silero VAD gates each window (`>= 3.0 s` voiced speech required; low-speech windows are skipped as `"Waiting for speech"`), `"Collecting audio (x.x / 4.0 s)"` is shown until the first full window arrives, and verdicts follow the quality-weighted smoothed score (`EMA + median + hysteresis`).

## Live Window Size & Hop Configuration (`LIVE_HOP_SECONDS`)
Every model inference in live mode uses a full contiguous **`4.0375 s` (`64,600` samples @ `16 kHz`)** slice of real audio (`live_contiguous_windows: true` in `SecureVoiceBank-Backend/config/calibration.json`):
- **No partial windows, zero-padding, or tiling:** Until `4.0375 s` of real audio accumulate, the UI shows `Collecting audio (x.x / 4.0 s)` and never scores a padded preview.
- **Contiguous speech gating:** Silero VAD only checks whether each `4.0375 s` window contains at least `min_window_voiced_seconds` (`3.0 s` default) of voiced speech; it never splices non-contiguous speech chunks together for DF-Arena 1B. Windows below `3.0 s` voiced are skipped and shown as `Silence` (`Waiting for speech`).
- **Configurable hop (`LIVE_HOP_SECONDS` env var or `live_hop_seconds` in `config/calibration.json`, default `1.0 s`):**
  - **`1.0 s` hop (default, 75% overlap):** Updates the timeline and smoothed verdict every `1.0 s` (`0.0-4.0s`, `1.0-5.0s`, `2.0-6.0s`, …), yielding faster first-verdict convergence (`~5.0 s`) and higher validation accuracy on noisy/replay audio (`+2.2%` to `+4.4%` BA over `4.0 s` hop) because overlapping windows give the temporal median more samples.
  - **`4.0 s` hop (`$env:LIVE_HOP_SECONDS = '4.0'`, non-overlapping):** Produces independent non-overlapping windows (`0.0-4.0s`, `4.0-8.0s`, `8.0-12.0s`, …) with ~4× less GPU work and lower visual tile density, at the trade-off of updating only once every `4.0 s` and slightly slower convergence.
- **Full audit & validation evidence:** See `docs/window_audit.md`.
- **F3 — Browser WebRTC VoIP Monitoring + CallShield (`WS /ws/{room_id}`, `WS /ws/callshield`)**:
  - Two-way peer-to-peer WebRTC voice rooms with **Create Call**, **Copy Invite**, **Join Call**, and rejoin support.
  - Explicit **Privacy & Consent Notice** before any audio or transcript leaves the device.
  - Both participants monitor incoming remote audio with DF-Arena 1B and CallShield live transcription + scam-risk scoring.
  - Dev-only diagnostics panel (`import.meta.env.DEV`) displaying ICE/signaling states, remote track count, AudioContext state/sample rate, worklet non-silent RMS, produced/sent/answered/skipped windows, STT engine/reconnects, and AI provider latency/errors.

## Verified Architecture & Ports
- **Backend (FastAPI + Uvicorn):** `http://127.0.0.1:8000`
  - `GET /api/health`
  - `POST /api/detect`
  - `POST /api/live-detect`
  - `WS /ws/live-detect` *(registered before `/ws/{room_id}`)*
  - `WS /ws/callshield` *(registered before `/ws/{room_id}`)*
  - `WS /ws/{room_id}`
- **Frontend (React 19 + Vite):** `http://localhost:5173` (or `http://localhost:5175` if `5173` is occupied)
  - Vite proxies `/api` → `http://127.0.0.1:8000` and `/ws` → `ws://127.0.0.1:8000` (configured in `SecureVoiceBank-Demo/vite.config.js`).

## Microphone Setup Tips (For Best Live Detection Accuracy)
- **Select the cleanest microphone:** Open the **Microphone Setup & Room Noise Calibration** card on the Live Voice page, pick your best input device (an external USB or headset mic outperforms a built-in laptop array), and your choice is saved automatically.
- **Measure room noise first:** Click **Measure Room Noise (2s)** and stay silent for 2 seconds (`<= -48 dBFS` is ideal; `> -36 dBFS` indicates a noisy room).
- **Keep levels in the sweet spot (`-28` to `-10 dBFS`):** Sit `15–30 cm` from the mic and avoid triggering the red **CLIP!** alert. Severely clipped, silent, music/typing-only, or `< 0 dB` noisy windows are automatically gated out while holding `Listening...` with specific guidance.
- **Avoid speaker-to-mic feedback:** Wear headphones for human tests if audio is playing on the same machine. When testing speaker-played AI voices near the mic, keep speaker volume moderate so the mic does not clip or saturate room echo — note that small laptop/phone speakers still band-limit high frequencies and reduce accuracy relative to direct audio.
- **Keep browser DSP off:** A/B testing (`docs/mic_eval.md`) confirmed that Chrome's built-in `noiseSuppression`, `echoCancellation`, and `autoGainControl` collapse the AI-vs-Human score margin on noisy audio and can flip clean human speech to false AI. SecureVoiceBank keeps them disabled and applies an evidence-tested server-side stationary spectral gate only on full-band low-SNR (`< 13.5 dB`) windows.

## Live Detection Calibration, Evaluation & Tests (Windows PowerShell)
Audit and evaluation reports are documented in `docs/live_audit.md`, `docs/live_eval.md`, `docs/mic_audit.md`, `docs/mic_eval.md`, and `CHANGELOG.md`.

```powershell
# Set local offline HuggingFace cache for frozen DF-Arena 1B weights
$env:HF_HOME = 'E:\SecureVoiceBank-runtime\hf'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'

# 1. Calibrate thresholds on combined ITW + own-mic train/val
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u scripts/calibrate.py --calibrate-only

# 2. Run Step 4 enhancement A/B benchmark strictly on validation split
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u scripts/ab_test_enhancement.py

# 3. Evaluate held-out ITW test & own test ONCE using locked config/calibration.json (writes docs/mic_eval.md)
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -u scripts/eval_mic_test.py

# 4. Run 64,600-sample window integrity + capture-quality + pipeline unit tests + 12-minute stress test
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -m unittest tests/test_live_window_integrity.py tests/test_capture_quality_unit.py tests/test_live_pipeline_unit.py -v

# 5. Run real-model Upload vs. Live WebSocket parity, trace, and frontend timeline formatter tests
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -m unittest tests/test_live_integration_parity.py tests/test_mic_trace.py -v
node --test SecureVoiceBank-Demo/src/utils/timeline.test.mjs

# 5. Start backend and frontend locally on Windows
Set-Location SecureVoiceBank-Backend
& 'E:\SecureVoiceBank-runtime\venv\Scripts\python.exe' -m uvicorn main:app --host 127.0.0.1 --port 8000 --ws-max-size 1048576

# In a second terminal:
Set-Location SecureVoiceBank-Demo
$env:PATH = 'E:\SecureVoiceBank-runtime\node-v22.22.0-win-x64;' + $env:PATH
npm.cmd run dev -- --host 127.0.0.1 --port 5175
```

- **Opt-in Debug Audio Mode:** Set `$env:SVB_DEBUG_SAVE_AUDIO = 'true'` (default `false`) to save the exact conditioned 16 kHz audio passed to the model under `SecureVoiceBank-Backend/debug_audio/` (git-ignored). Raw user audio is never persisted on disk by default.

## Verified Environment (`miphi-AITPC-1`)
- **OS:** Ubuntu 22.04 LTS (`Linux 6.8.0-138-generic x86_64`)
- **GPU:** 2 × NVIDIA RTX 4000 Ada Generation (19.55 GB VRAM each); DF-Arena 1B runs on `cuda:0` (`torch 2.11.0+cu128`, CUDA `12.8`, ~4.54 GB peak VRAM).
- **Python / Node / FFmpeg:** Python `3.11.18`, Node `v22.23.5`, npm `10.9.9`, FFmpeg `9.1` (from conda env `/home/user3/miniconda3/envs/securevoicebank-gpu/bin`).
- **DF-Arena 1B Measured Latency (`cuda:0`):**
  - Warmup (cold first GPU pass): `395.69 ms` (executed automatically during server startup)
  - Steady-state per 4.04s window: `66.57 ms` mean (`63.81–67.47 ms`, RTF `0.0165×`)
  - 3-minute two-way VoIP call (180s): `44/44` windows answered per peer, `0` windows skipped.

## Configuration (`SecureVoiceBank-Backend/.env`)
Copy `SecureVoiceBank-Backend/.env.example` to `SecureVoiceBank-Backend/.env` and configure:
- `DEEPGRAM_API_KEY` — Deepgram Nova-3 live STT API key
- `SCAM_AI_PROVIDER` — `groq` (recommended) or `gemini`
- `GROQ_API_KEY` — Groq API key
- `GROQ_MODEL` — Served Groq model ID (e.g. `openai/gpt-oss-20b`)
- `GEMINI_API_KEY` / `GEMINI_MODEL` — Optional Gemini provider config
- `VOSK_MODEL_PATH` — Optional path to local Vosk model directory (defaults to `models_cache/vosk-model-small-en-us-0.15`)

*Never commit `.env` (git-ignored in `.gitignore`).*

## Fallback Order
1. **Speech-to-Text (STT):** Deepgram Nova-3 (`wss`, keepalive + automatic mid-call reconnect) → Local offline **Vosk** (`vosk-model-small-en-us-0.15`) with a visible degraded-mode banner in the UI.
2. **Scam-Risk Analysis:** Configured cloud LLM (`GROQ` or `GEMINI`, prompt-injection hardened) → Deterministic negation-aware **Local Security Rules** (`ai/local_rules.py`) with a visible provider-warning banner on key error, timeout, HTTP 429, or malformed JSON.

## Running Locally / Over SSH
```bash
# Start both backend (127.0.0.1:8000) and frontend (127.0.0.1:5173)
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh start

# Check status / health
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status

# Restart or stop cleanly
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh restart
/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh stop
```

To access from your local browser over SSH:
```bash
ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5
```
Then open `http://localhost:5173`.

## Running Automated Verification Suites
```bash
# Production build check
cd /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Demo && npm run build

# F1 (Upload API + Playwright UI), F2 (Live Mic Playwright), F3 (VoIP + CallShield Playwright)
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f1_upload.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f2_live.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_voip_core.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_fallbacks_drills.py
/home/user3/SecureVoiceBank-AI/.venv/bin/python /home/user3/SecureVoiceBank-AI/tests/test_f3_3min_call.py
```

## Known Limitations
- **Cross-network WebRTC / Symmetric NAT:** Currently configured with Google STUN (`stun:stun.l.google.com:19302`) only; cross-network calls behind strict corporate firewalls or symmetric NAT require adding a TURN server to `RTCPeerConnection` `iceServers`.
- **Browser Hardware Mic/Speaker:** Automated verification used Chromium's fake audio capture device; physical microphone echo/gain and speaker playback require a quick manual check on the demo laptop.
- **Vosk Offline Vocabulary:** The compact 40 MB English Vosk model (`vosk-model-small-en-us-0.15`) occasionally renders rare acronyms like `"OTP"` phonetically (`"ot"` / `"ot p"`); `ai/local_rules.py` accounts for common phonetic spellings, and Deepgram Nova-3 remains primary when online.
- **Groq On-Demand Rate Limits:** Very long continuous speech calls may encounter Groq TPM rate limits; CallShield throttles repeated LLM calls (4s interval + 20-turn sliding window) and seamlessly falls back to local rules with a visible warning if 429 occurs.
- **Browser Local Storage:** Account demo credentials and History/Analytics are stored locally in the browser's `localStorage` (not a multi-user backend database).

## Private microphone diagnostics
Set SVB_DEBUG_TRACE=1 only for consented local tests. Restart the backend.
Each scored window saves overlapping native mono buffer snapshots (after channel alignment),
16 kHz and voiced context, enhanced window, exact DF Arena pipeline input and
prediction metadata under debug_audio/session/window. This includes bystanders
and silence and can fill disk quickly. Stop tracing and remove private traces
after testing. Browser debug console reports capture settings and estimated
outgoing socket backlog. Sequence gaps and duplicate or late frames are counted separately.

## Microphone replay evaluation

For a direct signal, select Audio Upload and use the original recording. This
avoids speaker coloration and room echo. Live detection keeps the existing
delay-aligned downmix and browser DSP preferences. A low AI score alone does
not verify a person's identity. Playback likelihood is a quality heuristic,
not a calibrated probability or proof of cloning. Poor or suspicious captures
cap confidence at 50% and withhold HUMAN. A final decision requires two
usable windows. The session score still uses the temporal engine.

Run from this project root in the backend Python environment with the frozen
model cached. Stop the other model server first on a 6 GB GPU.

- `python scripts/diagnose_live.py --pair original.wav recorded.wav`
  accepts repeated pairs. Without pairs, `--per-class 1` exercises one
  validation file per source and class with SIMULATED replay. This command
  enables private traces for its process. Direct window labels compare raw
  scores at the live cutoff, independently of smoothing. The saved float
  waveform must reproduce the AI score within 0.0001 absolute error.
- `python scripts/record_replay_dataset.py E:\SecureVoiceBank-data\itw_sample --distance "1 m" --noise "quiet" --volumes 0.2 0.4`
  requires sounddevice, a compatible default input/output pair and consent
  from anyone in range. Check the speaker volume first. Input manifest columns
  are split, class, file and speaker under a split/class tree. Output is
  a fresh replay_real folder. Existing output is refused. Gains are digital
  multipliers. Native device recordings may include other sounds.
- `python scripts/replay_eval.py val` followed by
  `python scripts/replay_report.py val` compares A resample, B plus VAD,
  C plus RMS, D production baseline, E without enhancement, F continuous
  waveform with a three second speech gate, and G two second hop. A through C
  bypass enhancement and quality weighting. D uses a one second hop.
  These are pre-guard comparisons. Each source is limited to its first 20 s.
  Validation writes a calibration backup and compares the routed thresholds
  with the global threshold using the same confidence policy. Real replay,
  if present, is reported separately. Inspect the results before testing.
- With thresholds locked, `python scripts/replay_eval.py test` then
  `python scripts/replay_report.py test` produces the final tables in
  test-results. Existing raw run files are protected from overwriting.
  Simulations use 250 ms SVB1 PCM frames in process. They do not measure
  browser, network, physical room or microphone latency. The queue estimate
  assumes steady arrival at real-time speed.

[Validation, locked test results and complete error list](docs/MIC_ACCURACY_V4.md)
