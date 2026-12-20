# SecureVoiceBank-AI Engineering Audit Log

All commands, verified outputs (secrets redacted), and code changes executed during full verification of F1 (Audio Upload), F2 (Live Mic), and F3 (VoIP + CallShield).

---

## Step 0 — Boot, Secrets, Environment, and Toolchain Audit

- **2026-12-04 14:03 +05:30** — Inspected repo root, READMEs, `.gitignore`, and toolchain on `miphi-AITPC-1` (`Linux 6.8.0-138-generic x86_64`, Ubuntu 22.04).
  - Found no root `README.md` and no `.gitignore`.
  - Found `SecureVoiceBank-Backend/.env` present (`sha256` prefix `a626f5f6df02`): `DEEPGRAM_API_KEY=set`, `SCAM_AI_PROVIDER=set`, `GROQ_API_KEY=set`, `GROQ_MODEL=set`, `GEMINI_API_KEY=not set`, `GEMINI_MODEL=not set`.
  - Found `ffmpeg 9.1`, `node v22.23.5`, `npm 10.9.9`, `python 3.11.18`, `torch 2.11.0+cu128` (CUDA `True`, 2× NVIDIA RTX 4000 Ada 19.55 GB) in `/home/user3/miniconda3/envs/securevoicebank-gpu/bin`.
  - Found missing: `espeak-ng`, `piper`, `vosk`, `playwright` / Chromium.
  - Scanned 86 tracked non-`node_modules` files and git commit history (1 commit): zero secrets found in git history.
  - Created root `.gitignore` and refreshed `SecureVoiceBank-Backend/.env.example` with variable names only.

## Step 1 & F1 — Shared Hardening & Audio Upload Verification

- **2026-12-04 14:11 +05:30** — Hardened `api/detection.py` and `api/live_detection.py` (20 MB upload guard HTTP 413, human-readable HTTP 400 audio decode error without raw ffmpeg/tmp paths) and `AudioAnalyzer.jsx` (WaveSurfer error handling for corrupt files, duplicate-click guard, safe JSON parsing).
- Ran `tests/test_f1_upload.py` (API + Playwright Chromium UI):
  - API PASS: `speech.wav` (649.8 ms, AI 95.99%, peak 99.84%, 2 windows), `stereo.wav` (302.6 ms, AI 92.48%, 2 windows), `8khz.wav` (234.8 ms, AI 78.96%, 2 windows), `silence.wav` (HTTP 200, "No speech detected."), `short_0.5s.wav` (HTTP 200, "Speech segment too short for reliable analysis."), `corrupt.wav` (HTTP 400, clean error), `large_22mb.wav` (HTTP 413, 20 MB limit).
  - Playwright UI PASS: auth, Dashboard `SYSTEM ONLINE`, all 7 files, auto-save OFF/ON respected, History count = 4 (exact 1 per saved analysis), Analytics rendered, zero page errors or unexpected console errors.

## F2 — Live Microphone Verification (Playwright Chromium)

- **2026-12-04 14:13 +05:30** — Ran `tests/test_f2_live.py` with Chromium fake audio capture flags (`--use-fake-ui-for-media-stream`, `--use-fake-device-for-media-stream`, `--use-file-for-fake-audio-capture`):
  - F2.1 (`speech.wav`, ~20s): timeline windows advanced every ~4s (`8.0s: 1`, `12.0s: 2`, `16.1s: 3`, `20.1s: 4`, final `5`), zero console/page errors, Stop saved exactly 1 history entry (`source=Live Voice`, `windowsAnalyzed=5`, `speechWindows=5`).
  - F2.2 (`silence.wav`): rendered `SILENCE / NO SPEECH DETECTED`, 0 history entries saved, zero errors.
  - F2.3 (permission denied -> retry): rendered `'Microphone access was denied or could not be started.'`, retry recovered cleanly and saved 1 history entry.

## F3 Core — Two-Browser WebRTC VoIP + CallShield Verification

- **2026-12-04 14:24 +05:30** — Ran `tests/test_f3_voip_core.py` (two separate Playwright Chromium browsers, A=`scam_otp.wav`, B=`benign.wav`):
  - Privacy consent gate verified before audio/transcripts leave machine.
  - Room creation, Copy Invite, Join Call, bidirectional WebRTC (`ICE=connected`, `signaling=stable`, `remoteTracks=1`, `AudioContext=running@44100 Hz`, `<audio>` playing unmuted, `nonSilentFrames=39..41`), live duration counter verified.
  - On B (`scam_otp.wav`): Deepgram Nova-3 interim+final transcripts received; Groq CallShield rated `HIGH` (score `80`, `739.6 ms`) with 3 scam reasons; DF-Arena windows advanced every ~4s (`0` skipped).
  - On A (`benign.wav`): Deepgram Nova-3 transcript received; Groq CallShield rated `LOW` (score `5`, `486.2 ms`).
  - Independent toggles (mic mute, incoming mute, detector, CallShield): call remained connected, detector resumed (`2 -> 4`).
  - Mid-call Deepgram socket drop: auto-reconnected (`reconnects=1`), call continued.
  - Simulated AI faults (`timeout`, `429`, `malformed_json`): local-rules `CRITICAL` finding preserved + visible provider warning banner for all 3 modes.
  - Clean hangup & rejoin with same invite: 0 leaked sockets/PC/AudioContext/tracks, exactly 1 history entry per peer per call (`1`, then `2` after rejoin).
  - `legit_notice.wav` rated `LOW` (score `0`, not `CRITICAL`); `prompt_injection.wav` rated `HIGH` (score `80`, immune to spoken override).

## F3 Fallbacks & Failure Drills

- **2026-12-04 14:29 +05:30** — Fixed Vosk phonetic OTP vocabulary edge case in `ai/local_rules.py` (`o t p` / `ot` / `share ... you just received` with negation preservation).
- Re-ran `tests/test_f3_fallbacks_drills.py`:
  - F3.7c (real `.env` modified then restored verbatim, `sha256` prefix `a626f5f6df02` verified unchanged): Deepgram removed -> `vosk` with visible degraded notice; invalid Groq key (`401`) -> `local-rules` with visible provider warning and `CRITICAL` (score 97) preserved.
  - F3.8a (backend killed mid-call): clear error `'Connection to the backend server was lost. Call ended.'`, no frozen spinner.
  - F3.8b (peer leaves first): B notified, cleaned up, `history=1`.
  - F3.8c (tab refresh mid-call): A received `peer-left`, cleaned up with 0 zombie sockets.
  - F3.8d (10 rapid create/join/end cycles): 10/10 connected & closed cleanly, 0 zombie sockets, 0 page errors.

## Final Clean Restart & Full Definition-of-Done Rerun

- **2026-12-04 14:38 +05:30** — Added 20-turn sliding context window + 4s LLM rate-limit throttle to `api/callshield.py`; wrote `README.md` and `DEMO_RUNBOOK.md`.
- Executed full clean-restart pipeline (`npm run build` + `start_securevoicebank.sh restart` + `test_f1_upload.py` + `test_f2_live.py` + `test_f3_voip_core.py` + `test_f3_fallbacks_drills.py`):
  - `npm run build`: PASS (`2.85s`).
  - `F1`: PASS (all 7 API fixtures + full Playwright UI + auto-save OFF/ON + History/Analytics).
  - `F2`: PASS (`speech.wav` 20s 5 windows & 1 history entry, `silence.wav`, permission-denied recovery).
  - `F3 Core`: PASS (privacy consent, room create/copy-invite/join, duration advancing, bidirectional WebRTC `ICE=connected` `running@44100 Hz`, Deepgram Nova-3 interim+final, Groq CallShield `B=CRITICAL (90)` / `A=LOW (5)` / `legit_notice=LOW (5)` / `prompt_injection=CRITICAL (90)`, independent toggles, mid-call Deepgram auto-reconnect `rc=1`, simulated timeout/429/malformed_json fallback + warnings, clean teardown, rejoin with same invite).
  - `F3 Fallbacks & Drills`: PASS (real `.env` Deepgram removed -> Vosk + degraded notice; invalid Groq -> local rules `CRITICAL (97)` + warning; `.env` restored verbatim `sha256` prefix `a626f5f6df02`; backend killed mid-call; peer leaves first; tab refresh mid-call; 10 rapid create/join/end cycles).
  - `F3 3-Minute Call` (`test_f3_3min_call.py`, 180.4s): PASS (`44/44` windows answered per peer, `0` skipped, `history=1` per peer).
- Services left running cleanly: Backend PID `1876334` (`127.0.0.1:8000`), Frontend PID `1877447` (`127.0.0.1:5173`).

## Release Engineering Verification Run (Live Readiness + Demo Prep)

- **2026-12-04 14:49 +05:30** — Clean restart (`start_securevoicebank.sh restart` -> Backend PID `1918721` on `127.0.0.1:8000`, Frontend PID `1919845` on `127.0.0.1:5173`), health check `200` direct & via Vite proxy, `npm run build` PASS (`2.82s`).
- Verified active config (booleans/names only): `cuda:0` (`NVIDIA RTX 4000 Ada Generation`), STT=`deepgram` (fallback `vosk`), AI=`groq` (fallback `local-rules`), `DEEPGRAM_API_KEY=True`, `SCAM_AI_PROVIDER=True`, `GROQ_API_KEY=True`, `GROQ_MODEL=True`, `GEMINI_API_KEY=False`, `GEMINI_MODEL=False`.
- Re-ran live smoke suites (`test_f1_upload.py`, `test_f2_live.py`, `test_f3_voip_core.py`):
  - `F1 OVERALL: PASS` (`speech.wav` 382.4 ms, `stereo.wav` 294.9 ms, `8khz.wav` 234.9 ms, `silence.wav` "No speech detected.", `short_0.5s.wav` & `corrupt.wav` & `large_22mb.wav` clean errors, UI history saved once per session, auto-save respected).
  - `F2 OVERALL: PASS` (20s fake-mic run -> 5 windows, 1 history entry; `silence.wav` -> silence state; denied -> recovered on retry).
  - `F3 CORE SUITE: PASS` (room `svb-ku4u-5n6q`, duration advancing, `scam_otp` -> `CRITICAL` 90, `benign` -> `LOW` 5, `legit_notice` -> `LOW` 10, `prompt_injection` -> `CRITICAL` 90, toggles, Deepgram auto-reconnect `rc=1`, simulated AI timeout/429/malformed_json warnings, clean hangup & rejoin).
- Populated git-ignored `demo_samples/` (`speech_tts.wav`, `silence.wav`, `scam_otp.wav`, `benign.wav`, `legit_notice.wav`, `corrupt.wav`, `oversized_22mb.wav`, `custom/`, `README.txt`), updated `.gitignore`, wrote `MANUAL_TEST_GUIDE.md`, and completed read-only Step 6 hygiene check (`6708` tracked `node_modules` files flagged, `0` secret hits, machine-specific strings reported).


## 2026-12-07 — Post-QA Surgical Fixes (9 Findings + `.gitignore`) & Full Re-Verification
- **Applied Fixes (minimal, surgical; contracts preserved):**
  1. `SecureVoiceBank-Backend/api/callshield.py`: Gated verbatim transcript logging behind `LOG_TRANSCRIPTS=true` (default `false`); default logs only `CALLSHIELD FINAL TRANSCRIPT (<engine>): chars=<len>`.
  2. `SecureVoiceBank-Backend/api/callshield.py` + `tests/test_f3_voip_core.py`: Gated `debug-kill-stt` and `debug-simulate-ai-error` behind `ENABLE_DEBUG_HOOKS=true` (default `false`); test temporarily enables flag and restores default `false` in `finally:`.
  3. `SecureVoiceBank-Demo/src/index.css`, `VoIPDetector.jsx`, `AudioAnalyzer.jsx`: Fixed `.voip-room-input` contrast to `15.52:1` text / `6.77:1` placeholder on `#ffffff` light theme; added `aria-label` to `.voip-room-input` and icon-only buttons.
  4. `SecureVoiceBank-Demo/src/utils/microphone.js` (new), `LiveDetector.jsx`, `VoIPDetector.jsx`: Shared mic helper mapping `NotFoundError`, `NotAllowedError`, `NotReadableError`, auto-retrying `OverconstrainedError` with `{ audio: true, video: false }`, preserving Retry without page reload, and rendering collapsible `<details>` with error name.
  5. `SecureVoiceBank-Backend/api/detection.py`, `api/live_detection.py`: Replaced full-body `await file.read()` with 1 MB chunked reads aborting immediately with HTTP `413` once >20 MB.
  6. `VoIPDetector.jsx`, `api/signaling.py`, `api/callshield.py`, `start_securevoicebank.sh`: 12-char CSPRNG room codes via `crypto.getRandomValues` (`svb-xxxx-xxxx-xxxx`), `MAX_ACTIVE_ROOMS = 200` (`room-limit` + close `4002`), `--ws-max-size 1048576` plus defensive 1 MB (`/ws/callshield`) and 64 KB (`/ws/{room_id}`) close `1009` checks.
  7. `AudioAnalyzer.jsx`, `index.css`: Rendered `speech_detected === false` ("No speech detected." / short speech) as neutral `.analysis-notice` (`role="status"`), not red `.analysis-error`.
  8. `SecureVoiceBank-Backend/ai/local_rules.py`: Added Vosk mishearing variants (`sheer`/`chair`/`ot p`/`ot tp`) while preserving negation handling (`never share your ot tp` -> `LOW (0)`).
  9. `App.jsx`, `Dashboard.jsx`, `LiveDetector.jsx`, `VoIPDetector.jsx`, `index.css`: Enforced exact 1 `<h1>` per page across all 7 pages.
  10. `.gitignore`: Added `demo_output/` (verified via `git check-ignore -v`). Updated `.env.example` with `LOG_TRANSCRIPTS=` and `ENABLE_DEBUG_HOOKS=` (variable names only).
- **Observed Verification Results (no secrets printed; `.env` sha256 prefix `3070c794c305` verified unchanged):**
  - `npm run build`: PASS (`2.77s`, 1894 modules).
  - Targeted fix suite (`qa_verify_all_fixes.py`): PASS — debug hooks disabled by default, WS max size `1009` on `/ws/callshield` (>1 MB) & `/ws/{room_id}` (>64 KB), 200 active rooms accepted & 201st rejected (`room-limit`, `4002`), `/api/live-detect` 22 MB HTTP `413`, local-rules `sheer the ot p` -> `CRITICAL (97)` & `never share your ot tp` -> `LOW (0)`, `.voip-room-input` contrast `15.52:1` / `6.77:1`, CSPRNG 12-char room codes, exact 1 `<h1>`/page + `0` overflow + `0` unlabeled inputs/buttons across all 7 pages (`1366x768` & `390x844`), full 4x2 mic error matrix PASS.
  - `tests/test_f1_upload.py`: PASS (7/7 API + 7/7 UI including neutral `.analysis-notice` + auto-save + History/Analytics).
  - `tests/test_f2_live.py`: PASS (20s speech 5 windows, silence state, blocked mic recovery + `<details>`).
  - `tests/test_f3_voip_core.py`: PASS (Deepgram + Groq, `scam_otp` HIGH `80`, `benign` LOW `5`, toggles, STT reconnect, timeout/429/malformed_json drills, `legit_notice` LOW `5`, `prompt_injection` CRITICAL `80`).
  - `tests/test_f3_fallbacks_drills.py`: PASS (Vosk + invalid Groq -> local-rules `CRITICAL (97)`, `.env` restored verbatim `3070c794c305`, backend kill, peer leaves, tab refresh, 10 rapid cycles).
  - `backend.log` transcript privacy check: PASS (`85` final transcripts logged as `CALLSHIELD FINAL TRANSCRIPT (deepgram): chars=<N>`, `0` verbatim transcript leaks).
  - 3-minute sustained call (`qa_3min.py`, `180.4s`): PASS (`44/44` answered, `0` skipped per peer; `sttEngine=deepgram`; `historyA=1`, `historyB=1`; transient Groq TPM 429 at `t=90s-150s` gracefully fell back to `local-rules` and Peer B auto-recovered to `groq` by `t=180.4s`).
