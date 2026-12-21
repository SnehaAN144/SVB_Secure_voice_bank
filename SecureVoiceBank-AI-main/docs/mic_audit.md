# SecureVoiceBank-AI Live Microphone Capture Audit (`docs/mic_audit.md`)

**Date:** 2026-12-21  
**Browser Tested:** Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`, Headless CDP)  
**Backend / Model:** FastAPI `WS /ws/live-detect` + Frozen DF-Arena 1B (`cuda:0`, threshold `32.5%`)  
**Methodology Note:** Hardware device enumeration, `track.getSettings()`, and quiet room ambient floor were measured silently on the real physical laptop microphone; browser streaming reproductions `(a)`, `(b)`, and `(c)` streamed real `val`-split recordings (zero `test` clips touched) through Chrome's actual `getUserMedia` -> `AudioContext` -> `AudioWorklet` (`pcm-recorder-worklet.js`) -> `WS /ws/live-detect` pipeline with `debug_save_audio: true` (using `--use-fake-device-for-media-stream --use-file-for-fake-audio-capture` to keep reproductions deterministic and avoid loud speaker playback at night).

---

## 1. Real Hardware Capture Settings Granted by Browser (`track.getSettings()`)

| Metric | Requested (`microphone.js`) | Granted by Chrome (Real Hardware) | Implication |
|---|---|---|---|
| **Device** | Default input (no selector) | `Default - Microphone Array (Intel® Smart Sound Technology for Digital Microphones)` | No device picker or persistence; user cannot pick an external/USB/headset mic. |
| **Output Pairing (`groupId`)** | Not inspected | Input `groupId = 6a6282ef9db4...` **matches** `Speakers (Realtek(R) Audio)` (`6a6282ef9db4...`) | Input mic and output speakers are on the same laptop chassis -> high acoustic feedback & speaker-bleed risk, currently unwarned. |
| **`sampleRate`** | Not requested (`AudioContext` default) | `48,000 Hz` (`min=48000, max=48000`) | Captured at 48 kHz (`sampleSize: 16`), resampled once to 16 kHz on backend. |
| **`channelCount`** | `1` (mono) | **`2` (stereo array!)** (`min=1, max=2`) | **CRITICAL:** Chrome ignored soft `channelCount: 1` and granted 2 stereo array channels. `pcm-recorder-worklet.js` naively averaged `(L + R) * 0.5` without delay alignment -> inter-mic phase comb-filtering! |
| **`echoCancellation`** | `false` | `false` | Raw capture preserved on primary path, but fallback #2 (`audio: true`) can silently re-enable DSP. |
| **`noiseSuppression`** | `false` | `false` | Raw capture preserved on primary path. |
| **`autoGainControl`** | `false` | `false` | Raw capture preserved on primary path. |
| **`voiceIsolation`** | Not requested | `false` | Hardware voice isolation inactive. |
| **Base / Track Latency** | Default | Track `10.0 ms` (`min=2ms, max=10ms`), `AudioContext.baseLatency = 10.0 ms` | Low capture latency. |
| **Ambient Room Floor (Silent)** | — | RMS `-60.97 dBFS`, peak `-47.59 dBFS`, clipping `0.000%` | Clean baseline room floor; currently unmeasured before recording starts. |

### Transport & Framing Telemetry (Measured on 8.5 s Real Browser Streams)
- **Worklet frame size:** `12,000` Float32 samples (`250.0 ms` at `48 kHz`, `48,000 bytes`), final flush chunk `3,456` samples (`72.0 ms`).
- **Frames sent:** `34` frames (`8.32 s` sent during `8.5 s` window -> `~0.18 s` startup/teardown slack).
- **Dropped-frame visibility:** **NONE** — raw binary PCM frames carry no sequence number header, so WebSocket drops, reconnect gaps, or worklet overruns are completely undetectable.
- **Clipping rate (test streams):** `0.000%` (`peakAbs = 0.5065–0.6943`), but live UI has **no clipping detector** and uses an uncalibrated FFT average (`getByteFrequencyData / 128`) rather than true dBFS peak/RMS metering.

---

## 2. Reproduced Live Capture Failures (Real Chrome -> AudioWorklet -> WS -> DF-Arena 1B)

Every scenario below ran end-to-end through Chrome's live capture stack with `debug_save_audio: true`:

| Scenario | Source (`val` split only) | State / Verdict | Smoothed AI % | Raw Window Scores (%) | Voiced s | Debug Audio Received by Model | Observed Problem |
|---|---|---|---:|---|---:|---|---|
| **(a) Clean Human** | `own/val/human/human_08.mpeg` | `HUMAN` (OK) | `3.52%` | `[2.76, 9.05, 3.10, 5.48, 2.58]` | `7.73 s` | `debug_audio/20261221_002619_live_26df710c49.wav` | Clean baseline works accurately. |
| **(b) AI via Speaker Playback (ITW)** | `itw/val/ai/ai_0000.wav` (250–5800 Hz bandpass + 0.35 s RT60 reverb) | **`HUMAN` (WRONG)** | **`7.54%`** | `[3.39, 6.05, 3.03, 6.94, 22.36]` | `7.99 s` | `debug_audio/20261221_002630_live_3abd3b8c42.wav` | Speaker bandpass + room reverb destroyed high-frequency vocoder cues (`99.9% -> 7.5%`); backend gave confident `HUMAN` with **zero quality/reverb/band-limit warning**. |
| **(b2) AI via Speaker Playback (Own)** | `own/val/ai/ai_15.mpeg` (bandpass + reverb) | **`LISTENING` (STUCK)** | `0.00%` | `[]` | `0.00 s` | `None` | Double speaker coloration pushed audio below Silero VAD -> stayed `LISTENING` with generic silence text instead of an actionable quality reason. |
| **(c1) Human + Background Noise (8 dB SNR)** | `human_08.mpeg` + 120 Hz fan hum + keyboard clicks @ `8 dB SNR` | `HUMAN` (unstable) | `13.43%` | `[2.57, 9.44, 7.78, 36.53, 30.72]` | `7.68 s` | `debug_audio/20261221_002651_live_38623ae1d5.wav` | Noise + keyboard clicks spiked W4 (`36.53%`) above the `32.5%` threshold and W5 to `30.72%`; low-SNR windows got full weight with no `NOISY` warning. |
| **(c2) AI Speaker + Background Noise (8 dB SNR)** | `b_ai_speaker_itw` + fan + clicks @ `8 dB SNR` | **`HUMAN` (WRONG / UNSTABLE)** | **`23.69%`** | `[32.44, 20.62, 13.98, 18.21, 35.74]` | `7.96 s` | `debug_audio/20261221_002702_live_2b80292d1a.wav` | Noisy + reverberant windows oscillated across `32.5%` (`13.98%..35.74%`) and yielded a wrong `HUMAN` verdict with no quality gating or low-confidence flag. |
| **Chrome WebRTC DSP Probe (NS+EC+AGC ON)** | Same `c_human_noisy_8db.wav` with Chrome `NS=true, EC=true, AGC=true` | `HUMAN` | `6.82%` | `[10.12, 5.78, 4.38]` | `6.04 s` | `debug_audio/20261221_002712_live_c8e0290b40.wav` | Confirms Chromium's real WebRTC APM actively processes fake-file capture (reduced noisy human score from `13.43%` to `6.82%` and trimmed `1.64 s` noisy edges); must be rigorously A/B tested on **AI recall** before ever enabling! |

---

## 3. Code-Level Capture & Quality Audit (Where Noise Gets In & What Is Missing)

| ID | File & Lines | Defect / Gap | Impact | Severity |
|---|---|---|---|---|
| **MIC-01** | `SecureVoiceBank-Demo/src/pcm-recorder-worklet.js:76-97` | Naive `(L+R)/2` mono average when browser grants `channelCount: 2` (real Intel Mic Array granted `2` ch even when `1` requested). | Comb-filtering notches at `1–5 kHz` from dual-mic acoustic delay; no channel quality selection or delay-aligned downmix. | **HIGH** |
| **MIC-02** | `SecureVoiceBank-Demo/src/pcm-recorder-worklet.js:111-130`, `LiveDetector.jsx:478-505`, `api/live_detection.py:274-295` | No frame sequence numbers or drop detection in binary PCM transport. | Silent dropped frames during CPU/WS stalls or reconnects create unlogged waveform splices. | **MEDIUM** |
| **MIC-03** | `SecureVoiceBank-Demo/src/utils/microphone.js:1-54` | Does not request highest native `sampleRate: { ideal: 48000 }`, does not accept persisted `deviceId`, and fallback #2 (`audio: true`) silently re-enables browser DSP (`NS/EC/AGC`). | Wrong mic selected, lower sample rates possible, and silent DSP activation on OverconstrainedError. | **HIGH** |
| **MIC-04** | `SecureVoiceBank-Demo/src/components/LiveDetector.jsx:390-405, 650-750` | No microphone setup panel (device selector, persisted choice, true dBFS level meter, 2 s quiet noise-floor calibration, setup tips, same-device `groupId` feedback check, or live quality metrics/reason codes). Activity bar uses uncalibrated FFT bin mean. | Users record with clipping, too-quiet levels, high room noise, or speaker-to-mic feedback with zero actionable guidance. | **HIGH** |
| **MIC-05** | `SecureVoiceBank-Backend/audio/live_stream.py:280-460`, `audio/vad.py:1-82` | No capture quality layer: missing per-window RMS/peak dBFS, clipping ratio, VAD noise floor, SNR, speech ratio, spectral flatness, low-frequency roll-off/bandwidth, echo/reverb indicator, and non-speech (music/typing/claps/TV) rejection. | Clipped, noisy, band-limited, reverberant, or non-speech windows are scored as if clean and given equal weight. | **CRITICAL** |
| **MIC-06** | `SecureVoiceBank-Backend/audio/decision.py:163-340` | Equal-weight EMA/median across all windows regardless of SNR/quality; uncertain band does not widen when quality is poor; no best-segment preference; bad capture never holds `Listening...` with specific guidance (`"Too noisy"`, `"Too quiet"`, `"Move closer to the mic"`, `"Audio is clipping"`). | Poor-quality windows corrupt verdicts and display misleadingly high confidence on noisy/reverb audio. | **CRITICAL** |
| **MIC-07** | `SecureVoiceBank-Demo/src/components/AudioAnalyzer.jsx` | Upload baseline untouched (`POST /api/detect`), uses unified `audio/loader.py`; verified unaffected by live capture issues. | Preserved as regression baseline. | **INFO** |
