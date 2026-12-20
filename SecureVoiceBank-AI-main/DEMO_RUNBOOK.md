# SecureVoiceBank-AI Demo Runbook

## Pre-Demo Checklist (5 Minutes Before Demo)
1. **Verify Services Are Up**
   ```bash
   /home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status
   ```
   Confirm BOTH lines return `{"status":"ok","service":"SecureVoiceBank backend"}` on `127.0.0.1:8000` and `127.0.0.1:5173`.
2. **Verify SSH Port Forwarding**
   - In VS Code Remote SSH **Ports** tab, confirm `5173` and `8000` are forwarded to `localhost`.
   - Or run from your laptop: `ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5`.
3. **Verify `.env` Keys (Without Printing Values)**
   - Ensure `SecureVoiceBank-Backend/.env` exists with `DEEPGRAM_API_KEY`, `SCAM_AI_PROVIDER=groq`, `GROQ_API_KEY`, and a valid `GROQ_MODEL`.
   - Ensure local fallback Vosk model exists in `models_cache/vosk-model-small-en-us-0.15`.
4. **Verify Browser Permissions & Audio Hardware**
   - Open `http://localhost:5173` (must be `localhost` or HTTPS for `getUserMedia` microphone access).
   - Sign in, confirm Dashboard top-right pill reads **`SYSTEM ONLINE`**.
   - Test physical microphone on **Live Voice** for 5s and confirm Microphone Activity bar moves and Window #1 appears.
   - If demoing VoIP in two tabs/laptops in the same room, use headphones on at least one side to prevent acoustic feedback echo.
5. **Pre-Stage Demo Audio Files**
   - Keep one genuine human recording and one AI/cloned recording ready for **Analyze Audio** (F1).
   - For **VoIP Monitor** (F3), ensure both participants check the **CallShield Privacy & Cloud Processing Notice** checkbox before creating/joining the room.

---

## Troubleshooting ("If X Fails, Do Y")

| If This Fails (`X`) | Immediate Action (`Y`) |
|---|---|
| Dashboard shows **`BACKEND OFFLINE`** | Run `/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status`. If stopped, run `start_securevoicebank.sh start` (~12s GPU load). Check `/tmp/securevoicebank-user3/backend.log`. |
| Browser cannot open `http://localhost:5173` | Verify VS Code **Ports** tab forwards `5173` (or run `ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5`). Confirm Vite is running via `start_securevoicebank.sh status`. |
| Microphone permission denied on F2/F3 | Confirm URL is `http://localhost:5173` (NOT `http://10.10.180.5:5173`, which Chrome treats as insecure for mic!). Click the site lock/tune icon in Chrome → Allow Microphone → click **Start Live Detection** / **Create Call** again. |
| Upload returns `Audio file is too large` (HTTP 413) | Trim or compress the audio file under **20 MB** (or convert to 16 kHz mono WAV/MP3). |
| Upload returns `Could not decode audio file` (HTTP 400) | File is corrupted or unsupported; re-export as standard PCM WAV or MP3 and retry. |
| VoIP connects (`ICE=connected`) but no remote audio or silence detected | Check Dev Diagnostics panel: confirm `Remote Playing = YES`, `AudioContext = running`, and `Worklet Non-Silent > 0`. Click anywhere on the page if browser autoplay paused audio, and verify caller is not muted. |
| VoIP shows **`VOSK FALLBACK`** degraded banner | Deepgram key is missing/invalid or network to Deepgram is blocked. Local Vosk transcription continues automatically; to restore Deepgram Nova-3, check `DEEPGRAM_API_KEY` in `.env` and run `start_securevoicebank.sh restart`. |
| CallShield shows **Provider Warning** banner (`local-rules`) | Groq hit rate limit (HTTP 429), timeout, or invalid key. Local security rules continue scoring threats immediately; verify `GROQ_API_KEY` / `GROQ_MODEL` or wait 60s for Groq TPM quota reset. |
| VoIP fails to connect across two different networks / Wi-Fi + cellular | Strict NAT/firewall blocks direct STUN peer-to-peer ICE. Run both demo clients on the same network/localhost tunnel, or configure a TURN server in `VoIPDetector.jsx` (`iceServers`). |
| Backend process hung or GPU memory stuck | Run `/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh restart` (only stops recorded SecureVoiceBank PIDs; never touches unrelated processes). |

## Windows PowerShell startup on this laptop

Open two PowerShell terminals in the repository root. Start the backend in the first terminal. This installation uses the existing GPU environment and cached Hugging Face model. The model snapshot contains custom Python code and loads during FastAPI startup.

```powershell
Set-Location SecureVoiceBank-Backend
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PATH = 'E:\VIGIL-ffmpeg\ffmpeg-9.0.2-essentials_build\bin;' + $env:PATH
& 'E:\VIGIL-gpu-env\Scripts\python.exe' -m uvicorn main:app --host 127.0.0.1 --port 18000
```

After Uvicorn reports application startup complete, start Vite in the second terminal. The frontend uses npm and needs no Python environment.

```powershell
Set-Location SecureVoiceBank-Demo
$env:SVB_BACKEND_URL = 'http://127.0.0.1:18000'
npm.cmd run dev -- --host 127.0.0.1 --port 15175
```

Open [the dashboard](http://localhost:15175/). The [proxied health check](http://localhost:15175/api/health) should return status `ok`. The Linux launcher uses absolute HPC paths and Linux process management. Its original ports remain the defaults when no overrides are supplied.

Core voice detection uses the local model. To enable cloud CallShield, configure the backend environment using the existing `.env.example` with your local Deepgram key, Groq provider selection, key and served model ID. Keep credentials out of source control.
