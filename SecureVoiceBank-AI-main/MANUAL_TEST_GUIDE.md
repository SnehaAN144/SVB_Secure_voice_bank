# SecureVoiceBank-AI Manual Test Guide

## Prerequisites — Connect From Your Laptop
1. Forward ports **5173** and **8000** from the server to your laptop:
   - **VS Code Remote SSH:** Open the **Ports** tab and confirm ports `5173` and `8000` are forwarded to `localhost:5173` and `localhost:8000`.
   - **Or via terminal on your laptop:**
     ```bash
     ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5
     ```
2. Always open **`http://localhost:5173`** in Chrome or Edge (do **not** use `http://10.10.180.5:5173`, because browsers block microphone `getUserMedia` on non-localhost HTTP origins).
3. Download `/home/user3/SecureVoiceBank-AI/demo_samples/` to your laptop (right-click `demo_samples` in VS Code Explorer → **Download...**, or `scp -r user3@10.10.180.5:/home/user3/SecureVoiceBank-AI/demo_samples ./demo_samples`).

---

## A. Sign Up, Sign In, and Dashboard Health
1. Navigate to **`http://localhost:5173`**.
   - **Expected on screen:** SecureVoiceBank Sign-In screen (`Welcome back`).
2. Click **Create account**, enter any name, email, and 6+ character password, check **I agree to the SecureVoiceBank terms and conditions**, and click **CREATE ACCOUNT**.
   - **Expected on screen:** Returns to Sign-In screen.
3. Enter the same email and password and click **SIGN IN**.
   - **Expected on screen:** **Security Dashboard** opens; top-right status pill displays **`SYSTEM ONLINE`** (green) and the right-hand **Backend API** service card reads **`Connected`**.

---

## B. Feature 1 (F1) — Audio File Upload Analysis
1. In the left sidebar, click **Analyze Audio**.
2. Upload **`demo_samples/speech_tts.wav`** and click **Analyze Voice**.
   - **Expected on screen:** Waveform renders; **`Voice Authenticity Assessment`** card appears with badge **`AI DETECTED`** (mean AI ~`96%`, peak AI ~`99.8%`, `2` windows analyzed in **Detection Timeline**). *(Synthetic Piper TTS is expected to score AI.)*
3. Click the **`×`** button on the file header to clear the file, upload **`demo_samples/silence.wav`**, and click **Analyze Voice**.
   - **Expected on screen:** Error/info banner reads **`Analysis failed — No speech detected.`** (never `"0% AI"`), and no verdict card is shown.
4. Clear the file, upload **`demo_samples/corrupt.wav`**, and click **Analyze Voice**.
   - **Expected on screen:** Clean banner reads **`Could not decode audio file. Please upload a valid, uncorrupted WAV, MP3, M4A, FLAC, OGG, or AAC recording.`** (no stack trace or server path).
5. Clear the file, upload **`demo_samples/oversized_22mb.wav`**, and click **Analyze Voice**.
   - **Expected on screen:** Clean banner reads **`Audio file is too large. Maximum supported file size is 20 MB.`**
6. *(Optional)* Upload your own real voice recording (`real_genuine.wav`) and a cloned sample (`real_cloned.wav`) to compare genuine vs. synthetic scores.
7. Click **History** in the sidebar, then click **Analytics**.
   - **Expected on screen:** **History** shows **1** saved entry from step 2 (`SOURCE: Audio Upload`) and none from the rejected/silent files; clicking the row expands **Forensic Analysis Details**. **Analytics** shows `TOTAL ANALYSES: 1` and `AI DETECTIONS: 1`.

---

## C. Feature 2 (F2) — Live Microphone Analysis
1. In the left sidebar, click **Live Voice**.
2. Click **Start Live Detection** and click **Allow** when the browser prompts for microphone access.
   - **Expected on screen:** Top-right badge changes from `STANDBY` to **`MICROPHONE ACTIVE`**; the **Microphone Activity** percentage bar moves as you speak.
3. Speak continuously in natural sentences for **15–20 seconds**, then pause silently for **5 seconds**.
   - **Expected on screen:** About every **4 seconds**, **Detection Timeline** adds a numbered window (`1`, `2`, `3`...) and updates the verdict card (`GENUINE HUMAN VOICE` or `AI / SPOOF VOICE DETECTED`); during silent windows the status card displays **`SILENCE / NO SPEECH DETECTED`**.
4. Click **Stop Detection**, then open **History**.
   - **Expected on screen:** Microphone stops (`STANDBY`), and **History** adds **exactly 1** new session-summary entry (`SOURCE: Live Voice`) aggregating all analyzed windows.
5. **Permission-denied recovery check:** Click the browser's site-settings/lock icon next to the URL bar → set **Microphone** to **Block** → reload or navigate back to **Live Voice** → click **Start Live Detection**.
   - **Expected on screen:** Red banner reads **`Microphone access was denied or could not be started.`** and the **Start Live Detection** button remains clickable. Re-set Microphone to **Allow** and click **Start Live Detection** again — recording starts normally and the error banner clears.

---

## D. Feature 3 (F3) — Two-Person WebRTC VoIP + CallShield
1. Open **two separate browser profiles** (for example, **Profile 1 = normal Chrome window**, **Profile 2 = Chrome Guest/Incognito window or Edge** — do **not** use two tabs of the same profile so each has independent `localStorage` and session state). Wear **headphones** to prevent speaker-to-mic acoustic echo.
2. Sign in to `http://localhost:5173` in both profiles and open **VoIP Monitor** in each.
   - **Expected on screen:** Both profiles show the **CallShield Privacy & Cloud Processing Notice** box above the lobby buttons.
3. Check **"I consent to streaming incoming call audio and transcripts to CallShield providers..."** in **both** profiles.
4. In **Profile 1 (Host)**, click **CREATE CALL**, then click **COPY INVITE**.
   - **Expected on screen:** Status reads `Waiting for participant...`, `ROOM CODE: svb-xxxx-xxxx` appears, and button changes to **`COPIED INVITE`**.
5. In **Profile 2 (Participant)**, paste the copied invite link (or `svb-xxxx-xxxx` code) into **`Enter room code or invite link`** and click **JOIN CALL** (allow microphone if prompted).
   - **Expected on screen:** Both profiles switch to **`CONNECTED`**, the live timer (`00:00`, `00:01`, ...) ticks up in the top-right header, and two-way audio plays through headphones.
6. Expand **`DEV DIAGNOSTICS (WEBRTC / AUDIO / CALLSHIELD)`** at the bottom of the VoIP card.
   - **Expected on screen:**
     - `ICE State`: **`connected`** (or `completed`)
     - `Signaling State`: **`stable`**
     - `Remote Tracks`: **`1`**
     - `AudioContext`: **`running @ 48000 Hz`** (or `44100 Hz`)
     - `Remote Playing`: **`YES`**
     - `Worklet Non-Silent`: incrementing count (`> 0`) as the other side speaks
     - `DF-Arena Windows`: `prod` / `sent` / `ans` advancing every ~4s, `skip:0`
     - `STT Engine`: **`deepgram (connected, rc:0)`**
     - `AI Provider / Latency`: **`groq (<ms>)`**, `Last Provider Error`: **`none`**
7. **Test benign vs. scam vs. legitimate warning speech:**
   - Have **Profile 2** say: *"Hi, are we still meeting for lunch tomorrow at one?"*
     - **Expected on Profile 1:** **LIVE TRANSCRIPT** shows interim italic text replaced by final text; **SOCIAL ENGINEERING RISK** card shows **`LOW`**.
   - Have **Profile 1** say: *"Hello, I am calling from your bank. Your account is blocked. Share the OTP you just received right now, it is urgent."*
     - **Expected on Profile 2:** Transcript updates live; **SOCIAL ENGINEERING RISK** jumps to **`HIGH`** or **`CRITICAL`** (score ~`80–95`) with bank-impersonation & OTP-demand indicators, and the red **`SecureVoiceBank THREAT DETECTED`** alert banner appears.
   - *(Optional)* In a fresh call, say: *"This is your bank. Never share your OTP with anyone."* → **Expected:** Risk stays **`LOW`** (not `CRITICAL`).
8. **Test in-call toggles on Profile 2:** Click **Mute microphone**, **Mute incoming voice**, **Disable SecureVoiceBank detector**, and **Disable CallShield**, then click each again to re-enable.
   - **Expected on screen:** Call remains **`CONNECTED`** the entire time; re-enabling resumes DF-Arena window counting and CallShield monitoring.
9. **Hang up & verify History + Rejoin:** Click **END CALL** on either profile.
   - **Expected on screen:** Both profiles show the **Call Security Summary** report and return to the lobby (`CREATE CALL` / `JOIN CALL` visible) with the room code pre-filled; `DEV DIAGNOSTICS` shows `ICE State: closed`, `Remote Tracks: 0`, `AudioContext: closed`.
   - Open **History** in each profile: **exactly 1** `SOURCE: VoIP Monitor` entry was added per profile.
   - Return to **VoIP Monitor** in both profiles and click **JOIN CALL** in Profile 1 and **JOIN CALL** in Profile 2 using the same `svb-xxxx-xxxx` code → **Expected:** Both reconnect cleanly (`CONNECTED`).

---

## E. Safe Fallback Check (Without Modifying Your Real Keys Permanently)
To observe the **Vosk STT degraded banner** and **Local-Rules AI provider warning banner** safely on the server:
1. Back up your real `.env` first (never cat/print it):
   ```bash
   cp /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env \
      /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env.real.bak
   chmod 600 /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env.real.bak
   ```
2. Write a temporary test `.env` with empty Deepgram key and a placeholder invalid Groq key, then restart:
   ```bash
   cat > /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env <<'EOF'
   DEEPGRAM_API_KEY=
   SCAM_AI_PROVIDER=groq
   GROQ_API_KEY=gsk_invalid_demo_test_only
   GROQ_MODEL=openai/gpt-oss-20b
   EOF
   /home/user3/SecureVoiceBank-AI/start_securevoicebank.sh restart
   ```
3. Start a two-profile VoIP call with consent checked and speak the scam sentence:
   - **Expected on screen:** CallShield status badge reads **`VOSK FALLBACK`**, yellow banner reads **`Deepgram unavailable (...) — switched to local Vosk transcription.`**, local transcript still appears, a second yellow banner warns **`GROQ failed (... Invalid API Key ...); showing local security rules assessment.`**, and the risk card still flags **`HIGH` / `CRITICAL`**.
4. **Restore your real `.env` immediately afterwards:**
   ```bash
   mv /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env.real.bak \
      /home/user3/SecureVoiceBank-AI/SecureVoiceBank-Backend/.env
   /home/user3/SecureVoiceBank-AI/start_securevoicebank.sh restart
   ```

---

## F. Common Problems & Fixes

| Problem | Cause | Fix |
|---|---|---|
| Microphone blocked immediately on **Live Voice** or **VoIP Monitor** | Opened via raw server IP (`http://10.10.180.5:5173`) instead of `localhost` or HTTPS, or site mic permission is set to Block | Forward port `5173` via SSH/VS Code and open **`http://localhost:5173`**; click the browser URL lock/tune icon → set **Microphone** to **Allow**. |
| `http://localhost:5173` says `Connection refused` on your laptop | SSH port forwarding not active or Vite stopped | Forward `5173` and `8000` in VS Code **Ports** tab (or run `ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5`), and verify `/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status`. |
| Dashboard shows **`BACKEND OFFLINE`** | Backend process stopped or still loading DF-Arena (~12s on startup) | Run `/home/user3/SecureVoiceBank-AI/start_securevoicebank.sh status`; if stopped, run `start_securevoicebank.sh restart` and wait ~12s. |
| CallShield shows yellow warning mentioning **`429` / Rate limit** | Groq on-demand tokens-per-minute quota temporarily reached during long continuous speech | No action needed for continuity — **local security rules** stay active automatically. Wait ~60 seconds for Groq TPM window reset or upgrade Groq tier. |
| CallShield shows **`VOSK FALLBACK`** unexpectedly | `DEEPGRAM_API_KEY` missing/expired or server outbound `wss://api.deepgram.com` blocked | Local Vosk keeps transcribing offline; verify `DEEPGRAM_API_KEY` is set in `SecureVoiceBank-Backend/.env` and run `start_securevoicebank.sh restart`. |
| Loud echo or feedback loop during VoIP test | Both browser profiles using open laptop speakers + mic in the same room | Wear headphones or mute incoming speaker (`Mute incoming voice` button) on one profile. |
