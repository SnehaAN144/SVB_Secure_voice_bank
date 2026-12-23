# SecureVoiceBank-AI

Real-time synthetic/cloned voice detection and VoIP CallShield scam-risk defense platform powered by frozen **DF-Arena 1B**, **Silero VAD**, **FastAPI**, and **React 19 + Vite**.

> Full user guide, benchmark tables, troubleshooting, and calibration details live in [SecureVoiceBank-AI-main/README.md](SecureVoiceBank-AI-main/README.md).

## Key Features
- **Analyze Audio (`POST /api/detect`)**: Upload WAV, MP3, MPEG, M4A, FLAC, OGG, AAC, or WebM recordings (up to 20 MB) decoded in memory via PyAV/FFmpeg with interactive WaveSurfer timeline highlighting.
- **Live Voice (`WS /ws/live-detect`)**: Lossless sequence-numbered Float32 PCM streaming via `AudioWorklet`, delay-aligned stereo MRC downmix, capture quality gating, contiguous `4.0375 s` (`64,600`-sample) windows, configurable `LIVE_HOP_SECONDS`, and quality-weighted temporal smoothing.
- **VoIP Monitor & CallShield (`WS /ws/{room_id}`, `WS /ws/callshield`)**: Peer-to-peer WebRTC voice rooms with real-time deepfake monitoring, Deepgram/Vosk transcription, and Groq/Gemini + deterministic local-rules social-engineering risk scoring.
- **Dashboard, History, Analytics & Settings**: Live backend health indicator, local detection records, risk distributions, and configurable preferences.

## Architecture Overview
```text
Browser (React 19 + Vite, port 5173)
  ├── POST /api/detect         ──► FastAPI + PyAV + Silero VAD + Frozen DF-Arena 1B
  ├── WS   /ws/live-detect     ──► BoundedPCMBuffer → Contiguous 64,600-sample Windows → TemporalDecisionEngine
  ├── WS   /ws/{room_id}       ──► WebRTC SDP/ICE Signaling Room Manager (max 2 peers/room)
  └── WS   /ws/callshield      ──► Deepgram/Vosk STT → Groq/Gemini + Negation-Aware Local Rules
```

## Quick Start (Windows PowerShell)
```powershell
# Terminal 1 — Backend (Python 3.11)
cd SecureVoiceBank-AI-main\SecureVoiceBank-Backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt av soundfile --extra-index-url https://download.pytorch.org/whl/cu128
Copy-Item .env.example .env   # Optional: fill in CallShield API keys
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Frontend (Node.js 20.19+ / 22+)
cd SecureVoiceBank-AI-main\SecureVoiceBank-Demo
npm.cmd ci
Copy-Item .env.example .env   # Optional: customize backend proxy/API base URLs
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

Verify readiness at `http://127.0.0.1:8000/api/health` (`"model_ready": true`), then open `http://127.0.0.1:5173`.

## Environment Variables
- Backend template: [SecureVoiceBank-AI-main/SecureVoiceBank-Backend/.env.example](SecureVoiceBank-AI-main/SecureVoiceBank-Backend/.env.example)
- Frontend template: [SecureVoiceBank-AI-main/SecureVoiceBank-Demo/.env.example](SecureVoiceBank-AI-main/SecureVoiceBank-Demo/.env.example)

Never commit `.env` files, API keys, or private audio recordings.
