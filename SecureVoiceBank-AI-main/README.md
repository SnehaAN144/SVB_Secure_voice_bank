<div align="center">

# SecureVoiceBank-AI

**Check a voice recording, follow a live microphone, or look for signs of fraud during a call.**

![Python 3.11](docs/assets/python.svg) ![FastAPI 0.141.1](docs/assets/fastapi.svg) ![React 19](docs/assets/react.svg) ![Vite 7](docs/assets/vite.svg) ![PyTorch 2.11](docs/assets/torch.svg) ![Status experimental](docs/assets/status.svg)

</div>

## 👋 What is this?

SecureVoiceBank-AI is a browser app that checks speech for signs of an audio deepfake, a recording made or altered by AI. It shows which parts of a recording sounded synthetic and when the microphone signal was too poor to judge.
During an internet call, an optional tool called CallShield can also flag suspicious requests in the conversation.

**New here?** Go to [Getting started](#start), launch both services and try **Analyze Audio** with an original recording.

<details>
<summary><strong>Table of contents</strong></summary>

- [Why it matters](#why) · [Features](#features) · [How it works](#pipeline)
- [Demo](#demo) · [Tech stack](#stack) · [Project structure](#structure)
- [Getting started](#start) · [Troubleshooting](#troubleshooting) · [Using the app](#usage)
- [Configuration](#configuration) · [API routes](#routes) · [Testing](#testing)
- [Accuracy and limitations](#accuracy) · [Dataset note](#data) · [Roadmap](#roadmap)
- [Contributing](#contributing) · [License](#license) · [Credits](#credits) · [Author](#author)

</details>

## 🛡️ Why it matters <a id="why"></a>

A caller who sounds familiar may be using a cloned voice.<br>
Using a fake voice to impersonate someone is a form of **spoofing**.<br>
A real person can also make a fraudulent request, such as asking for a one-time password.<br>
The app looks at both the sound of a voice and, when enabled, what the caller asks for.

**A human verdict cannot verify identity.** Check sensitive requests through a trusted contact channel before acting.

## 🧰 Features <a id="features"></a>

| Open | What you can do |
| --- | --- |
| **Analyze Audio** | Upload a recording, inspect the waveform and compare scores across the speech timeline. |
| **Live Voice** | Choose a microphone, see its level and follow the verdict as you speak. |
| **Forensic timeline** | Inspect time spans, AI scores and reasons for skipped or low-quality sections. |
| **VoIP Monitor** | Create or join a browser voice call using a room code and monitor incoming speech. |
| **CallShield** | When transcription is available, check the conversation for scam signals and review risk alerts. |
| **Dashboard, History and Analytics** | Revisit saved results and see trends in this browser. |
| **Settings** | Control automatic history saving and confidence display. |

## 🎙️ How it works <a id="pipeline"></a>

The app listens in short sections called **windows**. Each window gets a score from a pretrained detector. The app combines recent scores so a single unusual sound has less influence on the result.

```mermaid
flowchart TD
    A[Microphone] --> B[AudioWorklet captures PCM]
    B --> C[WebSocket to FastAPI]
    C --> D[Rolling buffer and channel alignment]
    D --> E[Resample to 16 kHz mono]
    E --> F[Silero VAD and capture quality checks]
    F --> G{Enough speech and usable audio?}
    G -->|No| H[Keep listening and show the reason]
    G -->|Yes| I[Contiguous 4.0375 s windows]
    J[Audio upload] --> K[HTTP to FastAPI]
    K --> L[PyAV decode and 16 kHz mono]
    L --> M[Silero VAD extracts speech]
    M --> N[Overlapping upload windows]
    I --> O[Normalize level and score with DF Arena 1B]
    N --> O
    O --> P[Smooth recent scores]
    P --> Q[Apply decision and live replay rules]
    Q --> R[Verdict and timeline]
```

**PCM** means raw audio samples. The browser sends them over a WebSocket, a connection that stays open while you speak. **Voice activity detection (VAD)** identifies where speech occurs.

- **Live** keeps natural pauses. A full window contains 64,600 real samples at 16 kHz. At least 3 seconds must contain speech. The window advances by 1 second by default, so consecutive windows overlap.
- **Upload** decodes the file in memory, extracts speech and scores overlapping windows. Short usable segments can be repeated to fill a model window.
- **Scoring** uses the frozen [DF Arena 1B model](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1). The project uses its published weights for inference. Calibration changes decision settings while leaving the weights unchanged.
- **Live safeguards** check clipping, noise, echo and missing frequencies. The decision engine combines a recent median with a moving average that gives newer scores more influence. Poor windows can carry less weight.

| Display | Meaning | What to do |
| --- | --- | --- |
| `HUMAN` | Speech sounds more like a genuine recording. | Verify the speaker separately. |
| `AI_GENERATED` | The detector found signs of synthetic speech. | Check the source and review the timeline. |
| `UNCERTAIN` | Evidence is limited, mixed or affected by capture quality. | Record longer or use the original file. |
| `LISTENING` | The app is still collecting usable audio. | Keep speaking. This is a waiting state. |

## 🖼️ Demo <a id="demo"></a>

Try the same sentence as a direct upload and through **Live Voice**. Compare the timeline, skipped sections and final verdict.

Screenshots are pending. The [assets folder](docs/assets/) is ready for these views.

| Planned view | Caption |
| --- | --- |
| Upload | Waveform, overall score and suspicious sections |
| Live Voice | Input level, quality feedback and overlapping windows |
| VoIP Monitor | Call controls and a consented demonstration of a risk alert |

## ⚙️ Tech stack <a id="stack"></a>

| Layer | Technology | Purpose |
| --- | --- | --- |
| Browser | React 19.3.0, Vite 7.3.6 | Interface, development server and build |
| Audio display | WaveSurfer.js 7.12.12 | Interactive waveform |
| Transport | AudioWorklet, WebSocket, WebRTC | Capture, streaming and peer calls |
| Server | Python 3.11, FastAPI 0.141.1, Uvicorn 0.52.4 | HTTP and streaming APIs |
| Detection | PyTorch 2.11.0, Transformers 5.17.0 | Run DF Arena 1B |
| Audio | PyAV, Silero VAD 6.2.1, SciPy 1.17.1 | Decode, find speech and resample |
| Optional CallShield | Deepgram, Vosk, Groq, Gemini, local rules | Transcribe speech and assess requests |

Versions come from the [frontend lockfile](SecureVoiceBank-Demo/package-lock.json) and the backend requirements linked below.

## 🗂️ Project structure <a id="structure"></a>

Open the folder containing this README. The Python service and browser app run in separate terminals.

<details>
<summary><strong>Explore the project folders</strong></summary>

```text
SecureVoiceBank-AI-main/
├── SecureVoiceBank-Backend/
│   ├── main.py             FastAPI entry point and health check
│   ├── api/                Upload, live audio, call rooms and CallShield
│   ├── audio/              Decoding, speech, quality, windows and decisions
│   ├── models/             Shared frozen detector
│   ├── callshield/         Speech-to-text providers
│   ├── ai/                 Conversation analysis and fallback rules
│   ├── config/             Calibration settings and evaluation reports
│   ├── utils/              Audio helpers
│   └── data/               Local train, validation and test splits
├── SecureVoiceBank-Demo/
│   ├── src/components/     Upload, microphone and call interfaces
│   ├── src/pages/          Dashboard, settings, history and analytics
│   ├── src/utils/          Microphone, timeline and browser storage helpers
│   └── vite.config.js      Local API and WebSocket proxy
├── scripts/                Calibration, replay capture and evaluation
├── tests/                  Backend, browser and call checks
└── docs/                   Audits, results and README assets
```

</details>

## 🚀 Getting started <a id="start"></a>

Use **Python 3.11**, **Node.js 22.12 or newer** and npm. The locked Vite version also accepts Node 20.19 or later in the 20.x line. Use a current browser with microphone support. You can start with file uploads and no microphone.

An NVIDIA GPU is optional. CPU inference can lag behind live speech. Allow space for Python packages and the model cache. The first launch needs internet access to download weights and can take longer than the installation.

> The detector loads custom code from the model repository with
> `trust_remote_code=True`. Review the [model files](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1/tree/main)
> before running it. Basic voice detection requires no CallShield credentials.

### Windows PowerShell

Start each terminal in the directory containing this README. If you opened the parent Git checkout, first run `cd SecureVoiceBank-AI-main`.

**Terminal 1 — install and run the backend**

The [Windows requirements](SecureVoiceBank-Backend/requirements.txt) pin CUDA 12.8 builds. For a CPU-only computer, use the alternative immediately below. PyAV is imported by the audio loader but missing from both dependency lists, so install `av` explicitly. Its binary wheel supplies the FFmpeg libraries.

```powershell
cd SecureVoiceBank-Backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt av soundfile --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

<details>
<summary><strong>Windows CPU-only alternative</strong></summary>

After creating the environment, replace the requirements installation line with these two commands. The [portable pins](SecureVoiceBank-Backend/requirements-linux.txt) omit the CUDA suffix. Then run the same Uvicorn command.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-linux.txt av soundfile
```

</details>

**Terminal 2 — start the browser app**

```powershell
cd SecureVoiceBank-Demo
npm.cmd ci
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

<details>
<summary><strong>Linux setup and macOS compatibility</strong></summary>

Run these commands on Linux with Python 3.11 available. The project has a Linux requirements file. macOS compatibility is unverified.

**Terminal 1**

```bash
cd SecureVoiceBank-Backend
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-linux.txt av soundfile
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

**Terminal 2**

```bash
cd SecureVoiceBank-Demo
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

</details>

### Check that both services are ready

1. Open [backend health](http://127.0.0.1:8000/api/health). Wait for `"status": "ok"` and `"model_ready": true`. Check `device` for CPU or GPU.
2. Open [the app](http://127.0.0.1:5173). Use the address printed by Vite if you changed the port.
3. Keep both terminals running. Press **Ctrl+C** in each terminal to stop.

You can also check the backend from a third PowerShell terminal.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

### 🔧 Troubleshooting <a id="troubleshooting"></a>

| Problem | What to try |
| --- | --- |
| Port 5173 is busy or shows a different app | From the frontend folder run `npm.cmd run dev -- --host 127.0.0.1 --port 5175` and open [port 5175](http://127.0.0.1:5175). |
| Model unavailable or offline | Inspect `load_error` on the health page. Reconnect, disable offline mode in your shell and restart. The first download must complete before offline use. |
| MP3 fails or Python cannot import `av` | Install `av` in the backend environment and retry with a valid WAV. The loader normally needs no separate FFmpeg executable. |
| Microphone blocked | Allow microphone access in your browser and operating system. Select the right input and retry from localhost. |
| PowerShell blocks scripts | Use `npm.cmd` and the environment's Python executable as shown above. Activation is optional. |
| C: drive is almost full | Move the project setup to a drive with space and choose a model cache there before the first launch. |

<details>
<summary><strong>Put the model cache on another Windows drive</strong></summary>

For example, if you have a writable D: drive, run this in the backend terminal before starting Uvicorn. Use the same location on later launches.

```powershell
$env:HF_HOME = 'D:\SecureVoiceBank-cache'
```

This changes where Hugging Face looks for files. It does not move existing downloads.

</details>

## ▶️ Using the app <a id="usage"></a>

1. **Create a demo account** in the browser and sign in. Use a unique demo password. The interface uses browser storage for user and history data.
2. **Analyze Audio** accepts WAV, MP3, MPEG, M4A, FLAC, OGG, AAC and WebM up to 20 MB. Select a file you have permission to use. Review the overall verdict and the timeline. If little speech is detected, try a longer recording.
3. **Live Voice** works best in a quiet room with the microphone about 10–20 cm away. Select the input, start detection and speak naturally for at least 4 seconds. The first full window takes about 4 seconds to collect. Keep speaking for several windows before stopping.
4. **VoIP Monitor** lets two browsers make a voice call over the internet. Get consent from both participants, create a room and share its code privately. Join from the other browser. Voice scores and CallShield conversation alerts answer different questions.
5. **History and Analytics** show saved results. Check Settings before using a shared device.

**Prefer a direct upload to playing audio through a speaker.** Speakers and room echo can hide clues that the detector relies on. A replay warning alone cannot establish whether a recording was generated by AI.

## 🎛️ Configuration <a id="configuration"></a>

Start with the defaults. For optional CallShield features, use the [environment template](SecureVoiceBank-Backend/.env.example) to create a private `.env` file inside the backend folder. Keep it out of Git and restart the server after changes.

<details>
<summary><strong>CallShield settings and privacy</strong></summary>

| Variable | Purpose |
| --- | --- |
| `DEEPGRAM_API_KEY` | Enables cloud speech transcription. |
| `VOSK_MODEL_PATH` | Points to a local Vosk model directory for fallback transcription. The optional `vosk` package and model must be installed separately. |
| `SCAM_AI_PROVIDER` | Selects `groq` or `gemini` for conversation analysis. |
| `GROQ_API_KEY`, `GROQ_MODEL` | Configure the Groq provider and model. |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Configure the Gemini provider and model. |
| `LOG_TRANSCRIPTS` | Controls transcript logging. Leave it off for private conversations. |
| `ENABLE_DEBUG_HOOKS` | Enables developer fault simulations. Leave it off for normal use. |

Cloud transcription can send audio to a provider. Cloud analysis can send conversation text. Local rules can assess available transcripts when an AI provider fails. They cannot supply a missing transcript.

</details>

<details>
<summary><strong>Detection settings and private audio diagnostics</strong></summary>

[calibration.json](SecureVoiceBank-Backend/config/calibration.json) controls how scores become verdicts.

| Setting | Meaning |
| --- | --- |
| `threshold` | The current decision boundary is 0.312. Upload, live and replay cutoffs are configurable separately. |
| `uncertain_low`, `uncertain_high` | The base uncertainty range is 0.277–0.347. Capture quality can widen it. |
| `hysteresis_margin` | An extra margin makes a settled decision harder to reverse on a small score change. |
| `ema_alpha`, `median_window` | Control how much recent scores influence the smoothed decision. |
| `live_hop_seconds` | Time between window starts. The `LIVE_HOP_SECONDS` environment override takes priority. |
| `min_window_voiced_seconds` | Minimum speech required inside a full live window. |
| `replay_rule` | Controls playback warnings and confidence limits. A final single-window result is uncertain. |

Keep `SVB_DEBUG_TRACE` off for ordinary use. Setting it to `1` records raw microphone buffers, intermediate audio, exact model inputs and predictions under the backend's `debug_audio/` folder. Use only with consent. The [diagnosis tool](scripts/diagnose_live.py) enables this recording for its own process.

</details>

<a id="routes"></a>
<details>
<summary><strong>HTTP and WebSocket routes</strong></summary>

Use the backend on port 8000 or the [Vite proxy](SecureVoiceBank-Demo/vite.config.js). The two POST endpoints accept a multipart form field named `file`.

| Route | Purpose |
| --- | --- |
| `GET /` | Basic service response |
| `GET /api/health` | Model readiness, device and startup errors |
| `POST /api/detect` | Analyze an uploaded recording |
| `POST /api/live-detect` | Analyze a recorded audio chunk over HTTP |
| `WS /ws/live-detect` | Stream microphone frames and receive live updates |
| `WS /ws/callshield` | Stream call audio for transcription and risk analysis |
| `WS /ws/{room_id}` | Exchange connection details between call participants |

</details>

## 🧪 Testing <a id="testing"></a>

From the directory containing this README, use PowerShell to check the frontend timeline and the live window rules. The first Python check uses a stand-in detector.

```powershell
node --test SecureVoiceBank-Demo/src/utils/timeline.test.mjs
$python = '.\SecureVoiceBank-Backend\.venv\Scripts\python.exe'
& $python -m unittest tests.test_live_window_integrity.TestLiveWindowIntegrityUnit -v
```

<details>
<summary><strong>Audio, real-model and browser tests</strong></summary>

Some tests need local recordings, cached weights or additional libraries. Stop the running backend before loading another model on a small GPU. Use the same PowerShell session so `$python` still points to the virtual environment.

```powershell
& $python -m pip install httpx scikit-learn
& $python -m unittest tests/test_capture_quality_unit.py tests/test_live_pipeline_unit.py -v
& $python -m unittest tests/test_live_window_integrity.py tests/test_live_integration_parity.py tests/test_mic_trace.py -v
```

These cover capture quality, a 12-minute simulated stream, upload versus live scores and re-scoring saved inputs. Check the cache paths in the tests first. Some tests assume an existing offline model cache.

For the browser tests, start both services again. Install Playwright and supply the fixtures expected by [upload tests](tests/test_f1_upload.py) and [live tests](tests/test_f2_live.py) in `tests/audio/` or set `SVB_TEST_AUDIO_DIR`.

```powershell
& $python -m pip install playwright
& $python -m playwright install chromium
$env:SVB_TEST_URL = 'http://127.0.0.1:5173'
& $python tests/test_f1_upload.py
& $python tests/test_f2_live.py
```

Match the port to your Vite terminal. The [call tests](tests/test_f3_voip_core.py) also require provider access. Some [failure drills](tests/test_f3_fallbacks_drills.py) expect a specific Linux launcher and can restart services or modify local settings.

</details>

## 📊 Accuracy and honest limitations <a id="accuracy"></a>

The [v5 window audit](docs/window_audit.md) reports these held-out results. **Balanced accuracy** averages the fraction of AI clips detected and the fraction of human clips correctly recognized. **EER**, or equal error rate, measures where the two kinds of classification error are equal as the cutoff changes. Lower is better.

| Test set | Path | Balanced accuracy | Uncertain | EER |
| --- | --- | ---: | ---: | ---: |
| In-The-Wild, 40 clips | Upload | 100.00% | 0.0% | 0.00% |
| In-The-Wild, 40 clips | Clean live with safeguards | 67.50% | 32.5% | 0.00% |
| Local, 6 clips | Upload | 66.67% | 0.0% | 33.33% |
| Local, 6 clips | Clean live with safeguards | 66.67% | 16.7% | 33.33% |

The live safeguards can withhold a verdict even when the model ranks the voices correctly. That is why a low EER can coexist with many uncertain results.

- The samples are small. Public benchmark audio may overlap with the pretrained model's training data. No detector is 100% accurate.
- Speaker replay and heavy noise reduce reliability. Simulated replay cannot reproduce every phone, room or microphone.
- Short phrases and long pauses may leave too little speech for a verdict. An AI score is not the probability that a caller is committing fraud.

For earlier experiments see the [microphone evaluation](docs/mic_eval.md), [live calibration report](docs/live_eval.md) and [replay study](docs/MIC_ACCURACY_V4.md). Their settings and evaluation rules differ.

## 📁 Dataset note <a id="data"></a>

No dataset download is needed to use the app. The full [In-The-Wild dataset](https://huggingface.co/datasets/mueller91/In-The-Wild) is distributed separately. Follow each dataset's license and obtain permission before recording or sharing voices.

[.gitignore](.gitignore) covers `data/` and common audio formats. Git still tracks some recordings in the backend data folder. Review distribution rights before sharing this checkout. Do not add recordings, datasets or private traces to pull requests.

## 🧭 Roadmap <a id="roadmap"></a>

The [replay study](docs/MIC_ACCURACY_V4.md) and [window audit](docs/window_audit.md) identify two areas for further evaluation.

- Compare [physical speaker recordings](scripts/record_replay_dataset.py) with simulated replay.
- Investigate how to reduce uncertain results on short or noisy speech while checking for AI voices incorrectly labelled human.

## 🤝 Contributing <a id="contributing"></a>

Read the [changelog](CHANGELOG.md), describe the problem and keep changes focused. Include the commands you ran and the results. For detection changes, choose settings on validation data and reserve the test split for the final evaluation.

## 📄 License <a id="license"></a>

This repository has no project license file. Check with the authors before redistributing the code. Review the model and dataset terms separately.

## 🙏 Credits <a id="credits"></a>

- [Speech Anti-Spoofing Arena · DF Arena 1B](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1) — pretrained detector
- [Silero VAD](https://github.com/snakers4/silero-vad) — speech activity detection
- [In-The-Wild](https://huggingface.co/datasets/mueller91/In-The-Wild) — public evaluation data

## ✍️ Author <a id="author"></a>

**SnehaAN144** · Additional contributions by **Apsana09**. Names follow the Git history.
