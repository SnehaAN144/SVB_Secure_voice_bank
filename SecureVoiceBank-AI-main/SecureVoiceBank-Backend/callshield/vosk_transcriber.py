import json
import os
import queue
import threading
from pathlib import Path

from callshield.stt_provider import STTProvider

_MODEL_LOCK = threading.Lock()
_CACHED_VOSK_MODEL = None
_CACHED_MODEL_PATH = None


def _resolve_vosk_model_path() -> Path:
    env_path = os.getenv("VOSK_MODEL_PATH", "").strip()
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    project_root = Path(__file__).resolve().parent.parent.parent
    candidates = [
        project_root / "models_cache" / "vosk-model-small-en-us-0.15",
        Path.home() / ".cache" / "vosk" / "vosk-model-small-en-us-0.15",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise RuntimeError(
        "Vosk fallback model not found. Set VOSK_MODEL_PATH or download "
        "vosk-model-small-en-us-0.15 into models_cache/."
    )


def _get_vosk_model():
    global _CACHED_VOSK_MODEL, _CACHED_MODEL_PATH
    with _MODEL_LOCK:
        model_path = _resolve_vosk_model_path()
        if _CACHED_VOSK_MODEL is None or _CACHED_MODEL_PATH != model_path:
            from vosk import Model, SetLogLevel

            SetLogLevel(-1)
            _CACHED_VOSK_MODEL = Model(str(model_path))
            _CACHED_MODEL_PATH = model_path
            print(f"CALLSHIELD VOSK MODEL LOADED: {model_path}")
        return _CACHED_VOSK_MODEL


class VoskTranscriber(STTProvider):
    """
    Local offline Vosk streaming speech-to-text fallback for CallShield.
    """

    engine_name = "vosk"

    def __init__(self, sample_rate: int = 16000, channels: int = 1):
        self.sample_rate = sample_rate
        self.channels = channels
        self.model = _get_vosk_model()

        from vosk import KaldiRecognizer

        self.recognizer = KaldiRecognizer(self.model, float(sample_rate))
        self.transcript_callback = None
        self.status_callback = None

        self.audio_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self.worker_thread: threading.Thread | None = None
        self.running = False
        self.connected = False
        self._last_partial = ""

    def set_transcript_callback(self, callback):
        self.transcript_callback = callback

    def set_status_callback(self, callback):
        self.status_callback = callback

    def start(self):
        if self.running:
            return
        self.running = True
        self.connected = True
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()
        if self.status_callback:
            self.status_callback(
                {
                    "status": "degraded",
                    "stt_engine": "vosk",
                    "degraded": True,
                    "notice": "Deepgram unavailable — using local Vosk transcription.",
                    "reconnect_count": 0,
                }
            )

    def _emit_transcript(self, text: str, is_final: bool):
        cleaned = (text or "").strip()
        if not cleaned or not self.transcript_callback:
            return
        self.transcript_callback(cleaned, is_final)

    def _process_loop(self):
        while self.running or not self.audio_queue.empty():
            try:
                chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if chunk is None:
                break

            try:
                if self.recognizer.AcceptWaveform(chunk):
                    res = json.loads(self.recognizer.Result())
                    text = res.get("text", "").strip()
                    self._last_partial = ""
                    if text:
                        self._emit_transcript(text, True)
                else:
                    partial = json.loads(self.recognizer.PartialResult()).get("partial", "").strip()
                    if partial and partial != self._last_partial:
                        self._last_partial = partial
                        self._emit_transcript(partial, False)
            except Exception as error:
                print(f"CALLSHIELD VOSK ERROR: {error}")

        try:
            final_res = json.loads(self.recognizer.FinalResult())
            final_text = final_res.get("text", "").strip()
            if final_text:
                self._emit_transcript(final_text, True)
        except Exception:
            pass

        self.connected = False

    def send_audio(self, audio_bytes: bytes):
        if not self.running or not audio_bytes:
            return
        try:
            self.audio_queue.put_nowait(audio_bytes)
        except queue.Full:
            # Drop oldest frame if queue backs up
            try:
                self.audio_queue.get_nowait()
                self.audio_queue.put_nowait(audio_bytes)
            except Exception:
                pass

    def stop(self):
        if not self.running:
            return
        self.running = False
        try:
            self.audio_queue.put_nowait(None)
        except Exception:
            pass
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=2.0)
        self.connected = False
