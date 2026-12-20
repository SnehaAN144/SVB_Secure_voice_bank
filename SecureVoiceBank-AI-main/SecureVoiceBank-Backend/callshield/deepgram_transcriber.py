import os
from pathlib import Path
import threading
import time

from dotenv import load_dotenv
from deepgram import DeepgramClient
from deepgram.core.events import EventType

from callshield.stt_provider import STTProvider


_BACKEND_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_BACKEND_ENV_PATH)


class DeepgramTranscriber(STTProvider):
    engine_name = "deepgram"

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
    ):
        load_dotenv(_BACKEND_ENV_PATH, override=False)
        self.sample_rate = sample_rate
        self.channels = channels

        self.api_key = (os.getenv("DEEPGRAM_API_KEY") or "").strip()

        if not self.api_key:
            raise RuntimeError(
                "DEEPGRAM_API_KEY is not configured."
            )

        self.client = DeepgramClient(
            api_key=self.api_key
        )

        self.connection = None
        self.connection_context = None
        self.receive_thread = None
        self.keepalive_thread = None

        self.transcript_callback = None
        self.status_callback = None
        self.failure_callback = None

        self.running = False
        self.connected = False
        self.ever_connected = False
        self.reconnect_count = 0
        self._last_audio_time = 0.0
        self._stop_event = threading.Event()
        self._send_lock = threading.Lock()
        self._had_auth_error = False

    def set_transcript_callback(self, callback):
        self.transcript_callback = callback

    def set_status_callback(self, callback):
        self.status_callback = callback

    def set_failure_callback(self, callback):
        self.failure_callback = callback

    def _emit_status(self, status: str, degraded: bool = False, notice: str | None = None):
        if self.status_callback:
            self.status_callback(
                {
                    "status": status,
                    "stt_engine": "deepgram",
                    "degraded": degraded,
                    "notice": notice,
                    "reconnect_count": self.reconnect_count,
                }
            )

    def start(self):
        if self.running:
            return

        self.running = True
        self._stop_event.clear()
        self._last_audio_time = time.monotonic()

        self.receive_thread = threading.Thread(
            target=self._listen_loop,
            daemon=True,
        )
        self.receive_thread.start()

        self.keepalive_thread = threading.Thread(
            target=self._keepalive_loop,
            daemon=True,
        )
        self.keepalive_thread.start()

    def _keepalive_loop(self):
        while self.running and not self._stop_event.wait(4.0):
            if not self.connected or not self.connection:
                continue
            if time.monotonic() - self._last_audio_time >= 7.0:
                try:
                    with self._send_lock:
                        if self.connection and hasattr(self.connection, "send_keep_alive"):
                            self.connection.send_keep_alive()
                            self._last_audio_time = time.monotonic()
                except Exception:
                    pass

    def _listen_loop(self):
        consecutive_failures = 0
        max_reconnect_attempts = 4

        while self.running and not self._stop_event.is_set():
            opened_this_attempt = False
            try:
                self.connection_context = (
                    self.client.listen.v1.connect(
                        model="nova-3",
                        language="multi",
                        encoding="linear16",
                        sample_rate=self.sample_rate,
                        channels=self.channels,
                        smart_format=True,
                        interim_results=True,
                        endpointing=300,
                    )
                )

                with self.connection_context as connection:
                    self.connection = connection

                    def _handle_open(_):
                        nonlocal opened_this_attempt, consecutive_failures
                        opened_this_attempt = True
                        consecutive_failures = 0
                        if self.ever_connected:
                            self.reconnect_count += 1
                        self.ever_connected = True
                        self.connected = True
                        print(
                            f"CALLSHIELD DEEPGRAM CONNECTED (reconnects={self.reconnect_count})"
                        )
                        self._emit_status("connected")

                    connection.on(EventType.OPEN, _handle_open)
                    connection.on(EventType.MESSAGE, self._on_message)
                    connection.on(EventType.ERROR, self._on_error)
                    connection.on(EventType.CLOSE, self._on_close)

                    print("CALLSHIELD DEEPGRAM STREAM STARTING")
                    connection.start_listening()

            except Exception as error:
                err_str = str(error)
                if self.api_key and self.api_key in err_str:
                    err_str = err_str.replace(self.api_key, "[REDACTED]")
                print(f"CALLSHIELD DEEPGRAM ERROR: {err_str}")
                if "401" in err_str or "403" in err_str or "Invalid" in err_str:
                    self._had_auth_error = True
            finally:
                self.connection = None
                self.connection_context = None
                self.connected = False

            if not self.running or self._stop_event.is_set():
                break

            if self._had_auth_error:
                print("CALLSHIELD DEEPGRAM AUTH FAILED -> TRIGGERING FALLBACK")
                if self.failure_callback:
                    self.failure_callback("Deepgram authentication failed.")
                break

            if not opened_this_attempt:
                consecutive_failures += 1
                if consecutive_failures >= max_reconnect_attempts:
                    print("CALLSHIELD DEEPGRAM EXHAUSTED RECONNECTS -> TRIGGERING FALLBACK")
                    if self.failure_callback:
                        self.failure_callback("Deepgram connection lost after retries.")
                    break
            else:
                # Unexpected mid-call disconnect after being connected: reconnect immediately!
                consecutive_failures = 0

            backoff = min(2.0, 0.4 * (2 ** max(0, consecutive_failures - 1)))
            print(f"CALLSHIELD DEEPGRAM RECONNECTING IN {backoff:.1f}s...")
            self._emit_status(
                "reconnecting",
                degraded=False,
                notice="Deepgram connection interrupted — reconnecting...",
            )
            if self._stop_event.wait(backoff):
                break

    def _on_message(self, message):
        try:
            transcript = (
                message
                .channel
                .alternatives[0]
                .transcript
            )
        except (AttributeError, IndexError):
            return

        if not transcript:
            return

        is_final = getattr(
            message,
            "is_final",
            False,
        )

        if self.transcript_callback:
            self.transcript_callback(
                transcript,
                is_final,
            )

    def _on_error(self, error):
        err_str = str(error)
        if self.api_key and self.api_key in err_str:
            err_str = err_str.replace(self.api_key, "[REDACTED]")
        print(f"CALLSHIELD DEEPGRAM ERROR: {err_str}")
        if "401" in err_str or "403" in err_str:
            self._had_auth_error = True

    def _on_close(self, _):
        self.connected = False
        print("CALLSHIELD DEEPGRAM DISCONNECTED")

    def force_disconnect_for_test(self) -> bool:
        """
        Force-close the active Deepgram WebSocket to test mid-call reconnects.
        """
        connection = self.connection
        if not connection:
            return False
        try:
            ws = getattr(connection, "_websocket", None)
            if ws is not None:
                ws.close()
                return True
        except Exception as error:
            print(f"CALLSHIELD TEST DISCONNECT ERROR: {error}")
        return False

    def send_audio(self, audio_bytes: bytes):
        if (
            not self.running
            or not self.connection
            or not self.connected
            or not audio_bytes
        ):
            return

        try:
            with self._send_lock:
                if self.connection and self.connected:
                    self.connection.send_media(audio_bytes)
                    self._last_audio_time = time.monotonic()
        except Exception as error:
            print(f"CALLSHIELD AUDIO SEND ERROR: {error}")

    def stop(self):
        if not self.running:
            return

        self.running = False
        self._stop_event.set()

        connection = self.connection
        if connection:
            try:
                connection.send_finalize()
            except Exception:
                pass
            try:
                connection.send_close_stream()
            except Exception:
                pass
            try:
                ws = getattr(connection, "_websocket", None)
                if ws is not None:
                    ws.close()
            except Exception:
                pass

        self.connection = None
        self.connected = False