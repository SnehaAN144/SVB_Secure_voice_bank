"""Live microphone voice detection endpoints (`WS /ws/live-detect` and `POST /api/live-detect`).

Primary live path (`WS /ws/live-detect`):
- Lossless continuous binary Float32 / Int16 PCM stream into a bounded,
  thread-safe `LiveDetectionSession` ring buffer.
- Single full-buffer resampling + DC removal + RMS normalization + Silero VAD +
  4.0375 s / 1.0 s sliding windows + DF-Arena 1B + calibrated EMA/median/hysteresis.
- Per-frame error isolation: one corrupt/empty frame NEVER kills the stream.
- Raw audio stays strictly in memory and is deleted on disconnect (never stored
  on disk unless debug mode is explicitly opted in).

Compatibility HTTP path (`POST /api/live-detect`):
- Preserved for VoIP remote monitoring and existing HTTP tests; shares the exact
  same unified PyAV in-memory loader, conditioner, VAD, and calibrated detector.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect

from api.rate_limit import http_rate_limiter, ws_live_limiter
from audio.live_stream import LiveDetectionSession
from audio.loader import AudioDecodeError, TARGET_SAMPLE_RATE, decode_audio_bytes
from audio.vad import extract_voiced_speech
from models.detector import MIN_WINDOW_SAMPLES
from models.shared import get_detector

logger = logging.getLogger("securevoicebank.api.live")

router = APIRouter()
ws_router = APIRouter()

MAX_LIVE_CHUNK_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_WS_FRAME_BYTES = 1024 * 1024  # 1 MB per binary/text frame cap
WS_IDLE_TIMEOUT_SECONDS = float(os.getenv("SVB_WS_IDLE_TIMEOUT_S", "90"))


def _process_live_http_bytes(raw_bytes: bytes, filename: str) -> dict:
    detector = get_detector()
    if not detector.ready:
        raise HTTPException(
            status_code=503,
            detail="Voice detection model is currently unavailable.",
        )

    try:
        audio_16k, _ = decode_audio_bytes(
            raw_bytes,
            filename=filename,
            target_sr=TARGET_SAMPLE_RATE,
            condition=True,
        )
    except AudioDecodeError as decode_error:
        logger.warning("Live HTTP audio decode error: %s", decode_error)
        raise HTTPException(
            status_code=400,
            detail="Could not decode live audio chunk.",
        ) from decode_error

    if audio_16k.size == 0:
        raise HTTPException(status_code=400, detail="Audio chunk is empty.")

    voiced_audio, speech_segments, speech_ratio = extract_voiced_speech(
        audio_16k, sample_rate=TARGET_SAMPLE_RATE
    )

    if not speech_segments or voiced_audio.size == 0:
        return {
            "success": True,
            "speech_detected": False,
            "message": "No speech detected.",
        }

    # Never score speech chunks under 2.0 s
    if voiced_audio.size < MIN_WINDOW_SAMPLES:
        return {
            "success": True,
            "speech_detected": False,
            "voiced_seconds": round(float(voiced_audio.size) / float(TARGET_SAMPLE_RATE), 2),
            "message": "Speech segment too short for reliable analysis.",
        }

    detection = detector.detect(voiced_audio, mode="live_http", debug_tag="live_http")
    speech_duration = float(voiced_audio.size) / float(TARGET_SAMPLE_RATE)

    return {
        "success": True,
        "speech_detected": True,
        "duration": round(speech_duration, 2),
        "speech_ratio": round(speech_ratio, 3),
        "sample_rate": TARGET_SAMPLE_RATE,
        "detection": detection,
    }


@router.post("/live-detect")
async def live_detect(request: Request, file: UploadFile = File(...)):
    client_ip = request.client.host if request.client else "unknown"
    if not http_rate_limiter.allow(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many live detection requests. Please slow down.",
        )

    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio chunk provided.")

    chunks: list[bytes] = []
    total_bytes = 0
    try:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_LIVE_CHUNK_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Audio chunk exceeds maximum supported size (20 MB).",
                )
            chunks.append(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Audio chunk is empty.")

        raw_bytes = b"".join(chunks)
        del chunks
        return await asyncio.to_thread(_process_live_http_bytes, raw_bytes, file.filename)

    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Live HTTP detection error: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Live voice analysis failed due to an internal processing error.",
        )


@ws_router.websocket("/ws/live-detect")
async def live_detect_websocket(websocket: WebSocket):
    client_ip = websocket.client.host if websocket.client else "unknown"
    await websocket.accept()

    if not ws_live_limiter.acquire(client_ip):
        await websocket.send_json(
            {
                "type": "error",
                "fatal": True,
                "message": "Too many concurrent live detection streams. Close another tab and try again.",
            }
        )
        await websocket.close(code=4008, reason="Concurrent stream limit reached")
        return

    detector = get_detector()
    if not detector.ready:
        await websocket.send_json(
            {
                "type": "error",
                "fatal": True,
                "message": detector.load_error or "Voice detection model is unavailable.",
            }
        )
        await websocket.close(code=1011, reason="Detector unavailable")
        ws_live_limiter.release(client_ip)
        return

    session = LiveDetectionSession(
        detector,
        sample_rate=48000,
        channels=1,
        pcm_format="f32",
        debug_save_audio=os.getenv("SVB_DEBUG_SAVE_AUDIO", "false").strip().lower() in {"1", "true", "yes"},
    )

    async def safe_send(payload: dict) -> bool:
        try:
            await websocket.send_json(payload)
            return True
        except Exception:
            return False

    try:
        await safe_send(
            {
                "type": "ready",
                "session_id": session.session_id,
                "model": "DF-Arena 1B",
                "device": detector.device,
                "target_sample_rate": TARGET_SAMPLE_RATE,
                "min_voiced_seconds": session.config.min_voiced_seconds,
                "threshold": round(session.config.threshold * 100.0, 2),
                "window_seconds": session.config.window_seconds,
                "hop_seconds": session._live_hop_seconds,
                "live_contiguous_windows": session.config.live_contiguous_windows,
                "min_window_voiced_seconds": session.config.min_window_voiced_seconds,
                "enhancement_mode": session.config.enhancement_mode,
                "browser_dsp": session.config.browser_dsp,
            }
        )

        while True:
            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=WS_IDLE_TIMEOUT_SECONDS,
                )
            except asyncio.TimeoutError:
                await safe_send(
                    {
                        "type": "warning",
                        "message": "Stream idle watchdog timeout; closing cleanly.",
                    }
                )
                await websocket.close(code=1000, reason="Idle timeout")
                break

            if message["type"] == "websocket.disconnect":
                break

            # 1. Text JSON control frames
            text_data = message.get("text")
            if text_data is not None:
                if len(text_data.encode("utf-8")) > MAX_WS_FRAME_BYTES:
                    await safe_send({"type": "error", "fatal": True, "message": "Control frame exceeds 1 MB limit."})
                    await websocket.close(code=1009, reason="Message too big")
                    break
                try:
                    ctrl = json.loads(text_data)
                    msg_type = str(ctrl.get("type", "")).lower()

                    if msg_type == "config":
                        sr = int(ctrl.get("sample_rate", 48000))
                        ch = int(ctrl.get("channels", 1))
                        fmt = str(ctrl.get("format", "f32"))
                        dbg = ctrl.get("debug_save_audio")
                        amb = ctrl.get("ambient_noise_dbfs")
                        dev_lbl = ctrl.get("device_label")
                        trk_cfg = ctrl.get("track_settings")
                        session.reconfigure(
                            sample_rate=sr,
                            channels=ch,
                            pcm_format=fmt,
                            debug_save_audio=bool(dbg) if dbg is not None else None,
                            calibrated_noise_floor_dbfs=float(amb) if amb is not None else None,
                            device_label=str(dev_lbl) if dev_lbl is not None else None,
                            track_settings=trk_cfg if isinstance(trk_cfg, dict) else None,
                        )
                        await safe_send(
                            {
                                "type": "configured",
                                "session_id": session.session_id,
                                "sample_rate": session.input_sample_rate,
                                "channels": session.channels,
                                "format": session.pcm_format,
                                "min_voiced_seconds": session.config.min_voiced_seconds,
                                "window_seconds": session.config.window_seconds,
                                "hop_seconds": session._live_hop_seconds,
                                "live_contiguous_windows": session.config.live_contiguous_windows,
                                "min_window_voiced_seconds": session.config.min_window_voiced_seconds,
                                "threshold": round(session.config.threshold * 100.0, 2),
                                "enhancement_mode": session.config.enhancement_mode,
                                "ambient_noise_dbfs": session.calibrated_noise_floor_dbfs,
                            }
                        )
                    elif msg_type == "flush":
                        result = await asyncio.to_thread(session.evaluate, force_flush=True)
                        await safe_send(result)
                    elif msg_type == "reset":
                        session.reset()
                        await safe_send({"type": "reset_ack", "session_id": session.session_id})
                    elif msg_type == "ping":
                        await safe_send({"type": "pong", "ts": ctrl.get("ts")})
                    else:
                        await safe_send({"type": "warning", "message": f"Unknown control message type '{msg_type}'."})
                except Exception as ctrl_err:
                    # Bad control frame must never crash the stream
                    logger.warning("Bad live WS control frame (%s): %s", session.session_id, ctrl_err)
                    await safe_send({"type": "warning", "message": f"Ignored invalid control frame: {ctrl_err}"})
                continue

            # 2. Binary PCM audio frames
            audio_bytes = message.get("bytes")
            if audio_bytes is None:
                continue

            if len(audio_bytes) == 0:
                continue

            if len(audio_bytes) > MAX_WS_FRAME_BYTES:
                await safe_send({"type": "warning", "message": "Dropped oversized PCM frame (>1 MB)."})
                continue

            try:
                update = await asyncio.to_thread(session.push_pcm_bytes, audio_bytes)
                if update is not None:
                    await safe_send(update)
            except Exception as frame_err:
                # One bad chunk must NEVER kill the stream
                logger.warning("Live PCM frame error (%s): %s", session.session_id, frame_err)
                await safe_send(
                    {
                        "type": "warning",
                        "message": f"Recovered from malformed audio chunk: {frame_err}",
                    }
                )

    except WebSocketDisconnect:
        logger.info("Live detection client disconnected (%s).", session.session_id)
    except Exception as exc:
        logger.exception("Live detection WebSocket error (%s): %s", session.session_id, exc)
    finally:
        # Delete in-memory raw audio buffer immediately on disconnect (privacy guarantee)
        session.reset()
        ws_live_limiter.release(client_ip)
