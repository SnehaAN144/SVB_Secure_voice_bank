"""File upload voice deepfake detection endpoint (`POST /api/detect`).

Uses the exact same unified PyAV decoder, signal conditioner, Silero VAD,
sliding-window extractor, DF-Arena 1B scorer, and calibrated TemporalDecisionEngine
as the live microphone streaming path. Raw audio is decoded purely in memory and
never written to disk (unless debug mode is explicitly enabled).
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from api.rate_limit import http_rate_limiter
from audio.loader import AudioDecodeError, TARGET_SAMPLE_RATE, decode_audio_bytes
from audio.vad import extract_voiced_speech
from models.detector import MIN_WINDOW_SAMPLES
from models.shared import get_detector

logger = logging.getLogger("securevoicebank.api.detection")

router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _process_upload_bytes(raw_bytes: bytes, filename: str) -> dict:
    detector = get_detector()
    if not detector.ready:
        raise HTTPException(
            status_code=503,
            detail="Voice detection model is currently unavailable. Please retry shortly.",
        )

    try:
        audio_16k, meta = decode_audio_bytes(
            raw_bytes,
            filename=filename,
            target_sr=TARGET_SAMPLE_RATE,
            condition=True,
        )
    except AudioDecodeError as decode_error:
        logger.warning("Upload audio decode error (%s): %s", filename, decode_error)
        raise HTTPException(
            status_code=400,
            detail=(
                "Could not decode audio file. Please upload a valid, "
                "uncorrupted WAV, MP3, MPEG, M4A, FLAC, OGG, or AAC recording."
            ),
        ) from decode_error

    if audio_16k.size == 0:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    voiced_audio, speech_segments, speech_ratio = extract_voiced_speech(
        audio_16k, sample_rate=TARGET_SAMPLE_RATE
    )

    total_duration = round(float(audio_16k.size) / float(TARGET_SAMPLE_RATE), 2)
    if not speech_segments or voiced_audio.size == 0:
        return {
            "success": True,
            "filename": filename,
            "duration": total_duration,
            "sample_rate": TARGET_SAMPLE_RATE,
            "speech_detected": False,
            "message": "No speech detected.",
        }

    # Never score speech chunks shorter than 2.0 s (MIN_WINDOW_SAMPLES = 32,000)
    if voiced_audio.size < MIN_WINDOW_SAMPLES:
        return {
            "success": True,
            "filename": filename,
            "duration": total_duration,
            "speech_duration": round(float(voiced_audio.size) / float(TARGET_SAMPLE_RATE), 2),
            "sample_rate": TARGET_SAMPLE_RATE,
            "speech_detected": False,
            "message": "Speech segment too short for reliable analysis (minimum 2.0 seconds of voiced speech required).",
        }

    detection = detector.detect(
        voiced_audio,
        mode="upload",
        debug_tag=filename,
    )
    speech_duration = float(voiced_audio.size) / float(TARGET_SAMPLE_RATE)

    return {
        "success": True,
        "filename": filename,
        "duration": total_duration,
        "speech_duration": round(speech_duration, 2),
        "speech_ratio": round(speech_ratio, 3),
        "sample_rate": TARGET_SAMPLE_RATE,
        "original_sample_rate": meta.original_sample_rate,
        "original_channels": meta.original_channels,
        "codec": meta.codec,
        "speech_detected": True,
        "detection": detection,
    }


@router.post("/detect")
async def detect_voice(request: Request, file: UploadFile = File(...)):
    client_ip = request.client.host if request.client else "unknown"
    if not http_rate_limiter.allow(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Too many voice analysis requests. Please wait a moment and try again.",
        )

    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file provided.")

    chunks: list[bytes] = []
    total_bytes = 0
    try:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Audio file is too large. Maximum supported file size is 20 MB.",
                )
            chunks.append(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Audio file is empty.")

        raw_bytes = b"".join(chunks)
        del chunks  # free intermediate chunk buffers promptly

        return await asyncio.to_thread(_process_upload_bytes, raw_bytes, file.filename)

    except HTTPException:
        raise
    except Exception as error:
        logger.exception("Unexpected upload detection error: %s", error)
        raise HTTPException(
            status_code=500,
            detail="Voice analysis failed due to an internal processing error.",
        )
