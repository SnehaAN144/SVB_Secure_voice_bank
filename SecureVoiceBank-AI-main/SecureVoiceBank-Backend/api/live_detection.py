import asyncio
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
import torch

from fastapi import APIRouter, UploadFile, File, HTTPException

from audio.preprocessing import convert_to_wav
from utils.audio_utils import load_audio
from audio.vad import detect_speech
from models.shared import detector


router = APIRouter()

MAX_LIVE_CHUNK_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _process_live_detection(input_path: str, input_suffix: str):
    wav_path = None
    try:
        # Fast path for browser-generated PCM WAV chunks (avoids spawning ffmpeg every 4s).
        try:
            if input_suffix.lower() == ".wav":
                try:
                    sf.info(input_path)
                    audio, sample_rate = load_audio(input_path)
                except Exception:
                    wav_path = convert_to_wav(input_path)
                    audio, sample_rate = load_audio(wav_path)
            else:
                wav_path = convert_to_wav(input_path)
                audio, sample_rate = load_audio(wav_path)
        except Exception as decode_error:
            print("LIVE AUDIO DECODE ERROR:", decode_error)
            raise HTTPException(
                status_code=400,
                detail="Could not decode live audio chunk.",
            ) from decode_error

        if len(audio) == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio chunk is empty."
            )

        # --------------------------------------------------
        # Detect speech using Silero VAD
        # --------------------------------------------------
        speech_segments = detect_speech(
            torch.from_numpy(audio)
        )

        # No speech at all
        if not speech_segments:
            return {
                "success": True,
                "speech_detected": False,
                "message": "No speech detected."
            }

        # --------------------------------------------------
        # Extract ONLY the speech portions
        #
        # Silero returns timestamps in audio sample indexes.
        # We do NOT send trailing/leading silence to DF-Arena.
        # --------------------------------------------------
        speech_parts = []

        for segment in speech_segments:
            start = int(segment["start"])
            end = int(segment["end"])

            if end > start:
                speech_parts.append(
                    audio[start:end]
                )

        if not speech_parts:
            return {
                "success": True,
                "speech_detected": False,
                "message": "No usable speech detected."
            }

        # Combine all detected speech segments
        speech_audio = np.concatenate(speech_parts)

        # --------------------------------------------------
        # DF-Arena needs enough audio to analyze reliably.
        # Require at least 1 second of speech.
        # --------------------------------------------------
        if len(speech_audio) < sample_rate:
            return {
                "success": True,
                "speech_detected": False,
                "message": "Speech segment too short for reliable analysis."
            }

        # --------------------------------------------------
        # Run the SAME DF-Arena detector used by uploads,
        # but now on SPEECH ONLY.
        # --------------------------------------------------
        detection = detector.detect(speech_audio)

        # Actual speech duration, rather than the full
        # browser recording-window duration.
        speech_duration = len(speech_audio) / sample_rate

        return {
            "success": True,
            "speech_detected": True,
            "duration": round(speech_duration, 2),
            "sample_rate": sample_rate,
            "detection": detection
        }
    finally:
        if wav_path:
            Path(wav_path).unlink(missing_ok=True)


@router.post("/live-detect")
async def live_detect(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No audio chunk provided."
        )

    input_suffix = Path(file.filename).suffix or ".webm"

    temp_input = tempfile.NamedTemporaryFile(
        suffix=input_suffix,
        delete=False
    )

    input_path = temp_input.name

    try:
        total_bytes = 0
        while True:
            chunk = await file.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > MAX_LIVE_CHUNK_BYTES:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail="Audio chunk exceeds maximum supported size (20 MB)."
                )
            temp_input.write(chunk)

        temp_input.close()
        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio chunk is empty."
            )

        return await asyncio.to_thread(
            _process_live_detection,
            input_path,
            input_suffix,
        )

    except HTTPException:
        raise

    except Exception as error:
        print("LIVE DETECTION ERROR:", error)

        raise HTTPException(
            status_code=500,
            detail="Live voice analysis failed due to an internal processing error."
        )

    finally:
        if not temp_input.closed:
            temp_input.close()
        Path(input_path).unlink(missing_ok=True)