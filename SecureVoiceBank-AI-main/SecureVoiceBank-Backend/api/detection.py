import asyncio
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
import torch
from fastapi import APIRouter, UploadFile, File, HTTPException

from audio.preprocessing import convert_to_wav
from audio.vad import detect_speech
from utils.audio_utils import load_audio
from models.shared import detector


router = APIRouter()

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _process_upload_detection(input_path: str, input_suffix: str, filename: str):
    wav_path = None
    try:
        # Fast path for standard WAV files without spawning ffmpeg.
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
            print("UPLOAD AUDIO DECODE ERROR:", decode_error)
            raise HTTPException(
                status_code=400,
                detail=(
                    "Could not decode audio file. Please upload a valid, "
                    "uncorrupted WAV, MP3, M4A, FLAC, OGG, or AAC recording."
                ),
            ) from decode_error

        if len(audio) == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio file is empty."
            )

        # Detect speech regions using Silero VAD
        speech_segments = detect_speech(
            torch.from_numpy(audio)
        )

        if not speech_segments:
            return {
                "success": True,
                "filename": filename,
                "duration": round(len(audio) / sample_rate, 2),
                "sample_rate": sample_rate,
                "speech_detected": False,
                "message": "No speech detected."
            }

        # Extract speech-only portions
        speech_parts = []

        for segment in speech_segments:
            start = int(segment["start"])
            end = int(segment["end"])

            if end > start:
                speech_parts.append(audio[start:end])

        if not speech_parts:
            return {
                "success": True,
                "filename": filename,
                "duration": round(len(audio) / sample_rate, 2),
                "sample_rate": sample_rate,
                "speech_detected": False,
                "message": "No usable speech detected."
            }

        speech_audio = np.concatenate(speech_parts)

        # Require at least 1 second of speech
        if len(speech_audio) < sample_rate:
            return {
                "success": True,
                "filename": filename,
                "duration": round(len(audio) / sample_rate, 2),
                "sample_rate": sample_rate,
                "speech_detected": False,
                "message": "Speech segment too short for reliable analysis."
            }

        # Run DF-Arena only on speech audio
        detection = detector.detect(speech_audio)

        speech_duration = len(speech_audio) / sample_rate

        return {
            "success": True,
            "filename": filename,
            "duration": round(len(audio) / sample_rate, 2),
            "speech_duration": round(speech_duration, 2),
            "sample_rate": sample_rate,
            "speech_detected": True,
            "detection": detection
        }
    finally:
        if wav_path:
            Path(wav_path).unlink(missing_ok=True)


@router.post("/detect")
async def detect_voice(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No audio file provided.")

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
            if total_bytes > MAX_UPLOAD_BYTES:
                temp_input.close()
                raise HTTPException(
                    status_code=413,
                    detail="Audio file is too large. Maximum supported file size is 20 MB."
                )
            temp_input.write(chunk)

        temp_input.close()
        if total_bytes == 0:
            raise HTTPException(
                status_code=400,
                detail="Audio file is empty."
            )

        return await asyncio.to_thread(
            _process_upload_detection,
            input_path,
            input_suffix,
            file.filename,
        )

    except HTTPException:
        raise

    except Exception as error:
        print("UPLOAD DETECTION ERROR:", error)
        raise HTTPException(
            status_code=500,
            detail="Voice analysis failed due to an internal processing error."
        )

    finally:
        if not temp_input.closed:
            temp_input.close()
        Path(input_path).unlink(missing_ok=True)