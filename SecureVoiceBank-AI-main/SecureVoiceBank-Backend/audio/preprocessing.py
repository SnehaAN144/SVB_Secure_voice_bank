import shutil
import subprocess
import sys
from pathlib import Path
import tempfile


def _resolve_ffmpeg() -> str:
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    env_ffmpeg = Path(sys.executable).resolve().parent / "ffmpeg"
    if env_ffmpeg.exists():
        return str(env_ffmpeg)

    return "ffmpeg"


def convert_to_wav(input_path: str) -> str:
    """
    Convert an input audio file to:
    - WAV
    - mono
    - 16 kHz
    - PCM 16-bit
    """

    input_path = Path(input_path)

    output_file = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )
    output_path = output_file.name
    output_file.close()

    command = [
        _resolve_ffmpeg(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        output_path,
    ]

    try:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        Path(output_path).unlink(missing_ok=True)
        stderr_text = (error.stderr or b"").decode("utf-8", errors="ignore").strip()
        raise RuntimeError(
            f"ffmpeg audio conversion failed: {stderr_text or error}"
        ) from error
    except Exception:
        Path(output_path).unlink(missing_ok=True)
        raise

    return output_path