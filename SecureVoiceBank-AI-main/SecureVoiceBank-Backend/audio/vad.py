import threading
import torch
from silero_vad import load_silero_vad, get_speech_timestamps


# Load the VAD model once when the backend starts.
model = load_silero_vad()
_vad_lock = threading.Lock()


def detect_speech(audio: torch.Tensor):
    """
    Detect speech regions in a 16 kHz audio waveform.

    Returns a list of speech segments containing
    start and end sample positions.
    """

    # Silero VAD holds mutable RNN state internally and resets it per call,
    # so serialize calls across worker threads for thread safety.
    with _vad_lock, torch.inference_mode():
        speech_timestamps = get_speech_timestamps(
            audio,
            model,
            sampling_rate=16000,
        )

    return speech_timestamps