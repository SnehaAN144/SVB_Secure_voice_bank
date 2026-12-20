import math

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000


def load_audio(file_path: str):
    """
    Load audio as a mono floating-point waveform
    at 16 kHz.

    Uses soundfile + polyphase resampling as a fast path
    (avoiding librosa's cold-start overhead on WAV/FLAC/OGG),
    falling back to librosa if needed.
    """

    try:
        audio, sample_rate = sf.read(file_path, dtype="float32", always_2d=False)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1, dtype=np.float32)

        if sample_rate != TARGET_SAMPLE_RATE and len(audio) > 0:
            gcd = math.gcd(int(sample_rate), TARGET_SAMPLE_RATE)
            up = TARGET_SAMPLE_RATE // gcd
            down = int(sample_rate) // gcd
            audio = resample_poly(audio, up, down).astype(np.float32)
            sample_rate = TARGET_SAMPLE_RATE
        else:
            audio = audio.astype(np.float32, copy=False)

        return audio, int(sample_rate)
    except Exception:
        import librosa

        audio, sample_rate = librosa.load(
            file_path,
            sr=TARGET_SAMPLE_RATE,
            mono=True,
        )

        audio = audio.astype(np.float32)

        return audio, sample_rate