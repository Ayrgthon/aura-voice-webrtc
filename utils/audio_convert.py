"""Audio conversion utilities for WebRTC ↔ Gemini."""

import numpy as np
import soxr

# Sample rates
WEBRTC_SAMPLE_RATE = 48000  # aiortc default
GEMINI_INPUT_RATE = 16000
GEMINI_OUTPUT_RATE = 24000


class StreamingResampler:
    """Stateful resampler for streaming audio without discontinuities."""

    def __init__(self, in_rate: int, out_rate: int):
        self._in_rate = in_rate
        self._out_rate = out_rate
        self._resampler = soxr.ResampleStream(in_rate, out_rate, 1, dtype=np.float32)

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Process audio chunk maintaining state across calls."""
        if len(samples) == 0:
            return np.array([], dtype=np.float32)

        # Ensure float32 normalized input
        if samples.dtype == np.int16:
            samples = samples.astype(np.float32) / 32768.0
        elif samples.dtype != np.float32:
            samples = samples.astype(np.float32)

        # Resample with state
        return self._resampler.resample_chunk(samples)

    def reset(self):
        """Reset resampler state for new stream."""
        self._resampler = soxr.ResampleStream(
            self._in_rate, self._out_rate, 1, dtype=np.float32
        )


def webrtc_to_gemini(pcm_48k: np.ndarray) -> bytes:
    """Convert WebRTC audio (48kHz) to Gemini input format (16kHz PCM).

    NOTE: For streaming, use StreamingResampler instead to avoid discontinuities.

    Args:
        pcm_48k: numpy array of int16 samples at 48kHz

    Returns:
        bytes: PCM 16-bit at 16kHz
    """
    if len(pcm_48k) == 0:
        return b""

    # Normalize int16 to float32 range [-1.0, 1.0] for soxr
    samples = pcm_48k.astype(np.float32) / 32768.0

    # Resample 48kHz → 16kHz
    pcm_16k = soxr.resample(samples, WEBRTC_SAMPLE_RATE, GEMINI_INPUT_RATE)

    # Convert back to int16
    pcm_16k = np.clip(pcm_16k * 32768.0, -32768, 32767).astype(np.int16)

    return pcm_16k.tobytes()


def gemini_to_webrtc(pcm_24k: bytes) -> np.ndarray:
    """Convert Gemini output (24kHz PCM) to WebRTC format (48kHz).

    Args:
        pcm_24k: bytes of PCM 16-bit at 24kHz

    Returns:
        numpy array of int16 samples at 48kHz
    """
    if len(pcm_24k) == 0:
        return np.array([], dtype=np.int16)

    # Parse PCM bytes to int16
    samples = np.frombuffer(pcm_24k, dtype=np.int16)

    # Normalize int16 to float32 range [-1.0, 1.0] for soxr
    samples_float = samples.astype(np.float32) / 32768.0

    # Resample 24kHz → 48kHz
    pcm_48k = soxr.resample(samples_float, GEMINI_OUTPUT_RATE, WEBRTC_SAMPLE_RATE)

    # Convert back to int16
    pcm_48k = np.clip(pcm_48k * 32768.0, -32768, 32767).astype(np.int16)

    return pcm_48k


def calculate_audio_duration_ms(pcm_bytes: bytes, sample_rate: int, bytes_per_sample: int = 2) -> float:
    """Calculate duration of PCM audio in milliseconds."""
    if sample_rate <= 0:
        return 0.0
    num_samples = len(pcm_bytes) // bytes_per_sample
    return (num_samples / sample_rate) * 1000.0
