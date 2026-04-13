"""Output audio track for sending audio to browser via WebRTC."""

import asyncio
import fractions
import time

from aiortc import MediaStreamTrack
from av import AudioFrame
import numpy as np


class OutputAudioTrack(MediaStreamTrack):
    """A MediaStreamTrack that outputs audio frames from a queue.

    This track receives PCM audio data (48kHz, mono, int16) and
    converts it to AudioFrames for WebRTC transmission.
    """

    kind = "audio"

    # Audio parameters
    SAMPLE_RATE = 48000
    CHANNELS = 1
    SAMPLES_PER_FRAME = 960  # 20ms at 48kHz
    # Pre-buffer before starting playback (100ms = 4800 samples)
    MIN_BUFFER_SAMPLES = 4800

    def __init__(self) -> None:
        super().__init__()
        self._queue: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self._start_time: float | None = None
        self._samples_sent: int = 0
        self._buffer: np.ndarray = np.array([], dtype=np.int16)
        self._playback_started: bool = False

    def push_samples(self, samples: np.ndarray) -> None:
        """Push PCM samples (int16, 48kHz) to the output queue."""
        if len(samples) > 0:
            try:
                self._queue.put_nowait(samples)
            except asyncio.QueueFull:
                pass  # Drop if queue is full

    async def recv(self) -> AudioFrame:
        """Receive the next audio frame to send to the browser.

        This method is called by aiortc to get the next frame.
        We need to deliver frames at a consistent rate (every 20ms).
        """
        if self._start_time is None:
            self._start_time = time.time()

        # Calculate expected timestamp based on samples sent
        pts = self._samples_sent
        time_base = fractions.Fraction(1, self.SAMPLE_RATE)

        # Calculate when this frame should be sent
        expected_time = self._start_time + (self._samples_sent / self.SAMPLE_RATE)
        now = time.time()

        # Wait if we're ahead of schedule
        if now < expected_time:
            await asyncio.sleep(expected_time - now)

        # Collect samples from queue
        while len(self._buffer) < self.SAMPLES_PER_FRAME:
            try:
                # Longer timeout to handle jitter
                samples = await asyncio.wait_for(self._queue.get(), timeout=0.02)
                self._buffer = np.concatenate([self._buffer, samples])
            except asyncio.TimeoutError:
                # No data available
                break

        # If playback hasn't started, wait for minimum buffer
        if not self._playback_started:
            if len(self._buffer) >= self.MIN_BUFFER_SAMPLES:
                self._playback_started = True
            else:
                # Output silence while buffering
                frame_samples = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.int16)
                frame = AudioFrame(format="s16", layout="mono", samples=self.SAMPLES_PER_FRAME)
                frame.sample_rate = self.SAMPLE_RATE
                frame.pts = pts
                frame.time_base = time_base
                frame.planes[0].update(frame_samples.tobytes())
                self._samples_sent += self.SAMPLES_PER_FRAME
                return frame

        # Extract frame samples
        if len(self._buffer) >= self.SAMPLES_PER_FRAME:
            frame_samples = self._buffer[:self.SAMPLES_PER_FRAME]
            self._buffer = self._buffer[self.SAMPLES_PER_FRAME:]
        else:
            # Pad with silence if not enough samples
            frame_samples = np.zeros(self.SAMPLES_PER_FRAME, dtype=np.int16)
            if len(self._buffer) > 0:
                frame_samples[:len(self._buffer)] = self._buffer
                self._buffer = np.array([], dtype=np.int16)

        # Create AudioFrame
        frame = AudioFrame(format="s16", layout="mono", samples=self.SAMPLES_PER_FRAME)
        frame.sample_rate = self.SAMPLE_RATE
        frame.pts = pts
        frame.time_base = time_base

        # Copy samples to frame
        frame.planes[0].update(frame_samples.tobytes())

        self._samples_sent += self.SAMPLES_PER_FRAME
        return frame

    def clear_buffer(self) -> None:
        """Clear the audio buffer (for interruption handling)."""
        self._buffer = np.array([], dtype=np.int16)
        self._playback_started = False  # Reset to allow pre-buffering again
        # Clear the queue
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
