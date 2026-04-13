"""WebRTC audio adapter implementing AudioSource protocol."""

import asyncio

from aiortc import MediaStreamTrack
import numpy as np

from src.audio.output_track import OutputAudioTrack
from utils.audio_convert import webrtc_to_gemini, gemini_to_webrtc
from utils.session_log import slog


class WebRTCAudioAdapter:
    """Bridges WebRTC audio tracks with VoiceSession.

    Implements the AudioSource protocol:
    - read_mic(): Returns PCM 16kHz bytes from browser's audio track
    - enqueue_audio(): Sends PCM 24kHz bytes to browser via output track
    - interrupt(): Clears pending audio
    - resume(): Resumes audio playback

    Audio flow:
    - Input: Browser (Opus 48kHz) → aiortc (PCM 48kHz) → resample → Gemini (PCM 16kHz)
    - Output: Gemini (PCM 24kHz) → resample → aiortc (PCM 48kHz) → Browser (Opus 48kHz)
    """

    # Target chunk size for Gemini (20ms at 16kHz = 640 bytes)
    GEMINI_CHUNK_SIZE = 640

    def __init__(self) -> None:
        self._input_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=100)
        self._output_track = OutputAudioTrack()
        self._input_track: MediaStreamTrack | None = None
        self._interrupted = False
        self._connected = True
        self._receive_task: asyncio.Task | None = None

    @property
    def output_track(self) -> OutputAudioTrack:
        """Get the output track to add to RTCPeerConnection."""
        return self._output_track

    def set_input_track(self, track: MediaStreamTrack) -> None:
        """Set the input audio track from the browser."""
        self._input_track = track

    async def start_receiving(self) -> None:
        """Start receiving audio from the input track."""
        if self._input_track is None:
            slog("No input track set")
            return

        self._receive_task = asyncio.create_task(self._receive_loop())

    async def stop(self) -> None:
        """Stop receiving and clean up."""
        self._connected = False
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass

    async def _receive_loop(self) -> None:
        """Continuously receive audio from the input track and queue it."""
        buffer = np.array([], dtype=np.int16)

        try:
            while self._connected and self._input_track:
                try:
                    frame = await self._input_track.recv()

                    # Convert AudioFrame to numpy array
                    # frame.to_ndarray() returns shape (channels, samples)
                    samples = frame.to_ndarray()
                    if samples.ndim > 1:
                        samples = samples[0]  # Take first channel if stereo
                    samples = samples.astype(np.int16)

                    # Accumulate in buffer
                    buffer = np.concatenate([buffer, samples])

                    # Convert to Gemini format when we have enough
                    # We want to send ~20ms chunks (960 samples at 48kHz → 320 samples at 16kHz)
                    while len(buffer) >= 960:
                        chunk_48k = buffer[:960]
                        buffer = buffer[960:]

                        # Convert 48kHz → 16kHz
                        chunk_16k = webrtc_to_gemini(chunk_48k)

                        if len(chunk_16k) > 0 and not self._input_queue.full():
                            self._input_queue.put_nowait(chunk_16k)

                except Exception as e:
                    if "MediaStreamError" in str(type(e).__name__):
                        slog("Input track ended")
                        break
                    slog(f"Receive error: {e}")
                    break

        except asyncio.CancelledError:
            pass
        finally:
            # Signal end of audio
            try:
                self._input_queue.put_nowait(b"")
            except asyncio.QueueFull:
                pass

    async def read_mic(self) -> bytes:
        """Read audio from browser (AudioSource protocol).

        Returns:
            PCM 16kHz bytes for Gemini, or empty bytes if disconnected.
        """
        if not self._connected:
            return b""

        try:
            chunk = await asyncio.wait_for(self._input_queue.get(), timeout=1.0)
            return chunk
        except asyncio.TimeoutError:
            # Return silence if no audio available
            return b"\x00" * self.GEMINI_CHUNK_SIZE

    def enqueue_audio(self, data: bytes) -> None:
        """Send audio to browser via output track (AudioSource protocol).

        Args:
            data: PCM 24kHz bytes from Gemini
        """
        if self._interrupted or not self._connected:
            return

        if len(data) == 0:
            return

        # Convert 24kHz → 48kHz for WebRTC
        samples_48k = gemini_to_webrtc(data)

        if len(samples_48k) > 0:
            self._output_track.push_samples(samples_48k)

    def interrupt(self) -> None:
        """Clear pending audio (AudioSource protocol)."""
        self._interrupted = True
        self._output_track.clear_buffer()

    def resume(self) -> None:
        """Resume audio playback (AudioSource protocol)."""
        self._interrupted = False
