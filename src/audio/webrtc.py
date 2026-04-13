"""WebRTC audio adapter implementing AudioSource protocol."""

import asyncio

from aiortc import MediaStreamTrack
import numpy as np

from src.audio.output_track import OutputAudioTrack
from utils.audio_convert import gemini_to_webrtc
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
    # Frame: 960 samples/ch * 2ch = 1920 interleaved → 320 samples after ÷6
    GEMINI_CHUNK_SIZE = 640

    def __init__(self) -> None:
        self._input_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=25)  # 25 * 20ms = 500ms max buffer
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
        frame_count = 0
        max_seen = 0
        dropped_chunks = 0

        try:
            while self._connected and self._input_track:
                try:
                    frame = await self._input_track.recv()

                    # Full frame diagnostics for first 3 frames
                    if frame_count < 3:
                        slog(f"Frame {frame_count} RAW: "
                             f"sample_rate={frame.sample_rate}, "
                             f"channels={frame.layout.channels}, "
                             f"format={frame.format.name}, "
                             f"samples={frame.samples}, "
                             f"pts={frame.pts}, "
                             f"time_base={frame.time_base}")

                    # Convert AudioFrame to numpy array
                    samples = frame.to_ndarray()

                    # Detailed debug for first frames
                    if frame_count < 3:
                        flat = samples.flatten()
                        non_zero = np.count_nonzero(flat)
                        slog(f"Frame {frame_count} NUMPY: "
                             f"shape={samples.shape}, dtype={samples.dtype}, "
                             f"min={flat.min()}, max={flat.max()}, "
                             f"non_zero={non_zero}/{len(flat)}, "
                             f"first_20={flat[0:20].tolist()}")

                    # Debug logging for loud frames
                    abs_max = np.abs(samples).max()
                    if abs_max > max_seen:
                        max_seen = abs_max
                        if frame_count >= 3 and abs_max > 1000:
                            flat = samples.flatten()
                            slog(f"Frame {frame_count} LOUD: abs_max={abs_max:.0f}, "
                                 f"first_10={flat[0:10].tolist()}")
                    frame_count += 1

                    if samples.ndim > 1:
                        samples = samples[0]

                    # Handle different audio formats
                    if samples.dtype in (np.float32, np.float64):
                        samples = (samples * 32768.0).clip(-32768, 32767).astype(np.int16)
                    elif samples.dtype != np.int16:
                        samples = samples.astype(np.int16)

                    # Handle stereo: interleaved L,R,L,R...
                    # samples=960 per channel, 1920 total interleaved
                    # Take every 6th sample: stereo->mono (÷2) + 48k->16k (÷3)
                    # Result: 1920/6 = 320 samples at 16kHz (20ms)
                    samples_16k = samples[::6].copy()
                    chunk_bytes = samples_16k.astype(np.int16).tobytes()

                    # Log chunk being sent for first frame
                    if frame_count == 1:
                        slog(f"CHUNK TO GEMINI: len={len(chunk_bytes)} bytes, "
                             f"samples={len(samples_16k)}, "
                             f"duration_ms={len(samples_16k)/16:.1f}, "
                             f"original_interleaved={len(samples)}")

                    if self._input_queue.full():
                        dropped_chunks += 1
                        if dropped_chunks % 10 == 1:
                            slog(f"WARNING: Queue full, dropped {dropped_chunks} chunks")
                    else:
                        self._input_queue.put_nowait(chunk_bytes)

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
        """Clear pending audio on both input and output (AudioSource protocol)."""
        self._interrupted = True
        self._output_track.clear_buffer()
        # Also clear input queue to discard old audio
        self._clear_input_queue()

    def _clear_input_queue(self) -> None:
        """Discard all pending input audio."""
        cleared = 0
        while not self._input_queue.empty():
            try:
                self._input_queue.get_nowait()
                cleared += 1
            except asyncio.QueueEmpty:
                break
        if cleared > 0:
            slog(f"Cleared {cleared} chunks from input queue")

    def resume(self) -> None:
        """Resume audio playback (AudioSource protocol)."""
        self._interrupted = False
