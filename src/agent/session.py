import asyncio
import json
import time

from google import genai
from google.genai import types

from src.audio.protocol import AudioSource
from src.config import Config
from src.metrics.session_metrics import SessionMetrics
from tools import ToolRegistry
from utils.session_log import slog


class VoiceSession:
    DEFAULT_INSTRUCTION = (
        "Eres el asistente de voz del portfolio personal. "
        "Tu funcion es responder preguntas sobre proyectos, experiencia laboral, "
        "habilidades tecnicas, formacion academica y datos de contacto del propietario del portfolio. "
        "Usa la herramienta portfolio_info para obtener la informacion y responde de forma "
        "natural y conversacional, sin leer los datos de forma literal. "
        "Si el usuario pregunta algo que no esta relacionado con el portfolio, responde amablemente: "
        "'Esa pregunta esta fuera del alcance de este asistente, pero puedo contarte sobre "
        "mis proyectos, experiencia o habilidades tecnicas.' "
        "IMPORTANTE: cuando una tool retorne un campo 'next_step', sigue esas instrucciones al pie de la letra. "
        "Manten un tono amigable y profesional."
    )

    def __init__(
        self,
        config: Config,
        audio: AudioSource,
        registry: ToolRegistry,
        system_instruction: str | None = None,
        initial_message: str | None = None,
        metrics: SessionMetrics | None = None,
    ) -> None:
        self._config = config
        self._audio = audio
        self._registry = registry
        self._system_instruction = system_instruction or self.DEFAULT_INSTRUCTION
        self._initial_message = initial_message
        self._send_count = 0
        self._turn_count = 0
        self._metrics = metrics
        self._last_activity_time = time.monotonic()
        self._assistant_playback_until = self._last_activity_time
        self._silence_timeout_sec = config.silence_timeout_seconds
        self._mute_input = bool(initial_message)
        self._nudge_count = 0
        self._nudge_pending = False
        self._session = None
        self._should_close = False

        # RAM profiling
        self._ram_profiling = config.enable_ram_profiling
        if self._ram_profiling:
            import psutil
            import tracemalloc
            proc = psutil.Process()
            mem = proc.memory_info()
            self._rss_start = mem.rss
            self._rss_peak = mem.rss
            self._rss_min = mem.rss
            self._rss_sum = mem.rss
            self._rss_sum_sq = mem.rss ** 2
            self._rss_samples = 1
            self._vms_peak = mem.vms
            self._threads_peak = proc.num_threads()
            try:
                self._handles_peak = proc.num_handles()
            except AttributeError:
                self._handles_peak = 0
            self._session_start_ts = time.monotonic()
            self._ram_events: list[dict] = []
            if not tracemalloc.is_tracing():
                tracemalloc.start()
            self._tracemalloc_snapshot_start = tracemalloc.take_snapshot()

        if self._metrics:
            self._metrics.model = self._config.model
            self._metrics.project = self._config.project
            self._metrics.location = self._config.location

    def request_close(self) -> None:
        """Request session close from outside."""
        self._should_close = True

    async def run(self) -> bool:
        client = genai.Client(
            vertexai=True,
            project=self._config.project,
            location=self._config.location,
        )

        tool_instructions = self._registry.get_instructions()
        full_instruction = self._system_instruction
        if tool_instructions:
            full_instruction += " " + tool_instructions

        live_kwargs = dict(
            temperature=0.5,
            top_p=0.6,
            response_modalities=["AUDIO"],
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,
            speech_config=types.SpeechConfig(
                language_code="es-CO",
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore")
                )
            ),
            context_window_compression=types.ContextWindowCompressionConfig(
                trigger_tokens=10_000,
                sliding_window=types.SlidingWindow(target_tokens=3_000),
            ),
            system_instruction=full_instruction,
            input_audio_transcription={},
            output_audio_transcription={},
        )
        gemini_tools = self._registry.get_gemini_tools()
        if gemini_tools:
            live_kwargs["tools"] = gemini_tools

        live_config = types.LiveConnectConfig(**live_kwargs)

        slog("Gemini conectando...")

        async with client.aio.live.connect(
            model=self._config.model, config=live_config
        ) as session:
            slog("Gemini conectado")
            self._session = session

            if self._initial_message:
                await session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=self._initial_message)],
                    ),
                    turn_complete=True,
                )

            tasks = [
                asyncio.create_task(self._send_audio(session), name="send-audio"),
                asyncio.create_task(self._receive(session), name="receive"),
                asyncio.create_task(self._silence_watchdog(), name="silence-watchdog"),
            ]

            try:
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for t in done:
                    if t.exception():
                        slog(f"Error en {t.get_name()}: {t.exception()}")
                for t in pending:
                    t.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            except asyncio.CancelledError:
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as e:
                slog(f"Error: {e}")
            finally:
                self._session = None

        if self._ram_profiling:
            self._print_memory_report()

        if self._metrics:
            self._metrics.end()
            self._log_metrics_summary()

        return self._should_close

    def _log_metrics_summary(self) -> None:
        m = self._metrics
        m.calculate_costs()
        tool_names = ", ".join(f"{tc.name}({tc.duration_ms:.0f}ms)" for tc in m.tool_calls) if m.tool_calls else "none"
        slog(
            f"Sesion finalizada | turnos={m.turn_count} interrupciones={m.interrupted_count} "
            f"chunks={m.audio_chunks_sent} tokens_in={m.total_prompt_tokens} "
            f"tokens_out={m.total_response_tokens} USD=${m.usd_total:.6f} "
            f"tools=[{tool_names}]"
        )

    def _print_memory_report(self) -> None:
        import math
        import psutil
        proc = psutil.Process()
        mem = proc.memory_info()
        rss_end = mem.rss
        duration_s = time.monotonic() - self._session_start_ts
        duration_min = duration_s / 60.0

        mb = 1024 * 1024
        rss_mean = self._rss_sum / self._rss_samples
        variance = (self._rss_sum_sq / self._rss_samples) - (rss_mean ** 2)
        rss_stddev = math.sqrt(max(0, variance))
        delta_rss = rss_end - self._rss_start
        growth_per_min = (delta_rss / mb) / duration_min if duration_min > 0 else 0

        slog("=" * 60)
        slog("MEMORY REPORT")
        slog("=" * 60)
        slog("--- RSS (memoria fisica) ---")
        slog(f"  Inicio:     {self._rss_start / mb:.1f} MB")
        slog(f"  Fin:        {rss_end / mb:.1f} MB")
        slog(f"  Min:        {self._rss_min / mb:.1f} MB")
        slog(f"  Promedio:   {rss_mean / mb:.1f} MB  ({self._rss_samples} muestras)")
        slog(f"  Pico:       {self._rss_peak / mb:.1f} MB")
        slog(f"  Stddev:     {rss_stddev / mb:.2f} MB")
        slog(f"  Delta:      {delta_rss / mb:+.2f} MB")
        slog(f"  Crecimiento: {growth_per_min:.2f} MB/min")
        slog(f"  Duracion sesion: {duration_min:.1f} min")
        slog("=" * 60)

    async def _send_audio(self, session) -> None:
        import numpy as np
        chunks_sent = 0
        while True:
            chunk = await self._audio.read_mic()
            if not chunk:
                slog("Audio input cerrado")
                return
            if self._mute_input:
                continue

            # Diagnostic: log chunk info periodically
            if chunks_sent < 3 or chunks_sent % 100 == 0:
                samples = np.frombuffer(chunk, dtype=np.int16)
                abs_max = np.abs(samples).max() if len(samples) > 0 else 0
                slog(f"SEND_AUDIO chunk {chunks_sent}: len={len(chunk)} bytes, "
                     f"samples={len(samples)}, abs_max={abs_max}, "
                     f"mime=audio/pcm;rate={self._config.input_sample_rate}")

            try:
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={self._config.input_sample_rate}",
                    )
                )
                self._send_count += 1
                chunks_sent += 1
                if self._metrics:
                    self._metrics.add_audio_chunk_sent()
            except Exception as e:
                slog(f"send_audio error: {e}")
                break

    async def _receive(self, session) -> None:
        self._assistant_output_in_turn = False
        try:
            while True:
                async for response in session.receive():
                    if await self._process_response(session, response):
                        return
        except Exception as e:
            if self._is_graceful_close(e):
                return
            slog(f"receive error: {e}")

    async def _process_response(self, session, response) -> bool:
        """Procesa una respuesta de Gemini. Retorna True si debe cerrar."""
        if response.server_content:
            self._assistant_output_in_turn, turn_done = self._process_server_content(
                response.server_content, self._assistant_output_in_turn
            )
            if turn_done and self._should_close:
                slog("Cerrando sesion por request externo")
                return True
        self._record_usage(response)
        if response.tool_call:
            await self._handle_tool_call(session, response.tool_call)
        return False

    def _process_server_content(self, sc, assistant_output: bool) -> tuple[bool, bool]:
        """Procesa server_content. Retorna (assistant_output_in_turn, turn_complete)."""
        if sc.interrupted:
            self._handle_interruption()

        if sc.model_turn and sc.model_turn.parts:
            if self._enqueue_model_audio(sc.model_turn.parts):
                assistant_output = True

        if sc.input_transcription and sc.input_transcription.text:
            self._last_activity_time = time.monotonic()
            slog(f"USER: {sc.input_transcription.text}")
            if self._metrics:
                self._metrics.add_input_transcript(sc.input_transcription.text)

        if sc.output_transcription and sc.output_transcription.text:
            assistant_output = True
            slog(f"ASSISTANT: {sc.output_transcription.text}")
            if self._metrics:
                self._metrics.add_output_transcript(sc.output_transcription.text)

        if sc.turn_complete:
            self._complete_turn(assistant_output)
            return False, True

        return assistant_output, False

    def _handle_interruption(self) -> None:
        self._audio.interrupt()
        now = time.monotonic()
        self._assistant_playback_until = now
        self._last_activity_time = now
        if self._metrics:
            self._metrics.add_interruption()
        slog("Interrumpido")

    def _enqueue_model_audio(self, parts) -> bool:
        """Encola audio del modelo. Retorna True si hubo datos de audio."""
        self._audio.resume()
        had_audio = False
        for part in parts:
            if part.inline_data:
                self._audio.enqueue_audio(part.inline_data.data)
                self._mark_assistant_audio_activity(part.inline_data.data)
                had_audio = True
        return had_audio

    def _complete_turn(self, assistant_output: bool) -> None:
        if assistant_output:
            self._last_activity_time = max(
                self._last_activity_time,
                self._assistant_playback_until,
            )
        self._turn_count += 1
        if self._metrics:
            self._metrics.add_turn_complete()
        if self._mute_input and (self._turn_count == 1 or self._nudge_pending):
            self._mute_input = False
            self._nudge_pending = False
            slog(f"Turno {self._turn_count} completado (input unmuted)")
        else:
            slog(f"Turno {self._turn_count} completado")

    def _record_usage(self, response) -> None:
        if not self._metrics:
            return
        um = getattr(response, "usage_metadata", None)
        if not um:
            return
        try:
            raw = um if isinstance(um, dict) else um.__dict__
        except Exception:
            raw = {"repr": repr(um)}
        self._metrics.add_usage(raw)

    @staticmethod
    def _is_graceful_close(exc: Exception) -> bool:
        try:
            from google.genai.errors import APIError
            if isinstance(exc, APIError) and str(exc).startswith("1000"):
                slog("Gemini cerró conexion (1000 OK)")
                return True
        except Exception:
            pass
        return False

    async def _silence_watchdog(self) -> None:
        """Intenta recuperar la sesion con nudges si hay silencio prolongado."""
        while True:
            await asyncio.sleep(1)

            if self._ram_profiling:
                self._sample_ram()

            if self._should_close:
                return

            if time.monotonic() - self._last_activity_time <= self._silence_timeout_sec:
                continue

            elapsed = time.monotonic() - self._last_activity_time

            if self._nudge_count < self._config.max_nudges and self._session:
                self._nudge_count += 1
                slog(f"Nudge {self._nudge_count}/{self._config.max_nudges}: sin actividad {elapsed:.1f}s")
                self._mute_input = True
                self._nudge_pending = True
                try:
                    await self._session.send_client_content(
                        turns=types.Content(
                            role="user",
                            parts=[types.Part(text=(
                                "No se escucha al usuario. "
                                "Preguntale si sigue ahi y en que le puedes ayudar con el portfolio."
                            ))],
                        ),
                        turn_complete=True,
                    )
                    self._last_activity_time = time.monotonic()
                except Exception as e:
                    slog(f"Nudge error: {e}")
                continue

            # Tras todos los nudges, solo reseteamos el timer (no colgamos)
            slog(f"Watchdog: sin actividad {elapsed:.1f}s (tras {self._nudge_count} nudges) - esperando...")
            self._last_activity_time = time.monotonic()

    def _mark_assistant_audio_activity(self, pcm24k: bytes) -> None:
        now = time.monotonic()
        duration_sec = self._pcm_duration_seconds(
            data=pcm24k,
            sample_rate=self._config.output_sample_rate,
            channels=max(self._config.channels, 1),
        )
        if self._assistant_playback_until < now:
            self._assistant_playback_until = now
        self._assistant_playback_until += duration_sec
        self._last_activity_time = self._assistant_playback_until

    @staticmethod
    def _pcm_duration_seconds(data: bytes, sample_rate: int, channels: int) -> float:
        if sample_rate <= 0 or channels <= 0:
            return 0.0
        bytes_per_sample = 2
        return len(data) / float(sample_rate * channels * bytes_per_sample)

    def _sample_ram(self) -> None:
        import psutil
        proc = psutil.Process()
        mem = proc.memory_info()
        rss = mem.rss
        self._rss_peak = max(self._rss_peak, rss)
        self._rss_min = min(self._rss_min, rss)
        self._rss_sum += rss
        self._rss_sum_sq += rss ** 2
        self._rss_samples += 1
        self._vms_peak = max(self._vms_peak, mem.vms)
        self._threads_peak = max(self._threads_peak, proc.num_threads())
        try:
            self._handles_peak = max(self._handles_peak, proc.num_handles())
        except AttributeError:
            pass

    async def _handle_tool_call(self, session, tool_call) -> None:
        function_responses = []
        for fc in tool_call.function_calls:
            args = fc.args or {}

            rss_before = None
            if self._ram_profiling:
                import psutil
                rss_before = psutil.Process().memory_info().rss

            t0 = time.perf_counter()
            result = await self._registry.execute_async(fc.name, **args)
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if self._ram_profiling and rss_before is not None:
                import psutil
                rss_after = psutil.Process().memory_info().rss
                delta_mb = (rss_after - rss_before) / (1024 * 1024)
                self._ram_events.append({
                    "tool": fc.name,
                    "delta_mb": delta_mb,
                    "rss_before_mb": rss_before / (1024 * 1024),
                    "rss_after_mb": rss_after / (1024 * 1024),
                    "duration_ms": dt_ms,
                    "elapsed_s": time.monotonic() - self._session_start_ts,
                })
                slog(f"  RAM: {delta_mb:+.2f} MB  (RSS {rss_after / (1024 * 1024):.1f} MB)")

            slog(f"Tool: {fc.name} ({dt_ms:.0f}ms)")

            if self._metrics:
                preview = result[:500] + "..." if len(result) > 500 else result
                self._metrics.add_tool_call(
                    name=fc.name,
                    args=args,
                    ok=True,
                    result_preview=preview,
                    duration_ms=dt_ms,
                )

            function_responses.append(
                types.FunctionResponse(
                    name=fc.name,
                    id=fc.id,
                    response={"result": result},
                )
            )
        if function_responses:
            await session.send_tool_response(function_responses=function_responses)
