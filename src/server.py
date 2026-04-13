"""FastAPI server for Portfolio Voice Assistant with WebRTC."""

import asyncio
import uuid

from aiortc import RTCPeerConnection, RTCSessionDescription, RTCConfiguration, RTCIceServer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agent.session import VoiceSession
from src.audio.webrtc import WebRTCAudioAdapter
from src.config import Config
from src.metrics.session_metrics import SessionMetrics
from src.session_manager import SessionManager
from tools import ToolRegistry
from utils.session_log import set_session_id, slog


# Track active peer connections
_peer_connections: dict[str, RTCPeerConnection] = {}
_voice_sessions: dict[str, asyncio.Task] = {}


class OfferRequest(BaseModel):
    sdp: str
    type: str


class OfferResponse(BaseModel):
    sdp: str
    type: str
    session_id: str


def _get_rtc_config(config: Config) -> RTCConfiguration:
    """Build RTCConfiguration with Cloudflare TURN servers."""
    ice_servers = [
        RTCIceServer(urls=["stun:stun.cloudflare.com:3478"]),
    ]

    # Add TURN server if credentials are configured
    if config.cloudflare_turn_username and config.cloudflare_turn_credential:
        ice_servers.append(
            RTCIceServer(
                urls=[
                    "turn:turn.cloudflare.com:3478?transport=udp",
                    "turn:turn.cloudflare.com:3478?transport=tcp",
                    "turns:turn.cloudflare.com:5349?transport=tcp",
                ],
                username=config.cloudflare_turn_username,
                credential=config.cloudflare_turn_credential,
            )
        )

    return RTCConfiguration(iceServers=ice_servers)


def create_app() -> FastAPI:
    config = Config.from_env()
    manager = SessionManager()

    app = FastAPI(
        title="Portfolio Voice Assistant",
        description="Real-time voice assistant for portfolio using Gemini Live API and WebRTC",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Adjust for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health():
        return {
            "status": "healthy",
            "active_sessions": manager.active_sessions,
            "max_sessions": config.max_concurrent_sessions,
        }

    @app.get("/")
    async def root():
        return {
            "name": config.portfolio_name,
            "status": "ready",
            "endpoints": {
                "offer": "POST /offer - WebRTC signaling",
                "health": "GET /health - Server status",
            },
        }

    @app.get("/ice-config")
    async def ice_config():
        """Return ICE server configuration for the browser."""
        servers = [
            {"urls": ["stun:stun.cloudflare.com:3478"]},
        ]

        if config.cloudflare_turn_username and config.cloudflare_turn_credential:
            servers.append({
                "urls": [
                    "turn:turn.cloudflare.com:3478?transport=udp",
                    "turn:turn.cloudflare.com:3478?transport=tcp",
                    "turns:turn.cloudflare.com:5349?transport=tcp",
                ],
                "username": config.cloudflare_turn_username,
                "credential": config.cloudflare_turn_credential,
            })

        return {"iceServers": servers}

    @app.post("/offer", response_model=OfferResponse)
    async def handle_offer(request: OfferRequest):
        """Handle WebRTC offer from browser and return answer."""

        # Check capacity
        if manager.active_sessions >= config.max_concurrent_sessions:
            raise HTTPException(
                status_code=503,
                detail="Server at capacity. Please try again later.",
            )

        session_id = str(uuid.uuid4())
        set_session_id(session_id)
        slog("Nueva conexion WebRTC")

        # Create peer connection
        rtc_config = _get_rtc_config(config)
        pc = RTCPeerConnection(configuration=rtc_config)
        _peer_connections[session_id] = pc

        # Create audio adapter
        adapter = WebRTCAudioAdapter()

        # Add output track to peer connection
        pc.addTrack(adapter.output_track)

        @pc.on("connectionstatechange")
        async def on_connection_state_change():
            slog(f"Connection state: {pc.connectionState}")
            if pc.connectionState in ("failed", "closed", "disconnected"):
                await _cleanup_session(session_id, manager)

        @pc.on("track")
        async def on_track(track):
            slog(f"Track received: kind={track.kind}, id={track.id}")
            if track.kind == "audio":
                # Log codec info from the track
                slog(f"Audio track details: readyState={track.readyState}")

                adapter.set_input_track(track)
                await adapter.start_receiving()

                # Start voice session
                manager.session_started()
                metrics = SessionMetrics(session_id=session_id)

                registry = ToolRegistry(timeout_seconds=config.tool_timeout_seconds)
                registry.discover(config)

                voice_session = VoiceSession(
                    config=config,
                    audio=adapter,
                    registry=registry,
                    initial_message=(
                        f"Hola! Soy el asistente de voz del portfolio de {config.portfolio_name}. "
                        "Puedes preguntarme sobre proyectos, experiencia o habilidades. "
                        "En que te puedo ayudar?"
                    ),
                    metrics=metrics,
                )

                # Run voice session in background
                task = asyncio.create_task(
                    _run_voice_session(session_id, voice_session, adapter, pc, manager)
                )
                _voice_sessions[session_id] = task

            @track.on("ended")
            async def on_track_ended():
                slog(f"Track {track.kind} ended")
                await _cleanup_session(session_id, manager)

        # Process offer
        offer = RTCSessionDescription(sdp=request.sdp, type=request.type)
        await pc.setRemoteDescription(offer)

        # Log audio codec from SDP
        sdp_lines = request.sdp.split('\n')
        audio_codecs = [l for l in sdp_lines if 'opus' in l.lower() or 'a=rtpmap' in l.lower()]
        slog(f"SDP audio info: {audio_codecs[:5]}")

        # Create answer
        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        slog("WebRTC answer created")

        return OfferResponse(
            sdp=pc.localDescription.sdp,
            type=pc.localDescription.type,
            session_id=session_id,
        )

    @app.post("/hangup/{session_id}")
    async def hangup(session_id: str):
        """End a voice session."""
        if session_id in _peer_connections:
            await _cleanup_session(session_id, manager)
            return {"status": "ok", "message": "Session ended"}
        raise HTTPException(status_code=404, detail="Session not found")

    @app.on_event("shutdown")
    async def on_shutdown():
        """Clean up all connections on shutdown."""
        slog("Server shutdown - cleaning up connections")
        session_ids = list(_peer_connections.keys())
        for session_id in session_ids:
            await _cleanup_session(session_id, manager)

    return app


async def _run_voice_session(
    session_id: str,
    voice_session: VoiceSession,
    adapter: WebRTCAudioAdapter,
    pc: RTCPeerConnection,
    manager: SessionManager,
) -> None:
    """Run the voice session and handle completion."""
    set_session_id(session_id)
    try:
        await voice_session.run()
    except Exception as e:
        slog(f"Voice session error: {e}")
    finally:
        await _cleanup_session(session_id, manager)


async def _cleanup_session(session_id: str, manager: SessionManager) -> None:
    """Clean up a session's resources."""
    set_session_id(session_id)

    # Cancel voice session task
    if session_id in _voice_sessions:
        task = _voice_sessions.pop(session_id)
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # Close peer connection
    if session_id in _peer_connections:
        pc = _peer_connections.pop(session_id)
        if pc.connectionState not in ("closed", "failed"):
            await pc.close()
        manager.session_ended()
        slog("Session cleaned up")
