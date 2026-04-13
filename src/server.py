"""FastAPI server for Portfolio Voice Assistant.

Phase 1: Basic server structure
Phase 2: WebRTC endpoints (to be implemented)
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import Config
from src.session_manager import SessionManager


def create_app() -> FastAPI:
    config = Config.from_env()
    manager = SessionManager()

    app = FastAPI(
        title="Portfolio Voice Assistant",
        description="Real-time voice assistant for portfolio using Gemini Live API",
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
            "note": "WebRTC endpoints coming in Phase 2",
        }

    # Phase 2: WebRTC endpoints will be added here
    # @app.post("/offer")
    # @app.websocket("/signaling/{session_id}")

    return app
