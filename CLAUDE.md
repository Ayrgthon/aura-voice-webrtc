# CLAUDE.md

This file provides guidance to Claude Code when working with this repository.

## What this project is

**Portfolio Voice Assistant** is a real-time voice AI assistant for a personal portfolio website. It uses Google Gemini Live API for voice interaction and WebRTC for browser communication.

## Running the app

```bash
# Local dev
pip install -r requirements.txt
python main.py  # starts uvicorn on 0.0.0.0:8000
```

Copy `.env.example` to `.env` and fill in the Google Cloud credentials.

## Tests

```bash
pytest                      # run all tests
pytest tests/test_file.py   # run a single file
```

## Architecture

```
Browser (WebRTC) ←→ FastAPI (aiortc) ←→ Gemini Live (WebSocket)
   Opus 48kHz         PCM 16k/24k          PCM 16k/24k
```

### Key components

| File | Role |
|---|---|
| `main.py` | Entry point — loads config, runs uvicorn |
| `src/server.py` | FastAPI app factory — HTTP/WebSocket routes |
| `src/agent/session.py` | `VoiceSession` — Gemini Live API connection, tool dispatch |
| `src/audio/protocol.py` | `AudioSource` Protocol — interface for audio adapters |
| `src/session_manager.py` | `SessionManager` — tracks active session count |
| `src/config.py` | All config loaded from env vars |
| `tools/` | Function calling tools, auto-discovered by `ToolRegistry` |

### Tool system

All tools inherit `tools/base.py:BaseTool`. The `ToolRegistry` in `tools/__init__.py` auto-discovers subclasses. Tools `execute()` must return a JSON string. Include a `next_step` key to pass instructions back to Gemini.

### Audio format

- **Input (browser → Gemini):** PCM 16kHz mono
- **Output (Gemini → browser):** PCM 24kHz mono

### Development phases

1. **Phase 1 (current):** Basic structure with portfolio tool
2. **Phase 2:** WebRTC with aiortc + Cloudflare TURN
3. **Phase 3:** Deploy to Fly.io
