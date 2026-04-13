# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

**Portfolio Voice Assistant** is a real-time voice AI assistant for a personal portfolio website. It uses Google Gemini Live API for voice interaction and WebRTC for browser communication.

**Locale:** Spanish (Colombia) — all system prompts, tool responses, and Gemini voice config (`es-CO`, voice "Leda") use Spanish.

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
| `src/server.py` | FastAPI app with WebRTC endpoints (`/offer`, `/ice-config`, `/hangup`) |
| `src/agent/session.py` | `VoiceSession` — Gemini Live API connection, tool dispatch |
| `src/audio/protocol.py` | `AudioSource` Protocol — interface for audio adapters |
| `src/audio/webrtc.py` | `WebRTCAudioAdapter` — implements AudioSource for WebRTC |
| `src/audio/output_track.py` | `OutputAudioTrack` — MediaStreamTrack for sending audio to browser |
| `src/session_manager.py` | `SessionManager` — tracks active session count |
| `src/config.py` | All config loaded from env vars |
| `tools/` | Function calling tools, auto-discovered by `ToolRegistry` |
| `utils/audio_convert.py` | Audio resampling: 48kHz ↔ 16kHz/24kHz |

### WebRTC Flow

1. Browser calls `GET /ice-config` to get ICE server configuration
2. Browser creates offer and sends to `POST /offer`
3. Server creates `RTCPeerConnection`, sets up audio tracks, returns answer
4. When browser's audio track arrives, server starts `VoiceSession`
5. Audio flows: Browser (Opus 48kHz) → Server (PCM 16kHz) → Gemini → Server (PCM 24kHz) → Browser (Opus 48kHz)

### Tool system

All tools inherit `tools/base.py:BaseTool`. The `ToolRegistry` in `tools/__init__.py` auto-discovers subclasses. Tools `execute()` must return a JSON string. Include a `next_step` key to pass instructions back to Gemini.

### Silence recovery

`VoiceSession` has a watchdog that sends "nudge" prompts when no audio activity is detected for `SILENCE_TIMEOUT_SECONDS`. After `MAX_NUDGES` attempts, it continues waiting indefinitely (no auto-hangup).

### Audio format

- **Input (browser → Gemini):** Opus 48kHz → PCM 16kHz (via soxr resample)
- **Output (Gemini → browser):** PCM 24kHz → Opus 48kHz (via soxr resample)

### Cloudflare TURN

Configure TURN credentials in `.env`:
```
CLOUDFLARE_TURN_USERNAME=your_username
CLOUDFLARE_TURN_CREDENTIAL=your_credential
```

### Development phases

1. **Phase 1 (done):** Basic structure with portfolio tool
2. **Phase 2 (done):** WebRTC with aiortc + Cloudflare TURN
3. **Phase 3:** Deploy to Fly.io

## Deploying to Fly.io

```bash
fly deploy                              # deploy app
fly secrets set GOOGLE_CLOUD_PROJECT=x  # set secrets (see .env.example)
fly logs                                # view logs
```

Required secrets: `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_CREDENTIALS_JSON` (base64), `CLOUDFLARE_TURN_USERNAME`, `CLOUDFLARE_TURN_CREDENTIAL`
