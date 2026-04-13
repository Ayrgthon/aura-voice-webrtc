import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Config:
    # Google / Gemini
    project: str
    location: str
    model: str

    # Audio
    input_sample_rate: int
    output_sample_rate: int
    channels: int
    chunk_size: int

    # Server
    server_host: str
    server_port: int
    silence_timeout_seconds: float

    # Concurrency
    max_concurrent_sessions: int = 10
    tool_timeout_seconds: float = 15.0

    # Profiling
    enable_ram_profiling: bool = False

    # Session
    max_nudges: int = 2

    # Portfolio
    portfolio_name: str = "Portfolio Assistant"

    # WebRTC (for Phase 2)
    cloudflare_turn_username: str = ""
    cloudflare_turn_credential: str = ""

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        return cls(
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.environ["GOOGLE_CLOUD_LOCATION"],
            model=os.getenv("GEMINI_MODEL", "gemini-live-2.5-flash-native-audio"),
            input_sample_rate=int(os.getenv("INPUT_SAMPLE_RATE", "16000")),
            output_sample_rate=int(os.getenv("OUTPUT_SAMPLE_RATE", "24000")),
            channels=int(os.getenv("CHANNELS", "1")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "640")),
            server_host=os.getenv("SERVER_HOST", "0.0.0.0"),
            server_port=int(os.getenv("PORT", os.getenv("SERVER_PORT", "8000"))),
            silence_timeout_seconds=max(1.0, float(os.getenv("SILENCE_TIMEOUT_SECONDS", "10"))),
            max_concurrent_sessions=int(os.getenv("MAX_CONCURRENT_SESSIONS", "10")),
            tool_timeout_seconds=float(os.getenv("TOOL_TIMEOUT_SECONDS", "15.0")),
            enable_ram_profiling=os.getenv("ENABLE_RAM_PROFILING", "false").lower() == "true",
            max_nudges=int(os.getenv("MAX_NUDGES", "2")),
            portfolio_name=os.getenv("PORTFOLIO_NAME", "Portfolio Assistant"),
            cloudflare_turn_username=os.getenv("CLOUDFLARE_TURN_USERNAME", ""),
            cloudflare_turn_credential=os.getenv("CLOUDFLARE_TURN_CREDENTIAL", ""),
        )
