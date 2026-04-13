"""Session-scoped logging via contextvars."""

from contextvars import ContextVar

_session_id: ContextVar[str] = ContextVar("session_id", default="--------")


def set_session_id(session_id: str) -> None:
    """Set the session ID (uses last 8 chars)."""
    _session_id.set(session_id[-8:] if session_id else "--------")


def slog(msg: str) -> None:
    """Print a log line prefixed with the current session ID."""
    print(f"[{_session_id.get()}] {msg}", flush=True)
