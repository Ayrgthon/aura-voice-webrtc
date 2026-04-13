"""Manages active session tracking."""


class SessionManager:

    def __init__(self) -> None:
        self._active_sessions: int = 0

    def session_started(self) -> int:
        self._active_sessions += 1
        return self._active_sessions

    def session_ended(self) -> int:
        self._active_sessions = max(0, self._active_sessions - 1)
        return self._active_sessions

    @property
    def active_sessions(self) -> int:
        return self._active_sessions
