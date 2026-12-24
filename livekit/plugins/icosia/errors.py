from __future__ import annotations


class IcosiaError(Exception):
    """Base exception for ICOSIA LiveKit plugin errors."""


class IcosiaAPIError(IcosiaError):
    """Raised when an ICOSIA REST API request fails."""

    def __init__(
        self,
        *,
        status: int,
        code: str,
        message: str,
        request_id: str = "",
        error_type: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.request_id = request_id
        self.error_type = error_type


class IcosiaCommandError(IcosiaError):
    """Raised when an ICOSIA realtime control command is rejected or errors."""

    def __init__(self, *, command_id: str, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}" if code else message)
        self.command_id = command_id
        self.code = code
