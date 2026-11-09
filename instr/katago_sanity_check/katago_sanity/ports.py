from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence

from .models import RawPositionRecord


class PositionSource(Protocol):
    def sample(self, limit: int) -> Sequence[RawPositionRecord]:
        """Return up to `limit` random, read-only SGF records."""


class AnalysisTransport(Protocol):
    async def request_one(self, request: Mapping[str, Any]) -> dict[str, Any]: ...

    async def request_analysis(
        self, request: Mapping[str, Any]
    ) -> list[dict[str, Any]]: ...

    async def close(self) -> None: ...


class AuditLog(Protocol):
    def write(self, event: Mapping[str, Any]) -> None: ...

    def close(self) -> None: ...


class TransportConnector(Protocol):
    async def __call__(self, url: str, timeout_seconds: float) -> AnalysisTransport: ...
