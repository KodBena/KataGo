from __future__ import annotations

import asyncio
import json
from collections import deque
from typing import Any, Mapping

from ..errors import SanityCheckError


class WebSocketAnalysisClient:
    """One-in-flight-request adapter for a WebSocket shim carrying JSONL messages."""

    def __init__(self, websocket: Any, timeout_seconds: float) -> None:
        self._websocket = websocket
        self._timeout_seconds = timeout_seconds
        self._decoded_messages: deque[dict[str, Any]] = deque()

    @classmethod
    async def connect(
        cls, url: str, timeout_seconds: float
    ) -> "WebSocketAnalysisClient":
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise SanityCheckError("Install websockets>=13 to use the WebSocket shim.") from exc
        try:
            socket = await websockets.connect(
                url,
                open_timeout=min(timeout_seconds, 30.0),
                close_timeout=10.0,
                ping_interval=20.0,
                ping_timeout=20.0,
                max_size=64 * 1024 * 1024,
            )
        except Exception as exc:
            raise SanityCheckError(
                f"Could not connect to the KataGo WebSocket shim ({type(exc).__name__}: {exc})."
            ) from exc
        return cls(socket, timeout_seconds)

    async def close(self) -> None:
        await self._websocket.close()

    async def _send(self, request: Mapping[str, Any]) -> None:
        await self._websocket.send(json.dumps(request, separators=(",", ":")))

    async def _receive_json(self) -> dict[str, Any]:
        while not self._decoded_messages:
            try:
                frame = await asyncio.wait_for(
                    self._websocket.recv(), timeout=self._timeout_seconds
                )
            except asyncio.TimeoutError as exc:
                raise SanityCheckError(
                    f"Timed out waiting {self._timeout_seconds:g}s for a KataGo response."
                ) from exc
            if isinstance(frame, bytes):
                frame = frame.decode("utf-8")
            for line in str(frame).splitlines():
                if not line.strip():
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise SanityCheckError(
                        f"WebSocket shim returned non-JSON text: {line[:160]!r}"
                    ) from exc
                if not isinstance(message, dict):
                    raise SanityCheckError("KataGo response must be a JSON object.")
                self._decoded_messages.append(message)
        return self._decoded_messages.popleft()

    @staticmethod
    def _raise_if_error(message: Mapping[str, Any]) -> None:
        if "error" in message:
            field = message.get("field")
            prefix = f"field {field!r}: " if field else ""
            raise SanityCheckError(prefix + str(message["error"]))

    async def request_one(self, request: Mapping[str, Any]) -> dict[str, Any]:
        await self._send(request)
        response = await self._receive_json()
        self._raise_if_error(response)
        if response.get("id") != request.get("id"):
            raise SanityCheckError(
                f"Response id mismatch: sent {request.get('id')!r}, received {response.get('id')!r}."
            )
        return response

    async def request_analysis(
        self, request: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        await self._send(request)
        responses: list[dict[str, Any]] = []
        while True:
            response = await self._receive_json()
            self._raise_if_error(response)
            if response.get("id") != request.get("id"):
                raise SanityCheckError(
                    f"Analysis response id mismatch: expected {request.get('id')!r}, "
                    f"received {response.get('id')!r}."
                )
            responses.append(response)
            if response.get("noResults") is True:
                break
            if response.get("isDuringSearch") is False:
                break
            if response.get("isDuringSearch") is not True:
                raise SanityCheckError(
                    "Analysis response must set isDuringSearch to true (partial) or false (final)."
                )
        return responses
