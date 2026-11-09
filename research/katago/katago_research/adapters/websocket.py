from __future__ import annotations

import asyncio
import json
from io import StringIO
from collections import deque
from typing import Any, Mapping
from urllib.parse import urlsplit

from ..errors import check_error
from ..evidence import CheckOutcome
from ..settings import (
    MAX_ANALYSIS_RESPONSES, MAX_MESSAGES_PER_FRAME, MAX_WEBSOCKET_FRAME_BYTES,
)


def _endpoint_context(url: str) -> dict[str, object]:
    """Keep connection provenance without logging credentials, paths, or query tokens."""
    try:
        parsed = urlsplit(url)
        return {
            "scheme": parsed.scheme,
            "hostname": parsed.hostname or "unknown",
            "port": parsed.port,
        }
    except ValueError:
        return {"endpoint": "unparseable WebSocket URL"}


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
            raise check_error(
                "Install websockets>=13 to use the WebSocket shim.",
                check_id="transport.websocket.dependency",
                failure_code="websockets_unavailable",
                outcome=CheckOutcome.UNEVALUABLE,
                observed={"dependency": "websockets", "exceptionType": type(exc).__name__},
            ) from exc
        try:
            socket = await websockets.connect(
                url,
                open_timeout=min(timeout_seconds, 30.0),
                close_timeout=10.0,
                ping_interval=20.0,
                ping_timeout=20.0,
                max_size=MAX_WEBSOCKET_FRAME_BYTES,
            )
        except Exception as exc:
            raise check_error(
                f"Could not connect to the KataGo WebSocket shim ({type(exc).__name__}).",
                check_id="transport.websocket.connect",
                failure_code="connection_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context=_endpoint_context(url),
                observed={"exceptionType": type(exc).__name__},
            ) from exc
        return cls(socket, timeout_seconds)

    async def close(self) -> None:
        try:
            await self._websocket.close()
        except Exception as exc:
            raise check_error(
                f"Could not close the KataGo WebSocket connection ({type(exc).__name__}).",
                check_id="transport.websocket.close",
                failure_code="close_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                observed={"exceptionType": type(exc).__name__},
            ) from exc

    async def _send(self, request: Mapping[str, Any]) -> None:
        try:
            await self._websocket.send(json.dumps(request, separators=(",", ":")))
        except Exception as exc:
            raise check_error(
                f"Could not send KataGo request ({type(exc).__name__}).",
                check_id="transport.websocket.send",
                failure_code="send_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"requestId": request.get("id"), "action": request.get("action")},
                observed={"exceptionType": type(exc).__name__},
            ) from exc

    async def _receive_json(self) -> dict[str, Any]:
        while not self._decoded_messages:
            try:
                frame = await asyncio.wait_for(
                    self._websocket.recv(), timeout=self._timeout_seconds
                )
            except asyncio.TimeoutError as exc:
                raise check_error(
                    f"Timed out waiting {self._timeout_seconds:g}s for a KataGo response.",
                    check_id="transport.websocket.receive",
                    failure_code="response_timeout",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"timeoutSeconds": self._timeout_seconds},
                ) from exc
            except Exception as exc:
                raise check_error(
                    f"Could not receive a KataGo WebSocket frame ({type(exc).__name__}).",
                    check_id="transport.websocket.receive",
                    failure_code="receive_failed",
                    outcome=CheckOutcome.UNEVALUABLE,
                    observed={"exceptionType": type(exc).__name__},
                ) from exc

            if isinstance(frame, bytes):
                frame_byte_length = len(frame)
                if frame_byte_length > MAX_WEBSOCKET_FRAME_BYTES:
                    raise check_error(
                        "WebSocket shim returned a frame above the configured byte limit.",
                        check_id="transport.websocket.frame_limit",
                        failure_code="websocket_frame_exceeds_size_limit",
                        outcome=CheckOutcome.UNEVALUABLE,
                        observed={"frameBytes": frame_byte_length,
                                  "maximumBytes": MAX_WEBSOCKET_FRAME_BYTES},
                    )
                try:
                    text_frame = frame.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise check_error(
                        "WebSocket shim returned a frame that is not valid UTF-8.",
                        check_id="transport.websocket.decode_frame",
                        failure_code="invalid_utf8_frame",
                        outcome=CheckOutcome.UNEVALUABLE,
                        observed={"frameByteLength": frame_byte_length, "errorStart": exc.start,
                                  "errorEnd": exc.end, "encodingReason": exc.reason},
                    ) from exc
            elif isinstance(frame, str):
                frame_byte_length = len(frame.encode("utf-8"))
                if frame_byte_length > MAX_WEBSOCKET_FRAME_BYTES:
                    raise check_error(
                        "WebSocket shim returned a frame above the configured byte limit.",
                        check_id="transport.websocket.frame_limit",
                        failure_code="websocket_frame_exceeds_size_limit",
                        outcome=CheckOutcome.UNEVALUABLE,
                        observed={"frameBytes": frame_byte_length,
                                  "maximumBytes": MAX_WEBSOCKET_FRAME_BYTES},
                    )
                text_frame = frame
            else:
                raise check_error(
                    "WebSocket shim returned a frame that is neither text nor bytes.",
                    check_id="transport.websocket.frame_shape",
                    failure_code="websocket_frame_wrong_type",
                    outcome=CheckOutcome.UNEVALUABLE,
                    observed={"actualType": type(frame).__name__},
                )

            decoded_in_frame = 0
            for line_index, raw_line in enumerate(StringIO(text_frame)):
                line = raw_line.strip()
                if not line:
                    continue
                if decoded_in_frame >= MAX_MESSAGES_PER_FRAME:
                    raise check_error(
                        "WebSocket frame contains more JSONL messages than the configured limit.",
                        check_id="transport.websocket.frame_message_limit",
                        failure_code="websocket_frame_message_count_exceeded",
                        outcome=CheckOutcome.UNEVALUABLE,
                        context={"frameBytes": frame_byte_length,
                                 "messagesDecodedBeforeLimit": decoded_in_frame},
                        observed={"maximumMessagesPerFrame": MAX_MESSAGES_PER_FRAME,
                                  "nextLineIndex": line_index},
                    )
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise check_error(
                        "WebSocket shim returned a non-JSON line.",
                        check_id="transport.websocket.decode_jsonl",
                        failure_code="invalid_json_line",
                        outcome=CheckOutcome.UNEVALUABLE,
                        context={"lineIndex": line_index, "frameCharacterLength": len(text_frame)},
                        observed={"lineCharacterLength": len(line), "errorPosition": exc.pos,
                                  "errorMessage": exc.msg},
                    ) from exc
                if not isinstance(message, dict):
                    raise check_error(
                        "KataGo response must be a JSON object.",
                        check_id="transport.websocket.response_shape",
                        failure_code="response_not_object",
                        outcome=CheckOutcome.UNEVALUABLE,
                        context={"lineIndex": line_index},
                        observed={"actualType": type(message).__name__},
                    )
                self._decoded_messages.append(message)
                decoded_in_frame += 1
        return self._decoded_messages.popleft()

    @staticmethod
    def _raise_if_error(message: Mapping[str, Any]) -> None:
        if "error" in message:
            field = message.get("field")
            prefix = f"field {field!r}: " if field else ""
            raise check_error(
                prefix + str(message["error"]),
                check_id="transport.katago.error_response",
                failure_code="engine_reported_request_error",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"responseId": message.get("id"), "field": field},
                observed={"engineError": message.get("error")},
            )

    async def request_one(self, request: Mapping[str, Any]) -> dict[str, Any]:
        await self._send(request)
        response = await self._receive_json()
        self._raise_if_error(response)
        if response.get("id") != request.get("id"):
            raise check_error(
                f"Response id mismatch: sent {request.get('id')!r}, received {response.get('id')!r}.",
                check_id="transport.websocket.response_correlation",
                failure_code="response_id_mismatch",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"requestId": request.get("id")},
                observed={"actualResponseId": response.get("id")},
            )
        return response

    async def request_analysis(
        self, request: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        await self._send(request)
        responses: list[dict[str, Any]] = []
        analysis_response_count = 0
        received_message_count = 0
        maximum_message_count = MAX_ANALYSIS_RESPONSES + MAX_MESSAGES_PER_FRAME
        while True:
            response = await self._receive_json()
            received_message_count += 1
            if received_message_count > maximum_message_count:
                raise check_error(
                    "Analysis stream exceeded the configured total message-count limit.",
                    check_id="transport.websocket.analysis_stream_limit",
                    failure_code="analysis_message_count_limit_exceeded",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"requestId": request.get("id"),
                             "receivedMessageCount": received_message_count},
                    observed={"maximumMessages": maximum_message_count},
                )
            self._raise_if_error(response)
            if response.get("id") != request.get("id"):
                raise check_error(
                    f"Analysis response id mismatch: expected {request.get('id')!r}, "
                    f"received {response.get('id')!r}.",
                    check_id="transport.websocket.response_correlation",
                    failure_code="analysis_response_id_mismatch",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"requestId": request.get("id"), "responseIndex": len(responses)},
                    observed={"actualResponseId": response.get("id")},
                )
            if "warning" in response:
                responses.append(response)
                continue
            if analysis_response_count >= MAX_ANALYSIS_RESPONSES:
                raise check_error(
                    "Analysis stream exceeded the configured response-count limit.",
                    check_id="transport.websocket.analysis_stream_limit",
                    failure_code="analysis_response_count_limit_exceeded",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"requestId": request.get("id"),
                             "receivedResponseCount": analysis_response_count + 1},
                    observed={"maximumResponses": MAX_ANALYSIS_RESPONSES},
                )
            analysis_response_count += 1
            responses.append(response)
            if response.get("noResults") is True:
                break
            if response.get("isDuringSearch") is False:
                break
            if response.get("isDuringSearch") is not True:
                raise check_error(
                    "Analysis response must set isDuringSearch to true (partial) or false (final).",
                    check_id="transport.websocket.analysis_termination",
                    failure_code="invalid_is_during_search_flag",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"requestId": request.get("id"), "responseIndex": len(responses) - 1},
                    observed={"isDuringSearch": response.get("isDuringSearch")},
                )
        return responses
