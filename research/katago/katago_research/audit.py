from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .errors import SanityCheckError, check_error
from .evidence import CheckOutcome
from .settings import MAX_AUDIT_BYTES


class JsonlAuditLog:
    """Append-only JSONL checkpoint log with a hard cumulative size ceiling."""

    def __init__(self, path: Path) -> None:
        self.path = path
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            existing_bytes = self.path.stat().st_size if self.path.exists() else 0
            if existing_bytes > MAX_AUDIT_BYTES:
                raise check_error(
                    "Existing audit log exceeds the configured size limit; rotate it before starting another run.",
                    check_id="audit.jsonl.resource_limit",
                    failure_code="existing_audit_log_exceeds_size_limit",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"path": str(path)},
                    observed={"existingBytes": existing_bytes, "maximumBytes": MAX_AUDIT_BYTES},
                )
            # The audit contains raw analysis-engine request/response data.
            # Create it private, and tighten an existing POSIX file rather than
            # inheriting a permissive umask or previous mode.
            descriptor = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                if os.name == "posix":
                    os.fchmod(descriptor, 0o600)
                self._file = os.fdopen(descriptor, "a", encoding="utf-8")
            except Exception:
                os.close(descriptor)
                raise
            self._bytes_written = existing_bytes
        except SanityCheckError:
            raise
        except Exception as exc:
            raise check_error(
                f"Could not open the sanity-check audit log ({type(exc).__name__}).",
                check_id="audit.jsonl.open",
                failure_code="audit_log_open_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"path": str(path)},
                observed={"exceptionType": type(exc).__name__},
            ) from exc

    def write(self, event: Mapping[str, Any]) -> None:
        event_name = event.get("event")
        try:
            line = json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n"
            event_bytes = len(line.encode("utf-8"))
            if self._bytes_written + event_bytes > MAX_AUDIT_BYTES:
                raise check_error(
                    "Writing this event would exceed the configured audit-log size limit.",
                    check_id="audit.jsonl.resource_limit",
                    failure_code="audit_log_size_limit_reached",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"event": event_name, "path": str(self.path)},
                    observed={
                        "bytesAlreadyWritten": self._bytes_written,
                        "attemptedEventBytes": event_bytes,
                        "maximumBytes": MAX_AUDIT_BYTES,
                    },
                )
            self._file.write(line)
            self._file.flush()
            self._bytes_written += event_bytes
        except SanityCheckError:
            raise
        except Exception as exc:
            raise check_error(
                f"Could not persist audit event {event_name!r} ({type(exc).__name__}).",
                check_id="audit.jsonl.write",
                failure_code="audit_event_write_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"event": event_name, "path": str(self.path)},
                observed={"exceptionType": type(exc).__name__},
            ) from exc

    def close(self) -> None:
        try:
            self._file.close()
        except Exception as exc:
            raise check_error(
                f"Could not close the sanity-check audit log ({type(exc).__name__}).",
                check_id="audit.jsonl.close",
                failure_code="audit_log_close_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"path": str(self.path)},
                observed={"exceptionType": type(exc).__name__},
            ) from exc
