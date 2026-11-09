from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path

from .adapters.postgres import PostgresPositionSource
from .adapters.websocket import WebSocketAnalysisClient
from .audit import JsonlAuditLog
from .config import SanityCheckConfig
from .errors import SanityCheckError, check_error
from .evidence import CheckOutcome
from .runner import run_sanity_check


class EvidenceArgumentParser(argparse.ArgumentParser):
    """Translate argparse's validation refusal into the shared evidence contract."""

    def error(self, message: str) -> None:
        names = sorted(set(re.findall(r"--[A-Za-z][A-Za-z0-9_-]*", message)))[:8]
        lowered = message.lower()
        if "invalid" in lowered:
            kind = "invalid_argument_value"
        elif "unrecognized arguments" in lowered:
            kind = "unrecognized_arguments"
        elif "required" in lowered:
            kind = "required_argument_missing"
        else:
            kind = "argument_parser_error"
        raise check_error(
            "Command-line arguments were not valid.",
            check_id="sanity_check.cli.arguments",
            failure_code="argument_parse_failed",
            outcome=CheckOutcome.FAILED,
            context={"parser": "argparse"},
            observed={"parserErrorKind": kind, "argumentNames": ",".join(names)},
        )


def _report_cli_failure(failure: SanityCheckError, *, exit_code: int) -> int:
    payload = {
        "primary": failure.evidence.to_dict(),
        "secondary": [item.to_dict() for item in failure.secondary_evidence],
    }
    print(f"ERROR: {failure.message}", file=sys.stderr)
    print(
        "Failure evidence: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        file=sys.stderr,
    )
    return exit_code


def build_argument_parser() -> argparse.ArgumentParser:
    parser = EvidenceArgumentParser(
        description="Read-only PostgreSQL sampling plus KataGo diagnostics protocol sanity check."
    )
    parser.add_argument(
        "--ws-url",
        required=True,
        help="WebSocket URL of the shim forwarding KataGo analysis-engine JSONL messages.",
    )
    parser.add_argument(
        "--db-url",
        default=os.environ.get("RESEARCH_DATABASE_URL"),
        help="SQLAlchemy PostgreSQL URL (defaults to RESEARCH_DATABASE_URL).",
    )
    parser.add_argument("--samples", type=int, default=1, help="Random SGF positions to test (1-10; default: 1).")
    parser.add_argument(
        "--max-visits", type=int, default=1200,
        help="Maximum visits per model-position search; range 1000-100000 (default: 1200).",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Seconds without a WS response before failing.")
    parser.add_argument("--default-rules", default="tromp-taylor", help="Rules fallback when SGF/game_source has no rules.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for selecting sample turns and ordering.")
    parser.add_argument("--output", default="cauldron/sanity_check/katago-sanity-check.jsonl", help="Append-only raw checkpoint log.")
    return parser

def main() -> int:
    parser = build_argument_parser()
    try:
        args = parser.parse_args()
    except SanityCheckError as exc:
        return _report_cli_failure(exc, exit_code=2)

    if not args.db_url:
        return _report_cli_failure(
            check_error(
                "Database URL is required; pass --db-url or set RESEARCH_DATABASE_URL.",
                check_id="sanity_check.cli.preconditions",
                failure_code="database_url_missing",
                outcome=CheckOutcome.FAILED,
                context={"field": "db_url"},
                observed={"commandLineOptionPresent": False,
                          "environmentVariableConfigured": False},
            ),
            exit_code=2,
        )
    try:
        config = SanityCheckConfig(
            ws_url=args.ws_url,
            db_url=args.db_url,
            samples=args.samples,
            max_visits=args.max_visits,
            timeout=args.timeout,
            default_rules=args.default_rules,
            seed=args.seed,
            output=Path(args.output),
        )
    except SanityCheckError as exc:
        return _report_cli_failure(exc, exit_code=2)
    try:
        return asyncio.run(_run_with_adapters(config))
    except SanityCheckError as exc:
        return _report_cli_failure(exc, exit_code=1)
    except Exception as exc:
        failure = check_error(
            f"Unexpected command-line execution failure ({type(exc).__name__}).",
            check_id="sanity_check.cli.execution",
            failure_code="unexpected_cli_execution_exception",
            outcome=CheckOutcome.UNEVALUABLE,
            observed={"exceptionType": type(exc).__name__},
        )
        return _report_cli_failure(failure, exit_code=1)


async def _run_with_adapters(config: SanityCheckConfig) -> int:
    """Composition root for concrete database, WebSocket, and audit adapters."""
    audit = JsonlAuditLog(config.output)
    status = 1
    primary_exception: BaseException | None = None
    try:
        status = await run_sanity_check(
            config,
            position_source=PostgresPositionSource(config.db_url),
            connect_transport=WebSocketAnalysisClient.connect,
            audit=audit,
        )
    except BaseException as exc:
        primary_exception = exc
    try:
        audit.close()
    except SanityCheckError as close_failure:
        print(
            "WARNING: audit-log close failed; secondary evidence: "
            f"{close_failure.evidence.to_dict()!r}",
            file=sys.stderr,
        )
        if status == 0 and primary_exception is None:
            status = 1
    if primary_exception is not None:
        raise primary_exception
    return status
