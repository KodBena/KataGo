from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from .adapters.postgres import PostgresPositionSource
from .adapters.websocket import WebSocketAnalysisClient
from .audit import JsonlAuditLog
from .config import SanityCheckConfig
from .runner import run_sanity_check


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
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
    parser.add_argument("--samples", type=int, default=1, help="Random SGF positions to test (default: 1).")
    parser.add_argument(
        "--max-visits", type=int, default=1200,
        help="Maximum visits per model-position search; must be >= 1000 (default: 1200).",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="Seconds without a WS response before failing.")
    parser.add_argument("--default-rules", default="tromp-taylor", help="Rules fallback when SGF/game_source has no rules.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for selecting sample turns and ordering.")
    parser.add_argument("--output", default="katago-sanity-check.jsonl", help="Append-only raw checkpoint log.")
    return parser

def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()
    if not args.db_url:
        parser.error("--db-url is required unless RESEARCH_DATABASE_URL is set.")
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
    except ValueError as exc:
        parser.error(str(exc))
    return asyncio.run(_run_with_adapters(config))


async def _run_with_adapters(config: SanityCheckConfig) -> int:
    """Composition root for concrete database, WebSocket, and audit adapters."""
    audit = JsonlAuditLog(config.output)
    try:
        return await run_sanity_check(
            config,
            position_source=PostgresPositionSource(config.db_url),
            connect_transport=WebSocketAnalysisClient.connect,
            audit=audit,
        )
    finally:
        audit.close()
