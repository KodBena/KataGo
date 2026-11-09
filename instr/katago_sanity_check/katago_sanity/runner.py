from __future__ import annotations

import random
import secrets
import sys
from dataclasses import asdict

from .config import SanityCheckConfig
from .engine_workflow import analyze_position_for_models, verify_engine_contract
from .ports import AnalysisTransport, AuditLog, PositionSource, TransportConnector
from .sampling import sample_analysis_positions
from .settings import EXPECTED_MODELS, VISIT_TARGETS


async def run_sanity_check(
    config: SanityCheckConfig,
    *,
    position_source: PositionSource,
    connect_transport: TransportConnector,
    audit: AuditLog,
) -> int:
    """Coordinate one sanity check using explicit external-system ports."""
    seed = config.seed if config.seed is not None else secrets.randbits(64)
    rng = random.Random(seed)
    client: AnalysisTransport | None = None

    try:
        print(f"Sanity-check seed: {seed}")
        print("Sampling PostgreSQL positions (read-only)...")
        positions, parse_failures = sample_analysis_positions(
            position_source,
            sample_count=config.samples,
            rng=rng,
            default_rules=config.default_rules,
        )
        audit.write(
            {
                "event": "run-start",
                "seed": seed,
                "expectedModels": list(EXPECTED_MODELS),
                "visitTargets": list(VISIT_TARGETS),
                "maxVisits": config.max_visits,
                "parseFailures": list(parse_failures),
                "sampledPositions": [asdict(position) for position in positions],
            }
        )
        print(f"Sampled {len(positions)} random SGF position(s) from normalized_position.")

        print("Connecting to KataGo WebSocket shim...")
        client = await connect_transport(config.ws_url, config.timeout)
        schema_version = await verify_engine_contract(client, audit)
        print("PASS query_models: both requested model internalNames are loaded and selectable.")
        print(
            f"PASS query_search_params: schema v{schema_version}; "
            "startupDefaults.searchParams is present."
        )

        validated = []
        for position_index, position in enumerate(positions, start=1):
            print(
                f"Position {position_index}/{len(positions)}: DB id={position.position_id}, "
                f"turn={position.turn}, board={position.board_x_size}x{position.board_y_size}, "
                f"rules={position.rules}, komi={position.komi!r}."
            )
            validated.extend(
                await analyze_position_for_models(
                    client, audit, position, max_visits=config.max_visits
                )
            )

        audit.write(
            {
                "event": "run-complete",
                "status": "passed",
                "validatedAnalyses": [asdict(result) for result in validated],
            }
        )
        print(
            f"\nPASS: all {len(validated)} model-position analysis run(s) "
            "satisfied the contract."
        )
        print("Audit log: " + str(config.output))
        return 0
    except Exception as exc:
        audit.write(
            {
                "event": "run-failed",
                "errorType": type(exc).__name__,
                "error": str(exc),
            }
        )
        print(f"\nFAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"Audit log retained at: {config.output}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            await client.close()
