from __future__ import annotations

import json
import random
import secrets
import sys
from dataclasses import asdict, replace

from .config import SanityCheckConfig
from .engine_workflow import analyze_position_for_models, verify_engine_contract
from .errors import SanityCheckError, check_error
from .evidence import CheckOutcome, EvidenceFact
from .ports import AnalysisTransport, AuditLog, PositionSource, TransportConnector
from .sampling import sample_analysis_positions
from .settings import EXPECTED_MODELS, VISIT_TARGETS


def _unexpected_workflow_error(exc: Exception, *, seed: int) -> SanityCheckError:
    return check_error(
        f"Unexpected sanity-check workflow exception ({type(exc).__name__}).",
        check_id="sanity_check.workflow",
        failure_code="unexpected_workflow_exception",
        outcome=CheckOutcome.UNEVALUABLE,
        context={"seed": seed},
        observed={"exceptionType": type(exc).__name__},
    )


def _attach_run_context(failure: SanityCheckError, *, config: SanityCheckConfig, seed: int) -> None:
    """Add immutable run provenance without replacing detection-time observations."""
    existing = {fact.key for fact in failure.evidence.context}
    additions = []
    if "runSeed" not in existing:
        additions.append(EvidenceFact("runSeed", seed))
    if "requestedSamples" not in existing:
        additions.append(EvidenceFact("requestedSamples", config.samples))
    if "maxVisits" not in existing:
        additions.append(EvidenceFact("maxVisits", config.max_visits))
    if additions:
        failure.evidence = replace(
            failure.evidence,
            context=failure.evidence.context + tuple(additions),
        )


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
            seed=seed,
        )
        audit.write(
            {
                "event": "run-start",
                "seed": seed,
                "expectedModels": list(EXPECTED_MODELS),
                "visitTargets": list(VISIT_TARGETS),
                "maxVisits": config.max_visits,
                "parseFailures": parse_failures.to_dict(),
                "sampledPositions": [asdict(position) for position in positions],
            }
        )
        print(f"Sampled {len(positions)} random SGF position(s) from normalized_position.")
        if parse_failures.total_count:
            print(f"Note: {parse_failures.total_count} candidate SGF(s) failed to decode; "
                  f"showing {len(parse_failures.examples)} attributable example(s) in the audit log.")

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

        # Close inside the guarded operation so a close failure cannot be
        # reported as a successful run.
        await client.close()
        client = None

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
    except SanityCheckError as exc:
        failure = exc
    except Exception as exc:
        failure = _unexpected_workflow_error(exc, seed=seed)

    _attach_run_context(failure, config=config, seed=seed)

    # The run outcome and its evidence are one event. If the audit sink itself
    # fails, do not replace the original error with a secondary logging error.
    try:
        audit.write(
            {
                "event": "run-failed",
                "status": failure.evidence.outcome.value,
                "errorType": type(failure).__name__,
                "error": failure.message,
                "evidence": failure.evidence.to_dict(),
                "secondaryEvidence": [item.to_dict() for item in failure.secondary_evidence],
            }
        )
    except Exception as audit_exc:
        audit_failure = (
            audit_exc
            if isinstance(audit_exc, SanityCheckError)
            else check_error(
                f"Could not persist the run-failure event ({type(audit_exc).__name__}).",
                check_id="audit.run_failure_persistence",
                failure_code="run_failure_evidence_persistence_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"event": "run-failed", "output": str(config.output)},
                observed={"exceptionType": type(audit_exc).__name__,
                          "exceptionMessage": str(audit_exc)},
            )
        )
        # Preserve the secondary write failure alongside the original outcome;
        # the stderr fallback below is now the evidence path for both.
        failure.add_secondary_evidence(audit_failure.evidence)
        print(
            "WARNING: failed to persist the run-failure evidence to the audit log "
            f"({type(audit_exc).__name__}: {audit_failure}).",
            file=sys.stderr,
        )
        # The evidence is already bounded and sanitized. Surface the complete
        # retained payload when the durable sink itself is unavailable.
        print(
            "Failure evidence (audit sink unavailable): "
            + json.dumps(
                {
                    "primary": failure.evidence.to_dict(),
                    "secondary": [item.to_dict() for item in failure.secondary_evidence],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ),
            file=sys.stderr,
        )

    print(f"\nFAIL: {type(failure).__name__}: {failure}", file=sys.stderr)
    print(f"Audit log retained at: {config.output}", file=sys.stderr)

    if client is not None:
        try:
            await client.close()
        except Exception as close_exc:
            # Secondary cleanup failure is disclosed but never masks the
            # primary check outcome or its evidence.
            cleanup_failure = (
                close_exc
                if isinstance(close_exc, SanityCheckError)
                else _unexpected_workflow_error(close_exc, seed=seed)
            )
            print(
                "WARNING: WebSocket cleanup also failed; secondary evidence: "
                f"{cleanup_failure.evidence.to_dict()!r}",
                file=sys.stderr,
            )
            try:
                audit.write({
                    "event": "secondary-cleanup-failure",
                    "evidence": cleanup_failure.evidence.to_dict(),
                })
            except Exception:
                # The primary failure remains visible above; a broken audit sink
                # cannot be made reliable by retrying it indefinitely.
                pass
    return 1
