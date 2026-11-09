from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

from .analysis import (
    _new_id,
    build_analysis_request,
    validate_analysis_stream,
    validate_models_response,
    validate_search_params_response,
)
from .errors import SanityCheckError
from .evidence import EvidenceFact
from .models import AnalysisPosition, ValidatedAnalysis
from .ports import AnalysisTransport, AuditLog
from .settings import EXPECTED_MODELS


def _attach_protocol_request_id(error: SanityCheckError, *, request_id: str, action: str) -> None:
    """Preserve the exact handshake request that produced a validation failure."""
    existing = {fact.key for fact in error.evidence.context}
    additions = []
    if "requestId" not in existing:
        additions.append(EvidenceFact("requestId", request_id))
    if "action" not in existing:
        additions.append(EvidenceFact("action", action))
    if additions:
        error.evidence = replace(
            error.evidence,
            context=error.evidence.context + tuple(additions),
        )


async def verify_engine_contract(
    transport: AnalysisTransport, audit: AuditLog
) -> int:
    """Check that the expected models and search-parameter schema are available."""
    models_request = {"id": _new_id("sanity-models"), "action": "query_models"}
    try:
        models_response = await transport.request_one(models_request)
        audit.write({"event": "query-models", "request": models_request, "response": models_response})
        validate_models_response(models_response)
    except SanityCheckError as exc:
        _attach_protocol_request_id(
            exc, request_id=models_request["id"], action=models_request["action"]
        )
        raise

    params_request = {
        "id": _new_id("sanity-search-params"),
        "action": "query_search_params",
    }
    try:
        params_response = await transport.request_one(params_request)
        audit.write(
            {"event": "query-search-params", "request": params_request, "response": params_response}
        )
        return validate_search_params_response(params_response)
    except SanityCheckError as exc:
        _attach_protocol_request_id(
            exc, request_id=params_request["id"], action=params_request["action"]
        )
        raise


def _attach_analysis_context(
    error: SanityCheckError,
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
) -> None:
    """Add the position/model identity to transport and audit-boundary failures."""
    additions_by_key = {
        "requestId": request_id,
        "action": "analyze",
        "model": model_name,
        "positionId": position.position_id,
        "turn": position.turn,
        "boardXSize": position.board_x_size,
        "boardYSize": position.board_y_size,
    }
    existing = {fact.key for fact in error.evidence.context}
    additions = tuple(
        EvidenceFact(key, value)
        for key, value in additions_by_key.items()
        if key not in existing
    )
    if additions:
        error.evidence = replace(
            error.evidence,
            context=error.evidence.context + additions,
        )


async def analyze_position_for_models(
    transport: AnalysisTransport,
    audit: AuditLog,
    position: AnalysisPosition,
    *,
    max_visits: int,
) -> tuple[ValidatedAnalysis, ...]:
    """Run and validate both configured models at one selected position."""
    validated: list[ValidatedAnalysis] = []
    for model_name in EXPECTED_MODELS:
        request = build_analysis_request(
            position, model_name=model_name, max_visits=max_visits
        )
        try:
            audit.write({"event": "analysis-request", "request": request})
            responses = await transport.request_analysis(request)
            for response_index, response in enumerate(responses):
                audit.write(
                    {
                        "event": "analysis-response",
                        "requestId": request["id"],
                        "responseIndex": response_index,
                        "response": response,
                    }
                )
            result = validate_analysis_stream(
                responses,
                request_id=request["id"],
                model_name=model_name,
                position=position,
            )
            validated.append(result)
            audit.write({"event": "analysis-validated", "result": asdict(result)})
        except SanityCheckError as exc:
            _attach_analysis_context(
                exc,
                request_id=request["id"],
                model_name=model_name,
                position=position,
            )
            raise
        print(
            f"  PASS {model_name}: {result.partial_reports} partial report(s), "
            f"final visits={result.final_root_visits}, "
            f"triggered={list(result.triggered_targets)}, "
            f"unreached={list(result.unreached_targets)}."
        )
    return tuple(validated)
