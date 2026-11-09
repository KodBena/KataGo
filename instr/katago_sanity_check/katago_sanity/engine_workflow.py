from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .analysis import (
    _new_id,
    build_analysis_request,
    validate_analysis_stream,
    validate_models_response,
    validate_search_params_response,
)
from .errors import SanityCheckError
from .models import AnalysisPosition, ValidatedAnalysis
from .ports import AnalysisTransport, AuditLog
from .settings import EXPECTED_MODELS


async def verify_engine_contract(
    transport: AnalysisTransport, audit: AuditLog
) -> int:
    """Check that the expected models and search-parameter schema are available."""
    models_request = {"id": _new_id("sanity-models"), "action": "query_models"}
    models_response = await transport.request_one(models_request)
    audit.write({"event": "query-models", "request": models_request, "response": models_response})
    validate_models_response(models_response)

    params_request = {
        "id": _new_id("sanity-search-params"),
        "action": "query_search_params",
    }
    params_response = await transport.request_one(params_request)
    audit.write(
        {"event": "query-search-params", "request": params_request, "response": params_response}
    )
    return validate_search_params_response(params_response)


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
        print(
            f"  PASS {model_name}: {result.partial_reports} partial report(s), "
            f"final visits={result.final_root_visits}, "
            f"triggered={list(result.triggered_targets)}, "
            f"unreached={list(result.unreached_targets)}."
        )
    return tuple(validated)
