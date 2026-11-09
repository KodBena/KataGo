from __future__ import annotations

import json
from importlib.resources import files
from collections.abc import Iterable, Iterator
from typing import Any, Mapping, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from ..errors import check_error
from ..evidence import CheckOutcome, example_from_facts
from ..models import AnalysisPosition
from ..protocol_types import NoResults, AnalysisResult


_SCHEMA_RESOURCE = files("katago_research.protocol").joinpath("analysis-response-v1.schema.json")
_SCHEMA: dict[str, Any] = json.loads(_SCHEMA_RESOURCE.read_text(encoding="utf-8"))
Draft202012Validator.check_schema(_SCHEMA)
_VALIDATOR = Draft202012Validator(_SCHEMA)
_ERROR_VALIDATOR = Draft202012Validator(_SCHEMA["$defs"]["AnalysisError"])
_WARNING_VALIDATOR = Draft202012Validator(_SCHEMA["$defs"]["AnalysisWarning"])


def _state(parent: object, key: str) -> str:
    if not isinstance(parent, Mapping):
        return f"parent:{type(parent).__name__}"
    if key not in parent:
        return "absent"
    value = parent[key]
    return "null" if value is None else type(value).__name__


def _keys(value: object, limit: int = 32) -> str:
    if not isinstance(value, Mapping):
        return f"<{type(value).__name__}>"
    names = sorted(str(key) for key in value.keys())
    visible = names[:limit]
    suffix = f"; omitted={len(names) - len(visible)}" if len(names) > len(visible) else ""
    return ",".join(visible) + suffix


def _response_shape_projection(value: object) -> dict[str, object]:
    """Bounded structural counterexample; never copy policy vectors or arbitrary values."""
    if not isinstance(value, Mapping):
        return {"decodedType": type(value).__name__}
    diagnostics = value.get("diagnostics")
    model = diagnostics.get("model") if isinstance(diagnostics, Mapping) else None
    perspective = diagnostics.get("perspective") if isinstance(diagnostics, Mapping) else None
    policy = diagnostics.get("policy") if isinstance(diagnostics, Mapping) else None
    move_details = diagnostics.get("moveDetails") if isinstance(diagnostics, Mapping) else None
    checkpoint = (
        diagnostics.get("visitCheckpoint") if isinstance(diagnostics, Mapping) else None
    )
    pending_targets = (
        checkpoint.get("pendingTargets") if isinstance(checkpoint, Mapping) else None
    )
    pending_examples: list[str] = []
    if isinstance(pending_targets, list):
        for index, target in enumerate(pending_targets[:3]):
            if isinstance(target, Mapping):
                pending_examples.append(f"{index}:object(keys={len(target)})")
            elif target is None:
                pending_examples.append(f"{index}:null")
            else:
                pending_examples.append(f"{index}:{type(target).__name__}")
    samples: list[str] = []
    if isinstance(move_details, list):
        for item in move_details[:3]:
            if isinstance(item, Mapping):
                child = item.get("childNN")
                selection = item.get("selection")
                samples.append(json.dumps({
                    "keys": _keys(item),
                    "moveState": _state(item, "move"),
                    "childNNState": _state(item, "childNN"),
                    "childNNKeys": _keys(child),
                    "selectionState": _state(item, "selection"),
                    "selectionKeys": _keys(selection),
                }, separators=(",", ":"), sort_keys=True))
            else:
                samples.append(f"<{type(item).__name__}>")
    return {
        "topLevelKeys": _keys(value),
        "diagnosticsState": _state(value, "diagnostics"),
        "diagnosticsKeys": _keys(diagnostics),
        "diagnosticsModelState": _state(diagnostics, "model"),
        "diagnosticsModelKeys": _keys(model),
        "diagnosticsModelInternalNameState": _state(model, "internalName"),
        "topLevelModelState": _state(value, "model"),
        "diagnosticsPerspectiveState": _state(diagnostics, "perspective"),
        "diagnosticsPerspectiveKeys": _keys(perspective),
        "topLevelPerspectiveState": _state(value, "perspective"),
        "policyState": _state(diagnostics, "policy"),
        "policyKeys": _keys(policy),
        "moveDetailsState": _state(diagnostics, "moveDetails"),
        "moveDetailsCount": len(move_details) if isinstance(move_details, list) else -1,
        "moveDetailSamples": " | ".join(samples)[:1200],
        "visitCheckpointState": _state(diagnostics, "visitCheckpoint"),
        "visitCheckpointKeys": _keys(checkpoint),
        "pendingTargetsState": _state(checkpoint, "pendingTargets"),
        "pendingTargetsCount": len(pending_targets) if isinstance(pending_targets, list) else -1,
        "pendingTargetExamples": " | ".join(pending_examples),
        "noResultsState": _state(value, "noResults"),
    }


def _raise_schema_mismatch(
    value: Mapping[str, Any],
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
    response_index: int,
    validator: Draft202012Validator,
) -> None:
    context = {
        "requestId": request_id,
        "modelInternalName": model_name,
        "positionId": position.position_id,
        "turn": position.turn,
        "responseIndex": response_index,
        "boardWidth": position.board_x_size,
        "boardHeight": position.board_y_size,
        "schema": "analysis-response-v1.schema.json",
    }
    def leaf_errors(errors: Iterable[ValidationError]) -> Iterator[ValidationError]:
        for error in errors:
            if error.context:
                yield from leaf_errors(error.context)
            else:
                yield error

    errors = list(leaf_errors(validator.iter_errors(value)))
    if not errors:
        return
    first = sorted(
        errors,
        key=lambda error: (
            -len(error.absolute_path),
            tuple(str(item) for item in error.absolute_path),
            str(error.validator),
        ),
    )[0]
    schema_path = "/".join(str(item) for item in first.absolute_path) or "$"
    example = example_from_facts(
        f"analysis-response[{response_index}]",
        _response_shape_projection(value),
    )
    raise check_error(
        f"{request_id}: decoded response does not match KataGo diagnostics v1 schema at {schema_path}: {first.message[:120]}.",
        check_id="katago.analysis.response_schema",
        failure_code="response_schema_unmatched",
        outcome=CheckOutcome.UNEVALUABLE,
        context={**context, "schemaPath": schema_path, "schemaKeyword": str(first.validator)},
        observed={"schemaMessage": first.message[:240]},
        examples=(example,),
        total_examples=1,
    ) from first


def validate_analysis_wire_message(
    value: object,
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
    response_index: int,
) -> AnalysisResult | NoResults | None:
    """Validate a decoded WebSocket message against the producer's diagnostics v1 schema."""
    context = {
        "requestId": request_id,
        "modelInternalName": model_name,
        "positionId": position.position_id,
        "turn": position.turn,
        "responseIndex": response_index,
        "boardWidth": position.board_x_size,
        "boardHeight": position.board_y_size,
    }
    if not isinstance(value, Mapping):
        raise check_error(
            f"{request_id}: decoded analysis message must be an object; received {type(value).__name__}.",
            check_id="katago.analysis.response_schema",
            failure_code="analysis_message_not_object",
            outcome=CheckOutcome.UNEVALUABLE,
            context=context,
            observed={"decodedType": type(value).__name__},
        )

    if "error" in value:
        _raise_schema_mismatch(
            value, request_id=request_id, model_name=model_name, position=position,
            response_index=response_index, validator=_ERROR_VALIDATOR,
        )
        raise check_error(
            f"{request_id}: KataGo rejected the analysis request: {value.get('error')}",
            check_id="katago.analysis.request",
            failure_code="engine_analysis_request_rejected",
            context={**context, "engineField": value.get("field"), "engineRequestId": value.get("id")},
            observed={"engineError": value.get("error")},
        )

    if "warning" in value:
        _raise_schema_mismatch(
            value, request_id=request_id, model_name=model_name, position=position,
            response_index=response_index, validator=_WARNING_VALIDATOR,
        )
        return None

    _raise_schema_mismatch(
        value, request_id=request_id, model_name=model_name, position=position,
        response_index=response_index, validator=_VALIDATOR,
    )
    if value.get("noResults") is True:
        return cast(NoResults, value)
    return cast(AnalysisResult, value)
