from __future__ import annotations

from typing import Any, Mapping, Sequence
from uuid import uuid4

from .errors import SanityCheckError, check_error
from .evidence import CheckOutcome
from .models import AnalysisPosition, ValidatedAnalysis
from .protocol.analysis_response import validate_analysis_wire_message
from .settings import (
    DIAGNOSTIC_POLICY_FIELDS,
    EXPECTED_MODELS,
    MOVE_DETAIL_FIELDS,
    RESEARCH_PARAM_FIELDS,
    VISIT_TARGETS,
)


_ANALYSIS_CHECK_ID = "katago.analysis.response_contract"
_ENGINE_CHECK_ID = "katago.analysis_engine.startup_contract"


def _require_mapping(
    value: Any, path: str, *, context: Mapping[str, object] | None = None
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise check_error(
            f"{path} must be an object; received {type(value).__name__}.",
            check_id=_ANALYSIS_CHECK_ID,
            failure_code="expected_object",
            context={"path": path, **dict(context or {})},
            observed={"actualType": type(value).__name__},
        )
    return value


def _require_sequence(
    value: Any, path: str, *, context: Mapping[str, object] | None = None
) -> Sequence[Any]:
    if not isinstance(value, list):
        raise check_error(
            f"{path} must be an array; received {type(value).__name__}.",
            check_id=_ANALYSIS_CHECK_ID,
            failure_code="expected_array",
            context={"path": path, **dict(context or {})},
            observed={"actualType": type(value).__name__},
        )
    return value


def _require_container(
    value: Any, path: str, *, context: Mapping[str, object] | None = None
) -> Mapping[str, Any] | list[Any]:
    if not isinstance(value, (Mapping, list)):
        raise check_error(
            f"{path} must be an object or array; received {type(value).__name__}.",
            check_id=_ANALYSIS_CHECK_ID,
            failure_code="expected_object_or_array",
            context={"path": path, **dict(context or {})},
            observed={"actualType": type(value).__name__},
        )
    return value


def validate_models_response(response: Mapping[str, Any]) -> None:
    models = _require_sequence(response.get("models"), "query_models.models")
    names: set[str] = set()
    for index, model in enumerate(models):
        entry = _require_mapping(model, f"query_models.models[{index}]")
        name = entry.get("internalName")
        if isinstance(name, str):
            names.add(name)
            if name in EXPECTED_MODELS and entry.get("usesHumanSLProfile") is True:
                raise check_error(
                    f"Expected model {name!r} is reported as a human-SL companion, not a searchable model.",
                    check_id=_ENGINE_CHECK_ID,
                    failure_code="expected_model_is_human_sl_companion",
                    context={"modelInternalName": name, "modelIndex": index},
                    observed={"usesHumanSLProfile": True},
                )
    missing = sorted(set(EXPECTED_MODELS) - names)
    if missing:
        raise check_error(
            "KataGo did not report both expected searchable model internalNames; missing: "
            + ", ".join(missing),
            check_id=_ENGINE_CHECK_ID,
            failure_code="expected_models_missing",
            context={"expectedModels": ",".join(EXPECTED_MODELS)},
            observed={"reportedModelCount": len(names), "missingModels": ",".join(missing)},
        )


def validate_search_params_response(response: Mapping[str, Any]) -> int:
    version = response.get("schemaVersion", response.get("version"))
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise check_error(
            f"query_search_params schema version must be 1; received {version!r}.",
            check_id=_ENGINE_CHECK_ID,
            failure_code="unsupported_search_params_schema_version",
            observed={"expectedVersion": 1, "actualVersion": version},
        )
    defaults = _require_mapping(response.get("startupDefaults"), "startupDefaults")
    params = _require_mapping(defaults.get("searchParams"), "startupDefaults.searchParams")
    if not params:
        raise check_error(
            "startupDefaults.searchParams is unexpectedly empty.",
            check_id=_ENGINE_CHECK_ID,
            failure_code="startup_search_params_empty",
            observed={"searchParamCount": 0},
        )
    missing = [field for field in RESEARCH_PARAM_FIELDS if field not in params]
    if missing:
        raise check_error(
            "startupDefaults.searchParams is missing research-relevant settings: "
            + ", ".join(missing),
            check_id=_ENGINE_CHECK_ID,
            failure_code="startup_search_params_missing_fields",
            observed={"missingFields": ",".join(missing), "reportedFieldCount": len(params)},
        )
    return int(version)


def _validate_analysis_stream_impl(
    responses: Sequence[Mapping[str, Any]],
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
    targets: Sequence[int] = VISIT_TARGETS,
) -> ValidatedAnalysis:
    evaluation_context = {
        "requestId": request_id,
        "modelInternalName": model_name,
        "positionId": position.position_id,
        "turn": position.turn,
        "boardWidth": position.board_x_size,
        "boardHeight": position.board_y_size,
        "responseCount": len(responses),
    }

    def fail(
        message: str,
        code: str,
        *,
        response_index: int | None = None,
        observed: dict[str, object] | None = None,
        extra_context: dict[str, object] | None = None,
        outcome: CheckOutcome = CheckOutcome.FAILED,
    ) -> None:
        context = dict(evaluation_context)
        if response_index is not None:
            context["responseIndex"] = response_index
        if extra_context:
            context.update(extra_context)
        raise check_error(
            message,
            check_id=_ANALYSIS_CHECK_ID,
            failure_code=code,
            outcome=outcome,
            context=context,
            observed=observed,
        )

    def require_mapping(value: Any, path: str) -> Mapping[str, Any]:
        return _require_mapping(value, path, context=evaluation_context)

    def require_sequence(value: Any, path: str) -> Sequence[Any]:
        return _require_sequence(value, path, context=evaluation_context)

    def require_container(value: Any, path: str) -> Mapping[str, Any] | list[Any]:
        return _require_container(value, path, context=evaluation_context)

    def require_target_set(value: Any, path: str, response_index: int) -> set[int]:
        values = require_sequence(value, path)
        result: set[int] = set()
        for target_index, target_value in enumerate(values):
            if (not isinstance(target_value, int) or isinstance(target_value, bool)):
                fail(
                    f"{request_id}: {path}[{target_index}] must be an integer target.",
                    "malformed_visit_target_value",
                    response_index=response_index,
                    extra_context={"fieldPath": path, "targetIndex": target_index},
                    observed={"actualType": type(target_value).__name__,
                              "actualValue": target_value},
                    outcome=CheckOutcome.UNEVALUABLE,
                )
            if target_value not in targets:
                fail(
                    f"{request_id}: {path}[{target_index}] is not a configured visit target.",
                    "unexpected_visit_target_value",
                    response_index=response_index,
                    extra_context={"fieldPath": path, "targetIndex": target_index},
                    observed={"actualTarget": target_value,
                              "configuredTargets": ",".join(str(item) for item in targets)},
                )
            if target_value in result:
                fail(
                    f"{request_id}: {path} contains duplicate target {target_value}.",
                    "duplicate_visit_target_value",
                    response_index=response_index,
                    extra_context={"fieldPath": path, "targetIndex": target_index},
                    observed={"duplicateTarget": target_value},
                )
            result.add(target_value)
        return result

    if not responses:
        fail(
            f"{request_id}: KataGo returned no analysis responses.",
            "empty_analysis_stream",
        )

    for response_index, response in enumerate(responses):
        if not isinstance(response, Mapping):
            fail(
                f"{request_id}: response {response_index} must be a JSON object.",
                "analysis_response_not_object",
                response_index=response_index,
                observed={"actualType": type(response).__name__},
                outcome=CheckOutcome.UNEVALUABLE,
            )

    final_responses = [response for response in responses if response.get("isDuringSearch") is False]
    if len(final_responses) != 1 or responses[-1] is not final_responses[0]:
        fail(
            f"{request_id}: expected exactly one final isDuringSearch=false response, last in stream; "
            f"found {len(final_responses)}.",
            "invalid_final_response_cardinality_or_order",
            observed={"expectedFinalResponses": 1, "actualFinalResponses": len(final_responses),
                      "lastResponseIsFinal": responses[-1].get("isDuringSearch") is False},
        )

    accounted: set[int] = set()
    previous_visits = -1
    partial_count = 0
    final_visits: int | None = None

    for index, response in enumerate(responses):
        if response.get("id") != request_id:
            fail(
                f"{request_id}: response {index} has an unexpected id.",
                "response_id_mismatch",
                response_index=index,
                observed={"expectedId": request_id, "actualId": response.get("id")},
            )
        if response.get("turnNumber") != position.turn:
            fail(
                f"{request_id}: turnNumber mismatch; expected {position.turn}, "
                f"received {response.get('turnNumber')!r}.",
                "turn_number_mismatch",
                response_index=index,
                observed={"expectedTurn": position.turn, "actualTurn": response.get("turnNumber")},
            )

        diagnostics = require_mapping(
            response.get("diagnostics"), f"response[{index}].diagnostics"
        )
        actual_model = require_mapping(
            diagnostics.get("model"), f"response[{index}].diagnostics.model"
        )
        if actual_model.get("internalName") != model_name:
            fail(
                f"{request_id}: diagnostics.model.internalName is {actual_model.get('internalName')!r}, "
                f"not requested model {model_name!r}.",
                "model_attribution_mismatch",
                response_index=index,
                observed={"expectedModel": model_name, "actualModel": actual_model.get("internalName")},
            )

        perspective = require_mapping(
            diagnostics.get("perspective"), f"response[{index}].diagnostics.perspective"
        )
        if perspective.get("requested") not in {"sideToMove", "white", "black"}:
            fail(
                f"{request_id}: unexpected diagnostics.perspective.requested "
                f"{perspective.get('requested')!r}.",
                "invalid_requested_perspective",
                response_index=index,
                observed={"requestedPerspective": perspective.get("requested")},
            )
        if perspective.get("resolvedPlayer") not in {"WHITE", "BLACK"}:
            fail(
                f"{request_id}: invalid diagnostics.perspective.resolvedPlayer "
                f"{perspective.get('resolvedPlayer')!r}.",
                "invalid_resolved_player",
                response_index=index,
                observed={"resolvedPlayer": perspective.get("resolvedPlayer")},
            )
        effective_params = require_mapping(
            diagnostics.get("searchParams"),
            f"response[{index}].diagnostics.searchParams",
        )
        missing_params = [field for field in RESEARCH_PARAM_FIELDS if field not in effective_params]
        if missing_params:
            fail(
                f"{request_id}: diagnostics.searchParams is missing research-relevant settings: "
                + ", ".join(missing_params),
                "effective_search_params_missing_fields",
                response_index=index,
                observed={"missingFields": ",".join(missing_params)},
            )
        analysis_pv_len = diagnostics.get("analysisPVLen")
        if not isinstance(analysis_pv_len, int) or isinstance(analysis_pv_len, bool) or analysis_pv_len <= 0:
            fail(
                f"{request_id}: diagnostics.analysisPVLen must be a positive integer.",
                "invalid_analysis_pv_length",
                response_index=index,
                observed={"analysisPVLen": analysis_pv_len},
            )

        if response.get("noResults") is True:
            checkpoint = require_mapping(
                diagnostics.get("visitCheckpoint"),
                f"response[{index}].diagnostics.visitCheckpoint",
            )
            if checkpoint.get("actualRootVisits") is not None:
                fail(
                    f"{request_id}: noResults response must have visitCheckpoint.actualRootVisits=null.",
                    "no_results_has_root_visits",
                    response_index=index,
                    observed={"actualRootVisits": checkpoint.get("actualRootVisits")},
                )
            fail(
                f"{request_id}: sampled position returned a valid noResults response; "
                "the requested search evidence is unavailable.",
                "analysis_returned_no_results",
                response_index=index,
                observed={
                    "actualRootVisits": None,
                    "unreachedTargets": ",".join(
                        str(value) for value in checkpoint.get("unreachedTargets", [])
                    ),
                    "moveInfosPresent": "moveInfos" in response,
                    "rootInfoPresent": "rootInfo" in response,
                },
                outcome=CheckOutcome.UNEVALUABLE,
            )

        policy = require_mapping(
            diagnostics.get("policy"), f"response[{index}].diagnostics.policy"
        )
        if policy.get("status") != "available":
            fail(
                f"{request_id}: root policy diagnostics are unavailable.",
                "root_policy_diagnostics_unavailable",
                response_index=index,
                observed={"policyStatus": policy.get("status"), "reason": policy.get("reason")},
                outcome=CheckOutcome.UNEVALUABLE,
            )
        expected_policy_length = position.board_x_size * position.board_y_size + 1
        ordinary_head = policy.get("ordinaryHead")
        if ordinary_head is None:
            fail(
                f"{request_id}: ordinary policy-head evidence was not captured.",
                "ordinary_policy_head_unavailable",
                response_index=index,
                observed={"ordinaryHead": None, "expectedVectorLength": expected_policy_length},
                outcome=CheckOutcome.UNEVALUABLE,
            )
        if not isinstance(ordinary_head, list) or len(ordinary_head) != expected_policy_length:
            fail(
                f"{request_id}: diagnostics.policy.ordinaryHead has an invalid vector length.",
                "ordinary_policy_vector_invalid",
                response_index=index,
                observed={
                    "expectedVectorLength": expected_policy_length,
                    "actualType": type(ordinary_head).__name__,
                    "actualLength": len(ordinary_head) if isinstance(ordinary_head, list) else -1,
                },
            )
        optimistic_head = require_mapping(
            policy.get("optimisticHead"), f"response[{index}].diagnostics.policy.optimisticHead"
        )
        if optimistic_head.get("status") == "available":
            distribution = optimistic_head.get("distribution")
            if not isinstance(distribution, list) or len(distribution) != expected_policy_length:
                fail(
                    f"{request_id}: optimistic policy-head distribution has an invalid vector length.",
                    "optimistic_policy_vector_invalid",
                    response_index=index,
                    observed={
                        "expectedVectorLength": expected_policy_length,
                        "actualType": type(distribution).__name__,
                        "actualLength": len(distribution) if isinstance(distribution, list) else -1,
                    },
                )
        for field in ("afterOptimismBlend", "effectiveRootPrior"):
            vector = policy.get(field)
            if not isinstance(vector, list) or len(vector) != expected_policy_length:
                fail(
                    f"{request_id}: diagnostics.policy.{field} has an invalid vector length.",
                    "policy_probability_vector_invalid",
                    response_index=index,
                    observed={
                        "policyField": field,
                        "expectedVectorLength": expected_policy_length,
                        "actualType": type(vector).__name__,
                        "actualLength": len(vector) if isinstance(vector, list) else -1,
                    },
                )
        if policy.get("passIndex") != expected_policy_length - 1:
            fail(
                f"{request_id}: policy.passIndex must equal boardWidth*boardHeight.",
                "policy_pass_index_mismatch",
                response_index=index,
                observed={"expectedPassIndex": expected_policy_length - 1,
                          "actualPassIndex": policy.get("passIndex")},
            )

        move_details = require_sequence(
            diagnostics.get("moveDetails"), f"response[{index}].diagnostics.moveDetails"
        )
        detail_by_move: dict[str, Mapping[str, Any]] = {}
        for detail_index, detail_value in enumerate(move_details):
            detail = require_mapping(
                detail_value, f"response[{index}].diagnostics.moveDetails[{detail_index}]"
            )
            move_name = detail.get("move")
            if not isinstance(move_name, str):
                fail(
                    f"{request_id}: moveDetails[{detail_index}].move must be a string.",
                    "move_detail_move_invalid",
                    response_index=index,
                    observed={"detailIndex": detail_index, "actualMoveType": type(move_name).__name__},
                )
            if move_name in detail_by_move:
                fail(
                    f"{request_id}: diagnostics.moveDetails contains duplicate move {move_name!r}.",
                    "duplicate_move_detail",
                    response_index=index,
                    observed={"move": move_name, "detailIndex": detail_index},
                )
            detail_by_move[move_name] = detail
            child_nn = require_mapping(
                detail.get("childNN"),
                f"response[{index}].diagnostics.moveDetails[{detail_index}].childNN",
            )
            if not isinstance(child_nn.get("available"), bool):
                fail(
                    f"{request_id}: childNN.available must be boolean.",
                    "child_nn_availability_invalid",
                    response_index=index,
                    observed={"move": move_name, "availableType": type(child_nn.get("available")).__name__},
                )
            selection = require_mapping(
                detail.get("selection"),
                f"response[{index}].diagnostics.moveDetails[{detail_index}].selection",
            )
            for field in (
                "preLcb", "postLcb", "playSelectionValue", "lcbCandidateEligible",
                "lcbAdjustmentApplied", "utilityLcb", "lcbRadius",
            ):
                if field not in selection:
                    fail(
                        f"{request_id}: moveDetails[{detail_index}].selection is missing {field!r}.",
                        "selection_diagnostic_field_missing",
                        response_index=index,
                        observed={"move": move_name, "missingField": field},
                    )

        move_infos = require_sequence(response.get("moveInfos"), f"response[{index}].moveInfos")
        if not move_infos:
            fail(
                f"{request_id}: moveInfos is empty.",
                "move_infos_empty",
                response_index=index,
                observed={"moveInfoCount": 0},
            )
        move_info_by_move: dict[str, Mapping[str, Any]] = {}
        for move_index, move in enumerate(move_infos):
            move_info = require_mapping(move, f"moveInfos[{move_index}]")
            for field in ("move", "visits", "edgeVisits", "order", "playSelectionValue"):
                if field not in move_info:
                    fail(
                        f"{request_id}: moveInfos[{move_index}] is missing {field!r}.",
                        "move_info_field_missing",
                        response_index=index,
                        observed={"moveIndex": move_index, "missingField": field},
                    )
            for field in ("visits", "edgeVisits", "order"):
                if isinstance(move_info[field], bool) or not isinstance(move_info[field], int):
                    fail(
                        f"{request_id}: moveInfos[{move_index}].{field} must be an integer.",
                        "move_info_integer_field_invalid",
                        response_index=index,
                        observed={"moveIndex": move_index, "field": field,
                                  "actualValue": move_info[field]},
                    )
                if move_info[field] < 0:
                    fail(
                        f"{request_id}: moveInfos[{move_index}].{field} cannot be negative.",
                        "move_info_integer_field_negative",
                        response_index=index,
                        observed={"moveIndex": move_index, "field": field,
                                  "actualValue": move_info[field]},
                    )
            selection_value = move_info["playSelectionValue"]
            if isinstance(selection_value, bool) or not isinstance(selection_value, (int, float)):
                fail(
                    f"{request_id}: moveInfos[{move_index}].playSelectionValue must be numeric.",
                    "play_selection_value_not_numeric",
                    response_index=index,
                    observed={"moveIndex": move_index, "actualValue": selection_value},
                )
            move_name = move_info.get("move")
            if not isinstance(move_name, str):
                fail(
                    f"{request_id}: moveInfos[{move_index}].move must be a string.",
                    "move_info_move_invalid",
                    response_index=index,
                    observed={"moveIndex": move_index, "actualType": type(move_name).__name__},
                )
            if move_name in move_info_by_move:
                fail(
                    f"{request_id}: moveInfos contains duplicate move {move_name!r}.",
                    "duplicate_move_info",
                    response_index=index,
                    observed={"move": move_name, "moveIndex": move_index},
                )
            move_info_by_move[move_name] = move_info

        if set(detail_by_move) != set(move_info_by_move):
            fail(
                f"{request_id}: diagnostics.moveDetails move set does not match moveInfos.",
                "move_detail_move_set_mismatch",
                response_index=index,
                observed={
                    "moveInfoCount": len(move_info_by_move),
                    "moveDetailCount": len(detail_by_move),
                    "moveInfosOnly": ",".join(sorted(set(move_info_by_move) - set(detail_by_move))[:32]),
                    "moveDetailsOnly": ",".join(sorted(set(detail_by_move) - set(move_info_by_move))[:32]),
                },
            )
        for move_name, detail in detail_by_move.items():
            selected_value = detail["selection"].get("playSelectionValue")
            ordinary_value = move_info_by_move[move_name]["playSelectionValue"]
            if (isinstance(selected_value, bool) or not isinstance(selected_value, (int, float))
                    or abs(float(selected_value) - float(ordinary_value)) > 1e-8):
                fail(
                    f"{request_id}: moveDetails.selection.playSelectionValue disagrees with moveInfos.",
                    "selection_value_disagreement",
                    response_index=index,
                    observed={
                        "move": move_name,
                        "selectionPlaySelectionValue": selected_value,
                        "moveInfoPlaySelectionValue": ordinary_value,
                    },
                )

        checkpoint = require_mapping(
            diagnostics.get("visitCheckpoint"),
            f"response[{index}].diagnostics.visitCheckpoint",
        )
        actual_root_visits = checkpoint.get("actualRootVisits")
        root_info = response.get("rootInfo")
        root = require_mapping(root_info, f"response[{index}].rootInfo")
        root_visits = root.get("visits")
        if (not isinstance(root_visits, int) or isinstance(root_visits, bool)
                or not isinstance(actual_root_visits, int) or isinstance(actual_root_visits, bool)):
            fail(
                f"{request_id}: rootInfo.visits and visitCheckpoint.actualRootVisits must be integers.",
                "root_visit_count_not_integer",
                response_index=index,
                observed={"rootInfoVisits": root_visits, "actualRootVisits": actual_root_visits},
            )
        if root_visits != actual_root_visits:
            fail(
                f"{request_id}: visit count disagreement: rootInfo.visits={root_visits}, "
                f"actualRootVisits={actual_root_visits}.",
                "root_visit_count_disagreement",
                response_index=index,
                observed={"rootInfoVisits": root_visits, "actualRootVisits": actual_root_visits,
                          "delta": root_visits - actual_root_visits},
            )
        if actual_root_visits < previous_visits:
            fail(
                f"{request_id}: root visit counts went backwards.",
                "root_visit_count_regression",
                response_index=index,
                observed={"previousRootVisits": previous_visits,
                          "actualRootVisits": actual_root_visits,
                          "delta": actual_root_visits - previous_visits},
            )
        previous_visits = actual_root_visits

        triggered = require_sequence(
            checkpoint.get("triggeredTargets"),
            f"response[{index}].diagnostics.visitCheckpoint.triggeredTargets",
        )
        overshoot = require_sequence(
            checkpoint.get("overshoot"),
            f"response[{index}].diagnostics.visitCheckpoint.overshoot",
        )
        overshoot_by_target: dict[int, int] = {}
        for entry_index, entry in enumerate(overshoot):
            overshoot_entry = require_mapping(
                entry, f"visitCheckpoint.overshoot[{entry_index}]"
            )
            target = overshoot_entry.get("target")
            visits = overshoot_entry.get("visits")
            if (not isinstance(target, int) or isinstance(target, bool)
                    or not isinstance(visits, int) or isinstance(visits, bool)):
                fail(
                    f"{request_id}: malformed overshoot entry at index {entry_index}.",
                    "malformed_visit_overshoot_entry",
                    response_index=index,
                    observed={"overshootIndex": entry_index,
                              "targetType": type(target).__name__,
                              "visitsType": type(visits).__name__},
                )
            if target in overshoot_by_target:
                fail(
                    f"{request_id}: duplicated overshoot target {target}.",
                    "duplicate_visit_overshoot_target",
                    response_index=index,
                    observed={"target": target},
                )
            overshoot_by_target[target] = visits

        for target_value in triggered:
            if not isinstance(target_value, int) or isinstance(target_value, bool) or target_value not in targets:
                fail(
                    f"{request_id}: unexpected triggered target {target_value!r}.",
                    "unexpected_triggered_visit_target",
                    response_index=index,
                    observed={"triggeredTarget": target_value,
                              "configuredTargets": ",".join(str(value) for value in targets)},
                )
            target = int(target_value)
            if target in accounted:
                fail(
                    f"{request_id}: target {target} was accounted for twice.",
                    "visit_target_accounted_twice",
                    response_index=index,
                    observed={"target": target},
                )
            if target > actual_root_visits:
                fail(
                    f"{request_id}: target {target} was triggered before it was reached.",
                    "visit_target_triggered_early",
                    response_index=index,
                    observed={"target": target, "actualRootVisits": actual_root_visits},
                )
            if overshoot_by_target.get(target) != actual_root_visits - target:
                fail(
                    f"{request_id}: incorrect overshoot for target {target}; "
                    f"expected {actual_root_visits - target}, got {overshoot_by_target.get(target)!r}.",
                    "visit_target_overshoot_mismatch",
                    response_index=index,
                    observed={"target": target, "actualRootVisits": actual_root_visits,
                              "expectedOvershoot": actual_root_visits - target,
                              "actualOvershoot": overshoot_by_target.get(target)},
                )
            accounted.add(target)

        if set(overshoot_by_target) != set(triggered):
            fail(
                f"{request_id}: triggeredTargets and overshoot target sets differ.",
                "triggered_overshoot_target_set_mismatch",
                response_index=index,
                observed={"triggeredTargets": ",".join(str(value) for value in triggered),
                          "overshootTargets": ",".join(str(value) for value in sorted(overshoot_by_target))},
            )

        pending = checkpoint.get("pendingTargets")
        if response.get("isDuringSearch") is True:
            pending_set = require_target_set(
                pending,
                f"response[{index}].diagnostics.visitCheckpoint.pendingTargets",
                index,
            )
            expected_pending = set(targets) - accounted
            if pending_set != expected_pending:
                fail(
                    f"{request_id}: pendingTargets mismatch; expected {sorted(expected_pending)}, "
                    f"received {sorted(pending_set)}.",
                    "pending_visit_targets_mismatch",
                    response_index=index,
                    observed={"expectedPendingTargets": ",".join(map(str, sorted(expected_pending))),
                              "actualPendingTargets": ",".join(map(str, sorted(pending_set)))},
                )
            partial_count += 1
        else:
            final_visits = actual_root_visits
            unreached_set = require_target_set(
                checkpoint.get("unreachedTargets"),
                f"response[{index}].diagnostics.visitCheckpoint.unreachedTargets",
                index,
            )
            expected_unreached = set(targets) - accounted
            if unreached_set != expected_unreached:
                fail(
                    f"{request_id}: unreachedTargets mismatch; expected {sorted(expected_unreached)}, "
                    f"received {sorted(unreached_set)}.",
                    "unreached_visit_targets_mismatch",
                    response_index=index,
                    observed={"expectedUnreachedTargets": ",".join(map(str, sorted(expected_unreached))),
                              "actualUnreachedTargets": ",".join(map(str, sorted(unreached_set)))},
                )
            accounted.update(unreached_set)

    if accounted != set(targets):
        fail(
            f"{request_id}: visit thresholds were not fully accounted for: "
            f"{sorted(set(targets) - accounted)}.",
            "visit_targets_not_fully_accounted",
            observed={"configuredTargets": ",".join(map(str, targets)),
                      "accountedTargets": ",".join(map(str, sorted(accounted))),
                      "unaccountedTargets": ",".join(map(str, sorted(set(targets) - accounted)))},
        )
    final_response = final_responses[0]
    final_checkpoint = require_mapping(
        require_mapping(final_response.get("diagnostics"), "final.diagnostics").get("visitCheckpoint"),
        "final.diagnostics.visitCheckpoint",
    )
    all_triggered = tuple(
        sorted(
            {
                int(value)
                for response in responses
                for value in require_mapping(
                    require_mapping(response.get("diagnostics"), "diagnostics").get("visitCheckpoint"),
                    "diagnostics.visitCheckpoint",
                ).get("triggeredTargets", [])
            }
        )
    )
    unreached_targets = tuple(
        int(value) for value in final_checkpoint.get("unreachedTargets", [])
    )
    if final_visits is None:
        fail(
            f"{request_id}: final root visit count is missing.",
            "final_root_visit_count_missing",
        )

    return ValidatedAnalysis(
        model=model_name,
        position_id=position.position_id,
        turn=position.turn,
        partial_reports=partial_count,
        final_root_visits=final_visits,
        triggered_targets=all_triggered,
        unreached_targets=unreached_targets,
    )


def validate_analysis_stream(
    responses: Sequence[object],
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
    targets: Sequence[int] = VISIT_TARGETS,
) -> ValidatedAnalysis:
    """Validate one analysis stream and attach evidence even for malformed shapes."""
    try:
        parsed_responses: list[Mapping[str, Any]] = []
        for response_index, raw_response in enumerate(responses):
            parsed = validate_analysis_wire_message(
                raw_response,
                request_id=request_id,
                model_name=model_name,
                position=position,
                response_index=response_index,
            )
            if parsed is not None:
                parsed_responses.append(parsed)
        return _validate_analysis_stream_impl(
            parsed_responses,
            request_id=request_id,
            model_name=model_name,
            position=position,
            targets=targets,
        )
    except SanityCheckError:
        raise
    except Exception as exc:
        raise check_error(
            "KataGo analysis response could not be fully evaluated by the protocol validator.",
            check_id=_ANALYSIS_CHECK_ID,
            failure_code="validator_unexpected_exception",
            outcome=CheckOutcome.UNEVALUABLE,
            context={
                "requestId": request_id,
                "modelInternalName": model_name,
                "positionId": position.position_id,
                "turn": position.turn,
                "responseCount": len(responses),
            },
            observed={"exceptionType": type(exc).__name__},
        ) from exc


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:12]}"


def build_analysis_request(
    position: AnalysisPosition,
    *,
    model_name: str,
    max_visits: int,
    targets: Sequence[int] = VISIT_TARGETS,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "id": _new_id(f"sanity-p{position.position_id}-t{position.turn}"),
        "model": model_name,
        **position.request_fields(),
        "maxVisits": max_visits,
        "includeDiagnostics": {"version": 1, "level": "rootMoves"},
        "reportAtVisits": list(targets),
    }
    return request
