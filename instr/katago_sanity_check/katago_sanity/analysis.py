from __future__ import annotations

from typing import Any, Mapping, Sequence
from uuid import uuid4

from .errors import SanityCheckError
from .models import AnalysisPosition, ValidatedAnalysis
from .settings import (
    DIAGNOSTIC_POLICY_FIELDS, EXPECTED_MODELS, MOVE_DETAIL_FIELDS,
    RESEARCH_PARAM_FIELDS, VISIT_TARGETS,
)


def _require_mapping(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SanityCheckError(f"{path} must be an object; received {type(value).__name__}.")
    return value


def _require_sequence(value: Any, path: str) -> Sequence[Any]:
    if not isinstance(value, list):
        raise SanityCheckError(f"{path} must be an array; received {type(value).__name__}.")
    return value


def _require_container(value: Any, path: str) -> Mapping[str, Any] | list[Any]:
    if not isinstance(value, (Mapping, list)):
        raise SanityCheckError(
            f"{path} must be an object or array; received {type(value).__name__}."
        )
    return value


def _contains_key(value: Any, key: str) -> bool:
    if isinstance(value, Mapping):
        return key in value or any(_contains_key(child, key) for child in value.values())
    if isinstance(value, list):
        return any(_contains_key(child, key) for child in value)
    return False


def _contains_probability_vector(value: Any, expected_length: int) -> bool:
    if isinstance(value, list):
        if len(value) == expected_length and all(
            item is None
            or (not isinstance(item, bool) and isinstance(item, (int, float)))
            for item in value
        ):
            return True
        return any(_contains_probability_vector(item, expected_length) for item in value)
    if isinstance(value, Mapping):
        return any(
            _contains_probability_vector(item, expected_length)
            for item in value.values()
        )
    return False


def validate_models_response(response: Mapping[str, Any]) -> None:
    models = _require_sequence(response.get("models"), "query_models.models")
    names: set[str] = set()
    for index, model in enumerate(models):
        entry = _require_mapping(model, f"query_models.models[{index}]")
        name = entry.get("internalName")
        if isinstance(name, str):
            names.add(name)
            if name in EXPECTED_MODELS and entry.get("usesHumanSLProfile") is True:
                raise SanityCheckError(
                    f"Expected model {name!r} is reported as a human-SL companion, not a searchable model."
                )
    missing = sorted(set(EXPECTED_MODELS) - names)
    if missing:
        raise SanityCheckError(
            "KataGo did not report both expected searchable model internalNames; missing: "
            + ", ".join(missing)
        )


def validate_search_params_response(response: Mapping[str, Any]) -> int:
    version = response.get("schemaVersion", response.get("version"))
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise SanityCheckError(
            f"query_search_params schema version must be 1; received {version!r}."
        )
    defaults = _require_mapping(response.get("startupDefaults"), "startupDefaults")
    params = _require_mapping(defaults.get("searchParams"), "startupDefaults.searchParams")
    if not params:
        raise SanityCheckError("startupDefaults.searchParams is unexpectedly empty.")
    missing = [field for field in RESEARCH_PARAM_FIELDS if field not in params]
    if missing:
        raise SanityCheckError(
            "startupDefaults.searchParams is missing research-relevant settings: "
            + ", ".join(missing)
        )
    return int(version)


def validate_analysis_stream(
    responses: Sequence[Mapping[str, Any]],
    *,
    request_id: str,
    model_name: str,
    position: AnalysisPosition,
    targets: Sequence[int] = VISIT_TARGETS,
) -> ValidatedAnalysis:
    if not responses:
        raise SanityCheckError(f"{request_id}: KataGo returned no analysis responses.")

    final_responses = [response for response in responses if response.get("isDuringSearch") is False]
    if len(final_responses) != 1 or responses[-1] is not final_responses[0]:
        raise SanityCheckError(
            f"{request_id}: expected exactly one final isDuringSearch=false response, last in stream; "
            f"found {len(final_responses)}."
        )

    accounted: set[int] = set()
    previous_visits = -1
    partial_count = 0
    final_visits: int | None = None

    for index, response in enumerate(responses):
        if response.get("id") != request_id:
            raise SanityCheckError(f"{request_id}: response {index} has an unexpected id.")
        if response.get("turnNumber") != position.turn:
            raise SanityCheckError(
                f"{request_id}: turnNumber mismatch; expected {position.turn}, "
                f"received {response.get('turnNumber')!r}."
            )

        actual_model = _require_mapping(response.get("model"), f"response[{index}].model")
        if actual_model.get("internalName") != model_name:
            raise SanityCheckError(
                f"{request_id}: server attributed response to {actual_model.get('internalName')!r}, "
                f"not requested model {model_name!r}."
            )

        perspective = _require_mapping(
            response.get("perspective"), f"response[{index}].perspective"
        )
        if perspective.get("requested") not in {"sideToMove", "white", "black"}:
            raise SanityCheckError(
                f"{request_id}: unexpected requested perspective {perspective.get('requested')!r}."
            )
        if perspective.get("resolvedPlayer") not in {"WHITE", "BLACK"}:
            raise SanityCheckError(
                f"{request_id}: invalid resolvedPlayer {perspective.get('resolvedPlayer')!r}."
            )

        diagnostics = _require_mapping(
            response.get("diagnostics"), f"response[{index}].diagnostics"
        )
        effective_params = _require_mapping(
            diagnostics.get("searchParams"),
            f"response[{index}].diagnostics.searchParams",
        )
        missing_params = [field for field in RESEARCH_PARAM_FIELDS if field not in effective_params]
        if missing_params:
            raise SanityCheckError(
                f"{request_id}: diagnostics.searchParams is missing research-relevant settings: "
                + ", ".join(missing_params)
            )
        analysis_pv_len = diagnostics.get("analysisPVLen")
        if not isinstance(analysis_pv_len, int) or analysis_pv_len <= 0:
            raise SanityCheckError(
                f"{request_id}: diagnostics.analysisPVLen must be a positive integer."
            )

        policy = _require_mapping(diagnostics.get("policy"), f"response[{index}].diagnostics.policy")
        expected_policy_length = position.board_x_size * position.board_y_size + 1
        for field in DIAGNOSTIC_POLICY_FIELDS:
            if field not in policy:
                raise SanityCheckError(
                    f"{request_id}: diagnostics.policy is missing {field!r}."
                )
            policy_value = policy[field]
            optimistic_status = (
                policy_value.get("status")
                if field == "optimisticHead" and isinstance(policy_value, Mapping)
                else None
            )
            if field == "optimisticHead" and optimistic_status == "unavailable":
                continue
            if not _contains_probability_vector(policy_value, expected_policy_length):
                raise SanityCheckError(
                    f"{request_id}: diagnostics.policy.{field} has no board-width*board-height+1 "
                    f"probability array (expected {expected_policy_length} entries)."
                )
        if "passIndex" in policy and policy["passIndex"] != expected_policy_length - 1:
            raise SanityCheckError(
                f"{request_id}: policy.passIndex must equal boardWidth*boardHeight."
            )

        move_details = _require_container(
            diagnostics.get("moveDetails"), f"response[{index}].diagnostics.moveDetails"
        )
        for field in MOVE_DETAIL_FIELDS:
            if not _contains_key(move_details, field):
                raise SanityCheckError(
                    f"{request_id}: diagnostics.moveDetails is missing {field!r}; "
                    "rootMoves evidence is incomplete."
                )

        move_infos = _require_sequence(response.get("moveInfos"), f"response[{index}].moveInfos")
        if not move_infos:
            raise SanityCheckError(f"{request_id}: moveInfos is empty.")
        for move_index, move in enumerate(move_infos):
            move_info = _require_mapping(move, f"moveInfos[{move_index}]")
            for field in ("move", "visits", "edgeVisits", "order", "playSelectionValue"):
                if field not in move_info:
                    raise SanityCheckError(
                        f"{request_id}: moveInfos[{move_index}] is missing {field!r}."
                    )
            for field in ("visits", "edgeVisits", "order"):
                if isinstance(move_info[field], bool) or not isinstance(move_info[field], int):
                    raise SanityCheckError(
                        f"{request_id}: moveInfos[{move_index}].{field} must be an integer."
                    )
                if move_info[field] < 0:
                    raise SanityCheckError(
                        f"{request_id}: moveInfos[{move_index}].{field} cannot be negative."
                    )
            selection_value = move_info["playSelectionValue"]
            if isinstance(selection_value, bool) or not isinstance(selection_value, (int, float)):
                raise SanityCheckError(
                    f"{request_id}: moveInfos[{move_index}].playSelectionValue must be numeric."
                )

        checkpoint = _require_mapping(
            diagnostics.get("visitCheckpoint"),
            f"response[{index}].diagnostics.visitCheckpoint",
        )
        actual_root_visits = checkpoint.get("actualRootVisits")
        root_info = response.get("rootInfo")
        if response.get("noResults") is True:
            if actual_root_visits is not None:
                raise SanityCheckError(
                    f"{request_id}: noResults response must have actualRootVisits=null."
                )
            raise SanityCheckError(f"{request_id}: sampled position returned noResults.")
        root = _require_mapping(root_info, f"response[{index}].rootInfo")
        root_visits = root.get("visits")
        if not isinstance(root_visits, int) or not isinstance(actual_root_visits, int):
            raise SanityCheckError(
                f"{request_id}: rootInfo.visits and visitCheckpoint.actualRootVisits must be integers."
            )
        if root_visits != actual_root_visits:
            raise SanityCheckError(
                f"{request_id}: visit count disagreement: rootInfo.visits={root_visits}, "
                f"actualRootVisits={actual_root_visits}."
            )
        if actual_root_visits < previous_visits:
            raise SanityCheckError(f"{request_id}: root visit counts went backwards.")
        previous_visits = actual_root_visits

        triggered = _require_sequence(
            checkpoint.get("triggeredTargets"),
            f"response[{index}].diagnostics.visitCheckpoint.triggeredTargets",
        )
        overshoot = _require_sequence(
            checkpoint.get("overshoot"),
            f"response[{index}].diagnostics.visitCheckpoint.overshoot",
        )
        overshoot_by_target: dict[int, int] = {}
        for entry_index, entry in enumerate(overshoot):
            overshoot_entry = _require_mapping(
                entry, f"visitCheckpoint.overshoot[{entry_index}]"
            )
            target = overshoot_entry.get("target")
            visits = overshoot_entry.get("visits")
            if not isinstance(target, int) or not isinstance(visits, int):
                raise SanityCheckError(f"{request_id}: malformed overshoot entry {entry!r}.")
            if target in overshoot_by_target:
                raise SanityCheckError(f"{request_id}: duplicated overshoot target {target}.")
            overshoot_by_target[target] = visits

        for target_value in triggered:
            if not isinstance(target_value, int) or target_value not in targets:
                raise SanityCheckError(
                    f"{request_id}: unexpected triggered target {target_value!r}."
                )
            target = int(target_value)
            if target in accounted:
                raise SanityCheckError(f"{request_id}: target {target} was accounted for twice.")
            if target > actual_root_visits:
                raise SanityCheckError(
                    f"{request_id}: target {target} was triggered before it was reached."
                )
            if overshoot_by_target.get(target) != actual_root_visits - target:
                raise SanityCheckError(
                    f"{request_id}: incorrect overshoot for target {target}; "
                    f"expected {actual_root_visits - target}, got {overshoot_by_target.get(target)!r}."
                )
            accounted.add(target)

        if set(overshoot_by_target) != set(triggered):
            raise SanityCheckError(
                f"{request_id}: triggeredTargets and overshoot target sets differ."
            )

        pending = checkpoint.get("pendingTargets")
        if response.get("isDuringSearch") is True:
            pending_values = _require_sequence(
                pending,
                f"response[{index}].diagnostics.visitCheckpoint.pendingTargets",
            )
            pending_set = set(pending_values)
            expected_pending = set(targets) - accounted
            if pending_set != expected_pending:
                raise SanityCheckError(
                    f"{request_id}: pendingTargets mismatch; expected {sorted(expected_pending)}, "
                    f"received {sorted(pending_set)}."
                )
            partial_count += 1
        else:
            final_visits = actual_root_visits
            unreached = _require_sequence(
                checkpoint.get("unreachedTargets"),
                f"response[{index}].diagnostics.visitCheckpoint.unreachedTargets",
            )
            unreached_set = set(unreached)
            expected_unreached = set(targets) - accounted
            if unreached_set != expected_unreached:
                raise SanityCheckError(
                    f"{request_id}: unreachedTargets mismatch; expected {sorted(expected_unreached)}, "
                    f"received {sorted(unreached_set)}."
                )
            accounted.update(unreached_set)

    if accounted != set(targets):
        raise SanityCheckError(
            f"{request_id}: visit thresholds were not fully accounted for: "
            f"{sorted(set(targets) - accounted)}."
        )
    final_response = final_responses[0]
    final_checkpoint = _require_mapping(
        _require_mapping(final_response.get("diagnostics"), "final.diagnostics").get("visitCheckpoint"),
        "final.diagnostics.visitCheckpoint",
    )
    all_triggered = tuple(
        sorted(
            {
                int(value)
                for response in responses
                for value in _require_mapping(
                    _require_mapping(response.get("diagnostics"), "diagnostics").get("visitCheckpoint"),
                    "diagnostics.visitCheckpoint",
                ).get("triggeredTargets", [])
            }
        )
    )
    unreached_targets = tuple(
        int(value) for value in final_checkpoint.get("unreachedTargets", [])
    )
    if final_visits is None:
        raise SanityCheckError(f"{request_id}: final root visit count is missing.")

    return ValidatedAnalysis(
        model=model_name,
        position_id=position.position_id,
        turn=position.turn,
        partial_reports=partial_count,
        final_root_visits=final_visits,
        triggered_targets=all_triggered,
        unreached_targets=unreached_targets,
    )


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
