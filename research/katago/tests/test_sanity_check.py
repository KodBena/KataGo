from __future__ import annotations

import pytest

from katago_research import (
    AnalysisPosition,
    SanityCheckError,
    build_analysis_request,
    validate_analysis_stream,
    validate_models_response,
    validate_search_params_response,
)

NEW = "kata1-tf3-b11c768-s12382M-d6533M"
OLD = "kata1-tf3-b11c768-s12002M-d6304M"


def _response(*, during: bool, visits: int, triggered: list[int], pending: list[int], unreached: list[int] | None = None):
    """Synthetic fixture transcribed from the inspected C++ serializer field paths; not a captured engine response."""
    overshoot = [{"target": target, "visits": visits - target} for target in triggered]
    move = {"move": "D4", "visits": 40, "edgeVisits": 50, "order": 0, "playSelectionValue": 0.9}
    return {
        "id": "test-analysis",
        "turnNumber": 42,
        "isDuringSearch": during,
        "diagnostics": {
            "schemaVersion": 1,
            "model": {"internalName": NEW},
            "perspective": {"requested": "sideToMove", "resolvedPlayer": "BLACK"},
            "searchParams": {
                "policyOptimism": 0.2,
                "rootPolicyOptimism": 0.2,
                "useUncertainty": True,
                "useLcbForSelection": True,
                "lcbStdevs": 5.0,
                "minVisitPropForLCB": 0.15,
            },
            "analysisPVLen": 8,
            "policy": {
                "status": "available",
                "arrayOrder": "rowMajorBoardPointsThenPass",
                "boardWidth": 19,
                "boardHeight": 19,
                "passIndex": 361,
                "illegalOrOutOfBoard": "null",
                "ordinaryHead": [1.0] + [0.0] * 361,
                "optimisticHead": {"status": "available", "distribution": [1.0] + [0.0] * 361},
                "afterOptimismBlend": [1.0] + [0.0] * 361,
                "effectiveRootPrior": [1.0] + [0.0] * 361,
                "optimism": {"rootCoefficientUsed": 0.2, "configuredRootCoefficient": 0.2, "nonRootCoefficient": 0.2},
                "effectiveRootPriorProcessing": {"legalMoveFilteringApplied": True},
            },
            "moveDetails": [{
                "move": "D4",
                "childNN": {"available": False, "reason": "childNNOutputUnavailable"},
                "selection": {
                    "preLcb": 0.3,
                    "postLcb": 0.9,
                    "playSelectionValue": 0.9,
                    "lcbCandidateEligible": True,
                    "lcbAdjustmentApplied": True,
                    "utilityLcb": 0.4,
                    "lcbRadius": 0.2,
                },
            }],
            "visitCheckpoint": {
                "actualRootVisits": visits,
                "triggeredTargets": triggered,
                "overshoot": overshoot,
                **({"pendingTargets": pending} if during else {"unreachedTargets": unreached or []}),
            },
        },
        "moveInfos": [move],
        "rootInfo": {"visits": visits},
    }


def test_audit_log_file_is_private_on_posix(tmp_path) -> None:
    import os
    import stat

    from katago_research.audit import JsonlAuditLog

    if os.name != "posix":
        pytest.skip("POSIX file modes are not meaningful on this platform")

    path = tmp_path / "private-audit.jsonl"
    audit = JsonlAuditLog(path)
    audit.write({"event": "test"})
    audit.close()

    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_models_response_requires_both_expected_names() -> None:
    validate_models_response({"models": [{"internalName": NEW}, {"internalName": OLD}]})
    with pytest.raises(SanityCheckError, match="missing"):
        validate_models_response({"models": [{"internalName": NEW}]})


def test_search_params_requires_schema_v1_and_startup_params() -> None:
    assert validate_search_params_response({
        "schemaVersion": 1,
        "startupDefaults": {"searchParams": {
            "policyOptimism": 0.2,
            "rootPolicyOptimism": 0.2,
            "useUncertainty": True,
            "useLcbForSelection": True,
            "lcbStdevs": 5.0,
            "minVisitPropForLCB": 0.15,
        }},
    }) == 1
    with pytest.raises(SanityCheckError, match="schema version"):
        validate_search_params_response({"schemaVersion": 2, "startupDefaults": {"searchParams": {"x": 1}}})


def test_request_uses_diagnostics_and_visit_thresholds() -> None:
    position = AnalysisPosition(
        position_id=17,
        board_x_size=19,
        board_y_size=19,
        initial_stones=(),
        moves=(("B", "D4"), ("W", "Q16")),
        turn=1,
        rules="tromp-taylor",
        komi=7.5,
        initial_player=None,
        rules_source="game_source.ruleset",
    )
    request = build_analysis_request(position, model_name=NEW, max_visits=1200)
    assert request["model"] == NEW
    assert request["includeDiagnostics"] == {"version": 1, "level": "rootMoves"}
    assert request["reportAtVisits"] == [500, 1000]
    assert request["analyzeTurns"] == [1]


def test_analysis_stream_validates_threshold_overshoot_and_final() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    partial = _response(during=True, visits=517, triggered=[500], pending=[1000])
    final = _response(during=False, visits=1042, triggered=[1000], pending=[], unreached=[])
    result = validate_analysis_stream(
        [partial, final], request_id="test-analysis", model_name=NEW, position=position
    )
    assert result.partial_reports == 1
    assert result.final_root_visits == 1042
    assert result.triggered_targets == (500, 1000)
    assert result.unreached_targets == ()


def test_analysis_stream_rejects_root_visit_disagreement() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["rootInfo"]["visits"] = 1000
    with pytest.raises(SanityCheckError, match="visit count disagreement"):
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )


def test_analysis_stream_rejects_missing_child_nn_field() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    del final["diagnostics"]["moveDetails"][0]["childNN"]
    with pytest.raises(SanityCheckError, match="childNN"):
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )


def test_sgf_to_gtp_coordinate_conversion_skips_i_and_flips_rows() -> None:
    from katago_research import _sgf_point_to_gtp

    assert _sgf_point_to_gtp((0, 0), 19, 19) == "A19"
    assert _sgf_point_to_gtp((18, 18), 19, 19) == "T1"
    assert _sgf_point_to_gtp((0, 25), 26, 19) == "AA19"


def test_analysis_stream_rejects_incorrect_policy_vector_length() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["diagnostics"]["policy"]["ordinaryHead"] = [1.0, 0.0]
    with pytest.raises(SanityCheckError, match="vector length"):
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )


def test_analysis_stream_allows_missing_optimistic_head_only_when_marked_unavailable() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["diagnostics"]["policy"]["optimisticHead"] = {
        "status": "unavailable",
        "reason": "modelHasNoDistinctOptimisticPolicyHead",
        "distribution": None,
    }
    result = validate_analysis_stream(
        [final], request_id="test-analysis", model_name=NEW, position=position
    )
    assert result.final_root_visits == 1042


def test_sgfmill_integer_board_size_is_decoded_as_square_board(monkeypatch) -> None:
    """sgfmill 1.1's Sgf_game.get_size() returns int, not (width, height)."""
    import sys
    from types import ModuleType, SimpleNamespace

    class Root:
        def get_setup_stones(self):
            return {(3, 3)}, set(), set()

        def __getitem__(self, index):
            raise IndexError(index)

        def has_property(self, name):
            return False

    class FakeGame:
        def get_root(self):
            return Root()

        def get_size(self):
            return 19

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(
        Sgf_game=SimpleNamespace(from_string=lambda _sgf: FakeGame())
    )
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research import RawPositionRecord, parse_sgf_position
    import random

    position = parse_sgf_position(
        RawPositionRecord(position_id=123, sgf="(;FF[4]GM[1]SZ[19])", ruleset=None),
        rng=random.Random(1),
        default_rules="tromp-taylor",
    )

    assert (position.board_x_size, position.board_y_size) == (19, 19)
    assert position.initial_stones == (("B", "D16"),)
    assert position.turn == 0


def test_sgf_decode_is_turn_independent_and_turn_selection_is_explicit(monkeypatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace
    import random

    class Leaf:
        def get_move(self):
            return "b", (2, 3)

        def __getitem__(self, index):
            raise IndexError(index)

    class Root:
        def get_setup_stones(self):
            return set(), set(), set()

        def __getitem__(self, index):
            if index == 0:
                return Leaf()
            raise IndexError(index)

        def has_property(self, name):
            return False

    class FakeGame:
        def get_root(self):
            return Root()

        def get_size(self):
            return 19

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(
        Sgf_game=SimpleNamespace(from_string=lambda _sgf: FakeGame())
    )
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research import decode_sgf_game, select_analysis_position
    from katago_research import RawPositionRecord

    decoded = decode_sgf_game(
        RawPositionRecord(position_id=456, sgf="(;FF[4]GM[1]SZ[19];B[dc])", ruleset=None),
        default_rules="tromp-taylor",
    )
    assert decoded.moves == (("B", "D17"),)
    assert not hasattr(decoded, "turn")

    selected = select_analysis_position(decoded, rng=random.Random(1))
    assert selected.turn == 0
    assert selected.moves == decoded.moves


def test_analysis_validation_failure_carries_attributable_observations() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["rootInfo"]["visits"] = 1000

    with pytest.raises(SanityCheckError, match="visit count disagreement") as caught:
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "katago.analysis.response_contract"
    assert evidence["failureCode"] == "root_visit_count_disagreement"
    assert evidence["outcome"] == "failed"
    assert evidence["context"]["requestId"] == "test-analysis"
    assert evidence["context"]["modelInternalName"] == NEW
    assert evidence["context"]["positionId"] == 17
    assert evidence["observed"] == {
        "rootInfoVisits": 1000,
        "actualRootVisits": 1042,
        "delta": -42,
    }
    assert "Evidence:" in str(caught.value)


def test_sgf_syntax_failure_captures_structured_evidence_without_raw_sgf(monkeypatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    secret_sgf = "(;FF[4]C[PRIVATE-COMMENT-SHOULD-NOT-BE-LOGGED])"

    class FakeSgfGame:
        @staticmethod
        def from_string(_source):
            raise TypeError("cannot unpack non-iterable int object")

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(Sgf_game=FakeSgfGame)
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research import RawPositionRecord, decode_sgf_game

    with pytest.raises(SanityCheckError, match="SGF syntax parsing failed") as caught:
        decode_sgf_game(
            RawPositionRecord(position_id=7943, sgf=secret_sgf, ruleset=None),
            default_rules="tromp-taylor",
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "sgf.decode"
    assert evidence["failureCode"] == "syntax_parse_failed"
    assert evidence["outcome"] == "failed"
    assert evidence["context"] == {"positionId": 7943, "sgfLength": len(secret_sgf)}
    assert evidence["observed"]["stage"] == "SGF syntax parsing"
    assert evidence["observed"]["exceptionType"] == "TypeError"
    assert evidence["observed"]["exceptionMessageRedacted"] is True
    assert "exceptionMessage" not in evidence["observed"]
    assert secret_sgf not in str(evidence)


def test_sgf_board_size_failure_preserves_internal_api_error_signature(monkeypatch) -> None:
    import sys
    from types import ModuleType, SimpleNamespace

    class FakeGame:
        def get_size(self):
            raise TypeError("cannot unpack non-iterable int object")

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(
        Sgf_game=SimpleNamespace(from_string=lambda _source: FakeGame())
    )
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research import RawPositionRecord, decode_sgf_game

    with pytest.raises(SanityCheckError) as caught:
        decode_sgf_game(
            RawPositionRecord(position_id=7943, sgf="(;FF[4]GM[1]SZ[19])", ruleset=None),
            default_rules="tromp-taylor",
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "sgf.decode"
    assert evidence["failureCode"] == "board_size_decode_failed"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["observed"]["stage"] == "board-size decoding"
    assert evidence["observed"]["exceptionType"] == "TypeError"
    assert evidence["observed"]["exceptionMessage"] == "cannot unpack non-iterable int object"


def test_unexpected_sampling_decoder_error_redacts_sgf_derived_exception_text(monkeypatch) -> None:
    import random

    from katago_research.models import RawPositionRecord
    from katago_research.sampling import sample_analysis_positions
    import katago_research.sampling as sampling

    private_marker = "PRIVATE-SGF-COMMENT-DO-NOT-LOG"

    class FakeSource:
        def sample(self, limit):
            assert limit == 24
            return (RawPositionRecord(66, f"(;FF[4]C[{private_marker}])", None),)

    def unexpected_decode(_record, *, default_rules):
        raise RuntimeError(f"decoder leaked {private_marker}")

    monkeypatch.setattr(sampling, "decode_sgf_game", unexpected_decode)

    with pytest.raises(SanityCheckError, match="Could decode only 0 of 1") as caught:
        sample_analysis_positions(
            FakeSource(), sample_count=1, rng=random.Random(1),
            default_rules="tromp-taylor", seed=11,
        )

    evidence = caught.value.evidence.to_dict()
    item_facts = evidence["examples"][0]["facts"]
    assert item_facts["sourceFailureCode"] == "unexpected_decoder_exception"
    assert item_facts["stage"] == "SGF decode/turn selection"
    assert item_facts["exceptionType"] == "RuntimeError"
    assert item_facts["exceptionMessageRedacted"] is True
    assert private_marker not in str(evidence)
    assert private_marker not in str(caught.value)


def test_sampling_failure_preserves_counterexamples_seed_and_truncation(monkeypatch) -> None:
    import sys
    import random
    from types import ModuleType, SimpleNamespace

    class FakeSgfGame:
        @staticmethod
        def from_string(_source):
            raise ValueError("syntactically invalid SGF")

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(Sgf_game=FakeSgfGame)
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research.sampling import sample_analysis_positions
    from katago_research.models import RawPositionRecord

    class FakeSource:
        def sample(self, limit):
            assert limit == 24
            return tuple(
                RawPositionRecord(
                    position_id=1000 + index,
                    sgf=f"(;FF[4]C[PRIVATE-{index}])",
                    ruleset=None,
                )
                for index in range(12)
            )

    with pytest.raises(SanityCheckError, match="Could decode only 0 of 1") as caught:
        sample_analysis_positions(
            FakeSource(),
            sample_count=1,
            rng=random.Random(7),
            default_rules="tromp-taylor",
            seed=987654,
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "position_sampling.decoded_quota"
    assert evidence["failureCode"] == "insufficient_decodable_positions"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["context"] == {
        "seed": 987654,
        "requestedSamples": 1,
        "candidateLimit": 24,
        "candidateCount": 12,
        "candidatesAttempted": 12,
        "decodedCount": 0,
        "parseFailureCount": 12,
    }
    assert evidence["exampleCount"] == {
        "total": 12,
        "shown": 10,
        "omitted": 2,
        "completeness": "truncated",
    }
    assert evidence["examples"][0]["subject"] == "normalized_position:1000"
    first_facts = evidence["examples"][0]["facts"]
    assert first_facts["sourceCheckId"] == "sgf.decode"
    assert first_facts["sourceFailureCode"] == "syntax_parse_failed"
    assert first_facts["exceptionType"] == "ValueError"
    assert "PRIVATE-" not in str(evidence)


def test_run_failure_audit_preserves_same_structured_evidence(monkeypatch) -> None:
    import asyncio
    import sys
    from pathlib import Path
    from types import ModuleType, SimpleNamespace

    class FakeSgfGame:
        @staticmethod
        def from_string(_source):
            raise TypeError("cannot unpack non-iterable int object")

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(Sgf_game=FakeSgfGame)
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research import SanityCheckConfig, RawPositionRecord, run_sanity_check

    class FakeSource:
        def sample(self, limit):
            return (RawPositionRecord(7943, "(;FF[4]GM[1]SZ[19]C[VERY-PRIVATE-SGF-COMMENT])", None),)

    class FakeAudit:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(dict(event))

        def close(self):
            return None

    audit = FakeAudit()

    async def connect_transport(_url, _timeout):
        raise AssertionError("transport must not be opened when no SGF can be decoded")

    result = asyncio.run(
        run_sanity_check(
            SanityCheckConfig(
                ws_url="ws://unused",
                db_url="postgresql://unused",
                samples=1,
                max_visits=1200,
                seed=4321,
                output=Path("not-written.jsonl"),
            ),
            position_source=FakeSource(),
            connect_transport=connect_transport,
            audit=audit,
        )
    )

    assert result == 1
    failure = next(event for event in audit.events if event["event"] == "run-failed")
    assert failure["status"] == "unevaluable"
    assert failure["evidence"]["context"]["seed"] == 4321
    assert failure["evidence"]["context"]["runSeed"] == 4321
    assert failure["evidence"]["examples"][0]["subject"] == "normalized_position:7943"
    assert "VERY-PRIVATE-SGF-COMMENT" not in repr(failure)
    assert failure["evidence"]["observed"]["actualDecodedCount"] == 0


def test_malformed_visit_checkpoint_is_unevaluable_with_stream_context() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    partial = _response(during=True, visits=517, triggered=[500], pending=[1000])
    partial["diagnostics"]["visitCheckpoint"]["pendingTargets"] = [{"not": "hashable"}]
    final = _response(during=False, visits=1042, triggered=[1000], pending=[], unreached=[])

    with pytest.raises(SanityCheckError) as caught:
        validate_analysis_stream(
            [partial, final], request_id="test-analysis", model_name=NEW, position=position
        )

    evidence = caught.value.evidence.to_dict()
    # The executable wire schema now rejects this before semantic target accounting.
    assert evidence["checkId"] == "katago.analysis.response_schema"
    assert evidence["failureCode"] == "response_schema_unmatched"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["context"]["requestId"] == "test-analysis"
    assert evidence["context"]["positionId"] == 17
    assert evidence["context"]["schemaPath"].endswith("pendingTargets/0")
    assert evidence["context"]["schemaKeyword"] == "type"
    facts = evidence["examples"][0]["facts"]
    assert facts["pendingTargetsState"] == "list"
    assert facts["pendingTargetsCount"] == 1
    assert facts["pendingTargetExamples"] == "0:object(keys=1)"


def test_evidence_text_is_bounded_and_credentials_are_redacted() -> None:
    from katago_research.evidence import CheckOutcome, make_evidence

    evidence = make_evidence(
        check_id="test.check",
        failure_code="unsafe_text",
        outcome=CheckOutcome.FAILED,
        observed={
            "message": "could not connect to postgresql://alice:supersecret@db.example/omega?token=abc123 "
            + ("x" * 500),
        },
    )
    text = evidence.to_dict()["observed"]["message"]
    assert len(text) <= 320
    assert "supersecret" not in text
    assert "abc123" not in text
    assert "alice:***@db.example" in text
    assert evidence.to_dict()["exampleCount"]["completeness"] == "unknown"


def test_configuration_precondition_failure_has_structured_evidence() -> None:
    from katago_research import SanityCheckConfig

    with pytest.raises(SanityCheckError, match="samples must be at least 1") as caught:
        SanityCheckConfig(
            ws_url="ws://localhost:1",
            db_url="postgresql://localhost/unused",
            samples=0,
        )

    assert caught.value.evidence.to_dict()["checkId"] == "sanity_check.configuration"
    assert caught.value.evidence.to_dict()["observed"] == {
        "actualSamples": 0,
        "minimum": 1,
    }


def test_successful_sampling_reports_bounded_nonfatal_parse_failures(monkeypatch) -> None:
    import random
    import sys
    from types import ModuleType, SimpleNamespace

    class Root:
        def get_setup_stones(self):
            return set(), set(), set()

        def __getitem__(self, index):
            raise IndexError(index)

        def has_property(self, name):
            return False

    class GoodGame:
        def get_root(self):
            return Root()

        def get_size(self):
            return 19

    class FakeSgfGame:
        @staticmethod
        def from_string(source):
            if "VALID" not in source:
                raise ValueError("bad SGF")
            return GoodGame()

    sgfmill_module = ModuleType("sgfmill")
    sgfmill_module.sgf = SimpleNamespace(Sgf_game=FakeSgfGame)
    monkeypatch.setitem(sys.modules, "sgfmill", sgfmill_module)

    from katago_research.sampling import sample_analysis_positions
    from katago_research.models import RawPositionRecord

    class FakeSource:
        def sample(self, limit):
            return tuple(
                RawPositionRecord(
                    position_id=2000 + index,
                    sgf=(f"(;C[PRIVATE-{index}])" if index < 11 else "(;C[VALID])"),
                    ruleset=None,
                )
                for index in range(12)
            )

    positions, failures = sample_analysis_positions(
        FakeSource(),
        sample_count=1,
        rng=random.Random(9),
        default_rules="tromp-taylor",
        seed=999,
    )

    assert len(positions) == 1
    assert failures.total_count == 11
    assert len(failures.examples) == 10
    assert failures.omitted_count == 1
    assert failures.to_dict()["completeness"] == "truncated"
    assert "PRIVATE-" not in str(failures.to_dict())


def test_sgf_input_size_limit_is_an_unevaluable_resource_failure() -> None:
    from katago_research import RawPositionRecord, decode_sgf_game
    from katago_research.settings import MAX_SGF_CHARACTERS

    oversized = "x" * (MAX_SGF_CHARACTERS + 1)
    with pytest.raises(SanityCheckError, match="exceeds the configured input-size limit") as caught:
        decode_sgf_game(
            RawPositionRecord(position_id=8181, sgf=oversized, ruleset=None),
            default_rules="tromp-taylor",
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "sgf.decode.resource_limit"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["observed"] == {
        "sgfCharacters": MAX_SGF_CHARACTERS + 1,
        "maximumSgfCharacters": MAX_SGF_CHARACTERS,
    }
    assert oversized not in str(evidence)


def test_audit_log_size_limit_has_structured_evidence(tmp_path, monkeypatch) -> None:
    import katago_research.audit as audit_module
    from katago_research.audit import JsonlAuditLog

    monkeypatch.setattr(audit_module, "MAX_AUDIT_BYTES", 64)
    audit = JsonlAuditLog(tmp_path / "bounded.jsonl")
    try:
        with pytest.raises(SanityCheckError, match="exceed the configured audit-log size limit") as caught:
            audit.write({"event": "large-event", "payload": "x" * 256})
        evidence = caught.value.evidence.to_dict()
        assert evidence["checkId"] == "audit.jsonl.resource_limit"
        assert evidence["failureCode"] == "audit_log_size_limit_reached"
        assert evidence["observed"]["maximumBytes"] == 64
        assert evidence["observed"]["attemptedEventBytes"] > 64
    finally:
        audit.close()


def test_postgres_disposal_failure_does_not_mask_primary_read_evidence(monkeypatch) -> None:
    import sys
    from contextlib import contextmanager
    from types import ModuleType

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @contextmanager
        def begin(self):
            yield self

        def exec_driver_sql(self, statement):
            return None

        def execute(self, *_args, **_kwargs):
            raise RuntimeError("database read failed")

    class Engine:
        def connect(self):
            return Connection()

        def dispose(self):
            raise OSError("connection pool disposal failed")

    sqlalchemy = ModuleType("sqlalchemy")
    sqlalchemy.create_engine = lambda *_args, **_kwargs: Engine()
    sqlalchemy.text = lambda value: value
    monkeypatch.setitem(sys.modules, "sqlalchemy", sqlalchemy)

    from katago_research.adapters.postgres import PostgresPositionSource

    with pytest.raises(SanityCheckError, match="Could not read random SGFs") as caught:
        PostgresPositionSource("postgresql://localhost/unused").sample(24)

    assert caught.value.evidence.failure_code == "postgres_read_failed"
    assert len(caught.value.secondary_evidence) == 1
    secondary = caught.value.secondary_evidence[0].to_dict()
    assert secondary["checkId"] == "database.position_sampling.cleanup"
    assert secondary["failureCode"] == "postgres_client_disposal_failed"
    assert secondary["observed"]["exceptionType"] == "OSError"


def test_postgres_disposal_failure_after_success_has_its_own_evidence(monkeypatch) -> None:
    import sys
    from contextlib import contextmanager
    from types import ModuleType

    statements = []

    class Result:
        def mappings(self):
            return self

        def all(self):
            return []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        @contextmanager
        def begin(self):
            yield self

        def exec_driver_sql(self, statement):
            statements.append(statement)

        def execute(self, *_args, **_kwargs):
            return Result()

    class Engine:
        def connect(self):
            return Connection()

        def dispose(self):
            raise OSError("pool disposal failed")

    sqlalchemy = ModuleType("sqlalchemy")
    sqlalchemy.create_engine = lambda *_args, **_kwargs: Engine()
    sqlalchemy.text = lambda value: value
    monkeypatch.setitem(sys.modules, "sqlalchemy", sqlalchemy)

    from katago_research.adapters.postgres import PostgresPositionSource

    with pytest.raises(SanityCheckError, match="Could not dispose the PostgreSQL client") as caught:
        PostgresPositionSource("postgresql://localhost/unused").sample(24)

    assert caught.value.evidence.failure_code == "postgres_client_disposal_failed"
    assert "SET TRANSACTION READ ONLY" in statements
    assert "SET LOCAL statement_timeout = '30s'" in statements


def test_websocket_connect_failure_does_not_echo_url_path_or_query_token(monkeypatch) -> None:
    import asyncio
    import sys
    from types import ModuleType

    from katago_research.adapters.websocket import WebSocketAnalysisClient

    secret = "VERY-PRIVATE-TOKEN"
    private_path = "/private/account/path"

    class FakeWebsockets(ModuleType):
        async def connect(self, *_args, **_kwargs):
            raise RuntimeError(
                f"connection failed for wss://user:password@engine.example:9443"
                f"{private_path}?token={secret}"
            )

    monkeypatch.setitem(sys.modules, "websockets", FakeWebsockets("websockets"))

    with pytest.raises(SanityCheckError) as caught:
        asyncio.run(
            WebSocketAnalysisClient.connect(
                f"wss://user:password@engine.example:9443{private_path}?token={secret}",
                timeout_seconds=5,
            )
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "transport.websocket.connect"
    assert evidence["context"] == {
        "scheme": "wss", "hostname": "engine.example", "port": 9443
    }
    assert evidence["observed"]["exceptionType"] == "RuntimeError"
    assert "exceptionMessage" not in evidence["observed"]
    rendered = str(caught.value) + str(evidence)
    assert secret not in rendered
    assert private_path not in rendered
    assert "password" not in rendered


def test_websocket_frame_message_buffer_is_bounded() -> None:
    import asyncio
    import json

    from katago_research.adapters.websocket import WebSocketAnalysisClient
    from katago_research.settings import MAX_MESSAGES_PER_FRAME

    class FakeWebSocket:
        async def send(self, _message):
            return None

        async def recv(self):
            return "\n".join(
                json.dumps({"id": "req", "isDuringSearch": True})
                for _ in range(MAX_MESSAGES_PER_FRAME + 1)
            )

    client = WebSocketAnalysisClient(FakeWebSocket(), timeout_seconds=1)
    with pytest.raises(SanityCheckError, match="more JSONL messages than the configured limit") as caught:
        asyncio.run(client.request_analysis({"id": "req", "model": NEW, "analyzeTurns": [3]}))

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "transport.websocket.frame_message_limit"
    assert evidence["observed"]["maximumMessagesPerFrame"] == MAX_MESSAGES_PER_FRAME
    assert evidence["context"]["messagesDecodedBeforeLimit"] == MAX_MESSAGES_PER_FRAME
    assert len(client._decoded_messages) <= MAX_MESSAGES_PER_FRAME


def test_analysis_transport_failure_is_enriched_with_position_and_model_context() -> None:
    import asyncio

    from katago_research.engine_workflow import analyze_position_for_models
    from katago_research.evidence import CheckOutcome
    from katago_research.errors import check_error

    position = AnalysisPosition(
        1701, 19, 19, (), (("B", "D4"),), 1, "tromp-taylor", 7.5, None, "SGF.RU"
    )

    class FailingTransport:
        async def request_analysis(self, request):
            raise check_error(
                "response timed out",
                check_id="transport.websocket.receive",
                failure_code="response_timeout",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"timeoutSeconds": 3},
            )

    class FakeAudit:
        def write(self, _event):
            return None

    with pytest.raises(SanityCheckError) as caught:
        asyncio.run(
            analyze_position_for_models(
                FailingTransport(), FakeAudit(), position, max_visits=1200
            )
        )

    context = caught.value.evidence.to_dict()["context"]
    assert context["requestId"].startswith("sanity-p1701-t1-")
    assert context["action"] == "analyze"
    assert context["model"] == NEW
    assert context["positionId"] == 1701
    assert context["turn"] == 1
    assert context["boardXSize"] == 19
    assert context["boardYSize"] == 19


def test_evidence_rejects_lazy_iterables_and_declares_display_truncation() -> None:
    from katago_research.evidence import (
        EvidenceExample,
        EvidenceFact,
        make_evidence,
        render_evidence_summary,
    )

    with pytest.raises(TypeError, match="bounded Sequence"):
        make_evidence(
            check_id="test.unbounded",
            failure_code="must_reject_generator",
            context=(EvidenceFact("x", i) for i in range(1000)),
        )

    from collections.abc import Sequence

    class OversizedSequence(Sequence):
        def __len__(self):
            return 33

        def __getitem__(self, _index):
            raise AssertionError("oversized evidence sequence must be rejected before copying")

    with pytest.raises(ValueError, match="evidence fact count exceeds"):
        make_evidence(
            check_id="test.bounded",
            failure_code="reject_before_copy",
            context=OversizedSequence(),
        )

    with pytest.raises(ValueError, match="max_examples"):
        make_evidence(
            check_id="test.bounded_examples",
            failure_code="reject_unbounded_example_limit",
            max_examples=1_000_000,
        )

    with pytest.raises(ValueError, match="total_examples"):
        make_evidence(
            check_id="test.invalid_count",
            failure_code="reject_negative_total",
            total_examples=-1,
        )

    examples = tuple(
        EvidenceExample(subject=f"position:{index}", facts=(EvidenceFact("n", index),))
        for index in range(5)
    )
    evidence = make_evidence(
        check_id="test.rendering",
        failure_code="bounded_human_projection",
        examples=examples,
        total_examples=5,
    )
    summary = render_evidence_summary(evidence)
    assert "rendered 3 of 5 retained examples" in summary


def test_run_failed_audit_event_preserves_secondary_adapter_evidence() -> None:
    import asyncio
    from pathlib import Path

    from katago_research import SanityCheckConfig, run_sanity_check
    from katago_research.errors import check_error
    from katago_research.evidence import CheckOutcome

    primary = check_error(
        "database read failed",
        check_id="database.position_sampling.read",
        failure_code="postgres_read_failed",
        outcome=CheckOutcome.UNEVALUABLE,
        context={"candidateLimit": 24},
    )
    secondary = check_error(
        "database pool disposal failed",
        check_id="database.position_sampling.cleanup",
        failure_code="postgres_client_disposal_failed",
        outcome=CheckOutcome.UNEVALUABLE,
    )
    primary.add_secondary_evidence(secondary.evidence)

    class FailingSource:
        def sample(self, _limit):
            raise primary

    class FakeAudit:
        def __init__(self):
            self.events = []

        def write(self, event):
            self.events.append(dict(event))

    audit = FakeAudit()

    async def unused_transport(_url, _timeout):
        raise AssertionError("transport should not be opened")

    status = asyncio.run(
        run_sanity_check(
            SanityCheckConfig(
                ws_url="ws://unused",
                db_url="postgresql://unused",
                samples=1,
                max_visits=1200,
                seed=71,
                output=Path("unused.jsonl"),
            ),
            position_source=FailingSource(),
            connect_transport=unused_transport,
            audit=audit,
        )
    )

    assert status == 1
    failed_event = next(item for item in audit.events if item["event"] == "run-failed")
    assert failed_event["evidence"]["failureCode"] == "postgres_read_failed"
    assert failed_event["secondaryEvidence"][0]["failureCode"] == "postgres_client_disposal_failed"


def test_audit_sink_failure_evidence_is_preserved_on_stderr(capsys) -> None:
    import asyncio
    from pathlib import Path

    from katago_research import SanityCheckConfig, run_sanity_check
    from katago_research.errors import check_error
    from katago_research.evidence import CheckOutcome

    class FailingSource:
        def sample(self, _limit):
            raise check_error(
                "source unavailable",
                check_id="database.position_sampling.read",
                failure_code="postgres_read_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"candidateLimit": 24},
            )

    class FailingAudit:
        def write(self, _event):
            raise check_error(
                "audit log is full",
                check_id="audit.jsonl.resource_limit",
                failure_code="audit_log_size_limit_reached",
                outcome=CheckOutcome.UNEVALUABLE,
                observed={"maximumBytes": 512 * 1024 * 1024},
            )

    async def unused_transport(_url, _timeout):
        raise AssertionError("transport should not be opened")

    status = asyncio.run(
        run_sanity_check(
            SanityCheckConfig(
                ws_url="ws://unused",
                db_url="postgresql://unused",
                samples=1,
                max_visits=1200,
                seed=18,
                output=Path("unused.jsonl"),
            ),
            position_source=FailingSource(),
            connect_transport=unused_transport,
            audit=FailingAudit(),
        )
    )

    assert status == 1
    stderr = capsys.readouterr().err
    assert '"checkId":"database.position_sampling.read"' in stderr
    assert '"checkId":"audit.jsonl.resource_limit"' in stderr
    assert '"maximumBytes":536870912' in stderr


def test_unexpected_validator_exception_still_has_request_and_position_evidence() -> None:
    position = AnalysisPosition(27, 19, 19, (), (('B', 'D4'),), 7, 'tromp-taylor', 7.5, None, 'SGF.RU')

    class BrokenResponse(dict):
        def get(self, key, default=None):
            if key == "isDuringSearch":
                raise RuntimeError("response adapter accessor failed")
            return super().get(key, default)

    valid_response = _response(
        during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[]
    )
    with pytest.raises(SanityCheckError) as caught:
        validate_analysis_stream(
            [BrokenResponse(valid_response)],
            request_id="test-analysis",
            model_name=NEW,
            position=position,
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["failureCode"] == "validator_unexpected_exception"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["context"]["requestId"] == "test-analysis"
    assert evidence["context"]["positionId"] == 27
    assert evidence["observed"]["exceptionType"] == "RuntimeError"
    assert "exceptionMessage" not in evidence["observed"]


def test_cli_argument_parse_failure_has_evidence_without_echoing_value(monkeypatch, capsys) -> None:
    import sys

    from katago_research.cli import main

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sanity_check.py",
            "--ws-url",
            "ws://localhost:1242",
            "--db-url",
            "postgresql://localhost/omegago",
            "--samples",
            "do-not-echo-this-input",
        ],
    )

    assert main() == 2
    stderr = capsys.readouterr().err
    assert '"checkId":"sanity_check.cli.arguments"' in stderr
    assert '"failureCode":"argument_parse_failed"' in stderr
    assert '"parserErrorKind":"invalid_argument_value"' in stderr
    assert '"argumentNames":"--samples"' in stderr
    assert "do-not-echo-this-input" not in stderr


def test_cli_missing_database_url_has_structured_precondition(monkeypatch, capsys) -> None:
    import sys

    from katago_research.cli import main

    monkeypatch.delenv("RESEARCH_DATABASE_URL", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["sanity_check.py", "--ws-url", "ws://localhost:1242"]
    )

    assert main() == 2
    stderr = capsys.readouterr().err
    assert '"checkId":"sanity_check.cli.preconditions"' in stderr
    assert '"failureCode":"database_url_missing"' in stderr
    assert '"environmentVariableConfigured":false' in stderr


def test_configuration_rejects_non_finite_timeout_with_evidence() -> None:
    from katago_research import SanityCheckConfig

    with pytest.raises(SanityCheckError, match="timeout must be finite") as caught:
        SanityCheckConfig(
            ws_url="ws://localhost:1242",
            db_url="postgresql://localhost/omegago",
            timeout=float("nan"),
        )

    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "sanity_check.configuration"
    assert evidence["failureCode"] == "timeout_not_finite"
    assert evidence["observed"] == {
        "actualTimeout": "nan",
        "finite": False,
    }


def test_sampling_and_database_adapter_reject_non_integer_resource_limits() -> None:
    import random

    from katago_research.adapters.postgres import PostgresPositionSource
    from katago_research.sampling import sample_analysis_positions

    with pytest.raises(SanityCheckError) as sample_error:
        sample_analysis_positions(
            object(), sample_count=True, rng=random.Random(1), default_rules="tromp-taylor"
        )
    assert sample_error.value.evidence.failure_code == "sample_count_not_integer"

    with pytest.raises(SanityCheckError) as db_error:
        PostgresPositionSource("postgresql://unused").sample(True)
    assert db_error.value.evidence.failure_code == "candidate_limit_out_of_range"


def test_configuration_handles_huge_timeout_without_masking_evidence() -> None:
    from katago_research import SanityCheckConfig

    with pytest.raises(SanityCheckError) as caught:
        SanityCheckConfig(
            ws_url="ws://localhost:1242",
            db_url="postgresql://localhost/omegago",
            timeout=10**1000,
        )

    assert caught.value.evidence.failure_code == "timeout_not_finite"
    assert caught.value.evidence.to_dict()["observed"]["finite"] is False


def test_diagnostics_v1_schema_and_generated_types_match_serializer_shape_fixture() -> None:
    from pathlib import Path

    from jsonschema import Draft202012Validator
    from katago_research.protocol.analysis_response import _SCHEMA
    from katago_research.protocol.generate_types import render_types

    response = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    Draft202012Validator(_SCHEMA).validate(response)
    generated = Path(__file__).parents[1] / "katago_research" / "protocol_types.py"
    assert generated.read_text(encoding="utf-8") == render_types(_SCHEMA)
    assert "model" not in response
    assert "perspective" not in response
    assert response["diagnostics"]["model"]["internalName"] == NEW


def test_no_results_is_metadata_only_and_yields_unevaluable_measurement() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    no_results = {
        "id": "test-analysis",
        "turnNumber": 42,
        "isDuringSearch": False,
        "noResults": True,
        "diagnostics": {
            "schemaVersion": 1,
            "model": {"internalName": NEW},
            "perspective": {"requested": "sideToMove", "resolvedPlayer": "BLACK"},
            "analysisPVLen": 8,
            "searchParams": {
                "policyOptimism": 0.2,
                "rootPolicyOptimism": 0.2,
                "useUncertainty": True,
                "useLcbForSelection": True,
                "lcbStdevs": 5.0,
                "minVisitPropForLCB": 0.15,
            },
            "visitCheckpoint": {
                "actualRootVisits": None,
                "triggeredTargets": [],
                "overshoot": [],
                "unreachedTargets": [500, 1000],
            },
        },
    }
    from jsonschema import Draft202012Validator
    from katago_research.protocol.analysis_response import _SCHEMA

    Draft202012Validator(_SCHEMA).validate(no_results)
    with pytest.raises(SanityCheckError) as caught:
        validate_analysis_stream(
            [no_results], request_id="test-analysis", model_name=NEW, position=position
        )
    evidence = caught.value.evidence.to_dict()
    assert evidence["failureCode"] == "analysis_returned_no_results"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["observed"]["actualRootVisits"] is None
    assert evidence["observed"]["moveInfosPresent"] is False
    assert evidence["observed"]["rootInfoPresent"] is False


def test_schema_mismatch_evidence_distinguishes_absent_and_null_model_fields() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    response = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    del response["diagnostics"]["model"]
    response["model"] = None
    with pytest.raises(SanityCheckError) as caught:
        validate_analysis_stream(
            [response], request_id="test-analysis", model_name=NEW, position=position
        )
    evidence = caught.value.evidence.to_dict()
    assert evidence["checkId"] == "katago.analysis.response_schema"
    assert evidence["failureCode"] == "response_schema_unmatched"
    assert evidence["outcome"] == "unevaluable"
    assert evidence["examples"][0]["facts"]["diagnosticsModelState"] == "absent"
    assert evidence["examples"][0]["facts"]["topLevelModelState"] == "null"
    assert "diagnosticsKeys" in evidence["examples"][0]["facts"]


def test_analysis_stream_ignores_valid_engine_warning_envelopes() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    warning = {
        "id": "test-analysis",
        "field": "rules",
        "warning": "Rules were not supported by model; using supported rules.",
    }
    partial = _response(during=True, visits=517, triggered=[500], pending=[1000])
    final = _response(during=False, visits=1042, triggered=[1000], pending=[], unreached=[])
    result = validate_analysis_stream(
        [warning, partial, final],
        request_id="test-analysis",
        model_name=NEW,
        position=position,
    )
    assert result.partial_reports == 1
    assert result.final_root_visits == 1042


def test_websocket_analysis_stream_preserves_warning_before_result() -> None:
    import asyncio
    import json

    from katago_research.adapters.websocket import WebSocketAnalysisClient

    warning = {
        "id": "req",
        "field": "rules",
        "warning": "Rules were not supported; using the model-supported rules.",
    }
    final = {"id": "req", "isDuringSearch": False}

    class FakeWebSocket:
        def __init__(self):
            self.frames = iter((json.dumps(warning), json.dumps(final)))

        async def send(self, _message):
            return None

        async def recv(self):
            return next(self.frames)

    client = WebSocketAnalysisClient(FakeWebSocket(), timeout_seconds=1)
    responses = asyncio.run(client.request_analysis({"id": "req"}))
    assert responses == [warning, final]
