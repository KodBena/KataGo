from __future__ import annotations

import pytest

from katago_sanity_check import (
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
    overshoot = [{"target": target, "visits": visits - target} for target in triggered]
    move = {"move": "D4", "visits": 40, "edgeVisits": 50, "order": 0, "playSelectionValue": 0.9}
    return {
        "id": "test-analysis",
        "turnNumber": 42,
        "isDuringSearch": during,
        "model": {"internalName": NEW},
        "perspective": {"requested": "sideToMove", "resolvedPlayer": "BLACK"},
        "diagnostics": {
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
                "ordinaryHead": [1.0] + [0.0] * 361,
                "optimisticHead": {"status": "available", "probabilities": [1.0] + [0.0] * 361},
                "afterOptimismBlend": [1.0] + [0.0] * 361,
                "effectiveRootPrior": [1.0] + [0.0] * 361,
                "passIndex": 361,
            },
            "moveDetails": {
                "D4": {
                    "childNN": {"status": "available", "winrate": 0.51},
                    "selection": {"preLcb": 0.3, "postLcb": 0.9},
                }
            },
            "visitCheckpoint": {
                "actualRootVisits": visits,
                "triggeredTargets": triggered,
                "overshoot": overshoot,
                "pendingTargets": pending,
                **({"unreachedTargets": unreached} if unreached is not None else {}),
            },
        },
        "moveInfos": [move],
        "rootInfo": {"visits": visits},
    }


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
    del final["diagnostics"]["moveDetails"]["D4"]["childNN"]
    with pytest.raises(SanityCheckError, match="childNN"):
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )


def test_sgf_to_gtp_coordinate_conversion_skips_i_and_flips_rows() -> None:
    from katago_sanity_check import _sgf_point_to_gtp

    assert _sgf_point_to_gtp((0, 0), 19, 19) == "A19"
    assert _sgf_point_to_gtp((18, 18), 19, 19) == "T1"
    assert _sgf_point_to_gtp((0, 25), 26, 19) == "AA19"


def test_analysis_stream_rejects_incorrect_policy_vector_length() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["diagnostics"]["policy"]["ordinaryHead"] = [1.0, 0.0]
    with pytest.raises(SanityCheckError, match="probability array"):
        validate_analysis_stream(
            [final], request_id="test-analysis", model_name=NEW, position=position
        )


def test_analysis_stream_allows_missing_optimistic_head_only_when_marked_unavailable() -> None:
    position = AnalysisPosition(17, 19, 19, (), (("B", "D4"),), 42, "tromp-taylor", 7.5, None, "SGF.RU")
    final = _response(during=False, visits=1042, triggered=[500, 1000], pending=[], unreached=[])
    final["diagnostics"]["policy"]["optimisticHead"] = {"status": "unavailable"}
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

    from katago_sanity_check import RawPositionRecord, parse_sgf_position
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

    from katago_sanity import decode_sgf_game, select_analysis_position
    from katago_sanity_check import RawPositionRecord

    decoded = decode_sgf_game(
        RawPositionRecord(position_id=456, sgf="(;FF[4]GM[1]SZ[19];B[dc])", ruleset=None),
        default_rules="tromp-taylor",
    )
    assert decoded.moves == (("B", "D17"),)
    assert not hasattr(decoded, "turn")

    selected = select_analysis_position(decoded, rng=random.Random(1))
    assert selected.turn == 0
    assert selected.moves == decoded.moves
