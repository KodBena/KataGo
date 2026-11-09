#!/usr/bin/env python3
"""Compatibility entry point; reusable implementation lives in katago_sanity."""

from katago_sanity import (
    AnalysisPosition,
    CheckOutcome,
    DecodedSgfGame,
    EvidenceExample,
    EvidenceFact,
    FailureEvidence,
    ParseFailureSummary,
    RawPositionRecord,
    SanityCheckConfig,
    SanityCheckError,
    ValidatedAnalysis,
    build_analysis_request,
    decode_sgf_game,
    parse_sgf_position,
    run_sanity_check,
    select_analysis_position,
    validate_analysis_stream,
    validate_models_response,
    validate_search_params_response,
)
from katago_sanity.adapters.postgres import PostgresPositionSource
from katago_sanity.adapters.websocket import WebSocketAnalysisClient
from katago_sanity.analysis import (
    _contains_key,
    _contains_probability_vector,
    _require_container,
    _require_mapping,
    _require_sequence,
)
from katago_sanity.audit import JsonlAuditLog
from katago_sanity.cli import build_argument_parser, main
from katago_sanity.ports import AnalysisTransport, PositionSource
from katago_sanity.settings import (
    DIAGNOSTIC_POLICY_FIELDS,
    EXPECTED_MODELS,
    MOVE_DETAIL_FIELDS,
    RESEARCH_PARAM_FIELDS,
    VISIT_TARGETS,
)
from katago_sanity.sgf import _gtp_column, _sgf_point_to_gtp

if __name__ == "__main__":
    raise SystemExit(main())
