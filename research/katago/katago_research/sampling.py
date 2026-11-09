from __future__ import annotations

import random
from dataclasses import dataclass
from itertools import islice

from .errors import SanityCheckError, check_error
from .evidence import (
    CheckOutcome,
    EvidenceExample,
    EvidenceFact,
    FailureEvidence,
    make_evidence,
)
from .models import AnalysisPosition, RawPositionRecord
from .ports import PositionSource
from .sgf import decode_sgf_game, select_analysis_position
from .settings import MAX_CANDIDATES, MAX_SAMPLE_COUNT

MAX_PARSE_FAILURE_EXAMPLES = 10


@dataclass(frozen=True, slots=True)
class ParseFailureSummary:
    total_count: int
    examples: tuple[FailureEvidence, ...]

    def __post_init__(self) -> None:
        if self.total_count < len(self.examples):
            raise ValueError("parse failure example count exceeds the exact failure total")
        if len(self.examples) > MAX_PARSE_FAILURE_EXAMPLES:
            raise ValueError("parse failure summary exceeds the configured evidence bound")

    @property
    def omitted_count(self) -> int:
        return self.total_count - len(self.examples)

    def to_dict(self) -> dict[str, object]:
        return {
            "total": self.total_count,
            "shown": len(self.examples),
            "omitted": self.omitted_count,
            "completeness": "exact" if self.omitted_count == 0 else "truncated",
            "items": [item.to_dict() for item in self.examples],
        }


def _parse_failure_example(evidence: FailureEvidence) -> EvidenceExample:
    facts = (
        EvidenceFact("sourceCheckId", evidence.check_id),
        EvidenceFact("sourceFailureCode", evidence.failure_code),
        EvidenceFact("sourceOutcome", evidence.outcome.value),
        *evidence.context,
        *evidence.observed,
    )
    position_id = next(
        (fact.value for fact in evidence.context if fact.key == "positionId"),
        "unknown",
    )
    return EvidenceExample(subject=f"normalized_position:{position_id}", facts=facts)


def sample_analysis_positions(
    source: PositionSource,
    *,
    sample_count: int,
    rng: random.Random,
    default_rules: str,
    seed: int | None = None,
) -> tuple[tuple[AnalysisPosition, ...], ParseFailureSummary]:
    """Read candidates and decode enough positions; retain structured failures."""
    if isinstance(sample_count, bool) or not isinstance(sample_count, int):
        raise check_error(
            "sample_count must be an integer.",
            check_id="position_sampling.request",
            failure_code="sample_count_not_integer",
            context={"seed": seed},
            observed={"actualType": type(sample_count).__name__},
        )
    if sample_count < 1 or sample_count > MAX_SAMPLE_COUNT:
        raise check_error(
            f"sample_count must be in [1, {MAX_SAMPLE_COUNT}]",
            check_id="position_sampling.request",
            failure_code="sample_count_out_of_range",
            context={"seed": seed},
            observed={"requestedSamples": sample_count, "maximumSamples": MAX_SAMPLE_COUNT},
        )

    candidate_limit = min(max(sample_count * 12, 24), MAX_CANDIDATES)
    try:
        raw_records = tuple(islice(iter(source.sample(candidate_limit)), candidate_limit + 1))
    except SanityCheckError:
        raise
    except Exception as exc:
        raise check_error(
            f"Position-source sampling failed ({type(exc).__name__}).",
            check_id="position_sampling.source",
            failure_code="position_source_read_failed",
            outcome=CheckOutcome.UNEVALUABLE,
            context={"seed": seed, "requestedSamples": sample_count,
                     "candidateLimit": candidate_limit},
            observed={"exceptionType": type(exc).__name__},
        ) from exc
    candidate_count = len(raw_records)
    if candidate_count > candidate_limit:
        raise check_error(
            "Position source returned more records than the requested candidate limit.",
            check_id="position_sampling.source_contract",
            failure_code="position_source_exceeded_candidate_limit",
            outcome=CheckOutcome.FAILED,
            context={"seed": seed, "requestedSamples": sample_count,
                     "candidateLimit": candidate_limit},
            observed={"actualCandidateCountAtLeast": candidate_count,
                      "maximumCandidateCount": candidate_limit},
        )
    for candidate_index, record in enumerate(raw_records):
        if (not isinstance(record, RawPositionRecord)
                or isinstance(getattr(record, "position_id", None), bool)
                or not isinstance(getattr(record, "position_id", None), int)
                or not isinstance(getattr(record, "sgf", None), str)):
            raise check_error(
                f"Position source returned an invalid record at candidate index {candidate_index}.",
                check_id="position_sampling.source_contract",
                failure_code="position_record_shape_invalid",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"seed": seed, "candidateIndex": candidate_index,
                         "candidateCount": candidate_count},
                observed={"actualType": type(record).__name__,
                          "hasIntegerPositionId": isinstance(getattr(record, "position_id", None), int)
                          and not isinstance(getattr(record, "position_id", None), bool),
                          "hasSgfText": isinstance(getattr(record, "sgf", None), str)},
            )
    if not raw_records:
        raise check_error(
            "No SGF records found in normalized_position.",
            check_id="position_sampling.candidates",
            failure_code="no_candidates_returned",
            outcome=CheckOutcome.UNEVALUABLE,
            context={
                "seed": seed,
                "requestedSamples": sample_count,
                "candidateLimit": candidate_limit,
                "candidateCount": 0,
                "candidatesAttempted": 0,
            },
            observed={"source": "normalized_position"},
            examples=(),
            total_examples=0,
        )

    parsed_positions: list[AnalysisPosition] = []
    parse_failure_examples: list[FailureEvidence] = []
    parse_failure_count = 0
    candidates_attempted = 0
    for record in raw_records:
        candidates_attempted += 1
        try:
            decoded = decode_sgf_game(record, default_rules=default_rules)
            parsed_positions.append(select_analysis_position(decoded, rng=rng))
        except SanityCheckError as exc:
            parse_failure_count += 1
            if len(parse_failure_examples) < MAX_PARSE_FAILURE_EXAMPLES:
                parse_failure_examples.append(exc.evidence)
        except Exception as exc:
            # An unexpected decoder exception is still attributable to this
            # candidate and must not be flattened into an unstructured string.
            wrapped = check_error(
                f"Position {record.position_id}: unexpected SGF decoder exception "
                f"({type(exc).__name__}); exception text redacted to avoid echoing SGF-derived data.",
                check_id="sgf.decode",
                failure_code="unexpected_decoder_exception",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"positionId": record.position_id, "sgfLength": len(record.sgf)},
                observed={"stage": "SGF decode/turn selection",
                          "exceptionType": type(exc).__name__,
                          "exceptionMessageRedacted": True},
            )
            parse_failure_count += 1
            if len(parse_failure_examples) < MAX_PARSE_FAILURE_EXAMPLES:
                parse_failure_examples.append(wrapped.evidence)

    if len(parsed_positions) < sample_count:
        examples = tuple(_parse_failure_example(item) for item in parse_failure_examples)
        evidence = make_evidence(
            check_id="position_sampling.decoded_quota",
            failure_code="insufficient_decodable_positions",
            outcome=CheckOutcome.UNEVALUABLE,
            context={
                "seed": seed,
                "requestedSamples": sample_count,
                "candidateLimit": candidate_limit,
                "candidateCount": candidate_count,
                "candidatesAttempted": candidates_attempted,
                "decodedCount": len(parsed_positions),
                "parseFailureCount": parse_failure_count,
            },
            observed={
                "requiredDecodedCount": sample_count,
                "actualDecodedCount": len(parsed_positions),
            },
            examples=examples,
            total_examples=parse_failure_count,
            max_examples=MAX_PARSE_FAILURE_EXAMPLES,
        )
        raise SanityCheckError(
            f"Could decode only {len(parsed_positions)} of {sample_count} requested samples; "
            f"attempted {candidates_attempted} of {candidate_count} candidates and observed "
            f"{parse_failure_count} parse/decode failure(s).",
            evidence=evidence,
        )

    rng.shuffle(parsed_positions)
    return tuple(parsed_positions[:sample_count]), ParseFailureSummary(
        total_count=parse_failure_count, examples=tuple(parse_failure_examples)
    )
