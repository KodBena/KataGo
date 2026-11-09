"""Typed, bounded evidence carried by failed or unevaluable checks.

Evidence stores sanitized scalar observations only. It deliberately does not
retain arbitrary request/response objects or raw SGF content.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence


MAX_EVIDENCE_TEXT = 320
MAX_EVIDENCE_EXAMPLES = 10
MAX_EVIDENCE_FACTS = 32


class CheckOutcome(str, Enum):
    FAILED = "failed"
    UNEVALUABLE = "unevaluable"


EvidenceScalar = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class EvidenceFact:
    key: str
    value: EvidenceScalar

    def __post_init__(self) -> None:
        object.__setattr__(self, "key", _safe_text(str(self.key), limit=80))
        object.__setattr__(self, "value", safe_scalar(self.value))

    def to_dict(self) -> dict[str, EvidenceScalar]:
        return {self.key: self.value}


@dataclass(frozen=True, slots=True)
class EvidenceExample:
    subject: str
    facts: tuple[EvidenceFact, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "subject", _safe_text(str(self.subject)))
        if not isinstance(self.facts, Sequence) or isinstance(self.facts, (str, bytes, bytearray)):
            raise TypeError("evidence example facts must be a bounded Sequence")
        if len(self.facts) > MAX_EVIDENCE_FACTS:
            raise ValueError(f"evidence example exceeds {MAX_EVIDENCE_FACTS} facts")
        facts = tuple(self.facts)
        if not all(isinstance(fact, EvidenceFact) for fact in facts):
            raise TypeError("evidence example facts must contain EvidenceFact values")
        object.__setattr__(self, "facts", facts)

    def to_dict(self) -> dict[str, object]:
        return {
            "subject": self.subject,
            "facts": {fact.key: fact.value for fact in self.facts},
        }


@dataclass(frozen=True, slots=True)
class FailureEvidence:
    """Counterexample and evaluation provenance for one check outcome."""

    check_id: str
    failure_code: str
    outcome: CheckOutcome
    context: tuple[EvidenceFact, ...] = ()
    observed: tuple[EvidenceFact, ...] = ()
    examples: tuple[EvidenceExample, ...] = ()
    total_examples: int | None = None
    omitted_examples: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "check_id", _safe_text(str(self.check_id), limit=120))
        object.__setattr__(self, "failure_code", _safe_text(str(self.failure_code), limit=120))
        bounded_sequences = (self.context, self.observed, self.examples)
        if any(
            not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray))
            for values in bounded_sequences
        ):
            raise TypeError("failure evidence context, observations, and examples must be bounded Sequences")
        if len(self.context) > MAX_EVIDENCE_FACTS or len(self.observed) > MAX_EVIDENCE_FACTS:
            raise ValueError(f"evidence context/observations exceed {MAX_EVIDENCE_FACTS} facts")
        if len(self.examples) > MAX_EVIDENCE_EXAMPLES:
            raise ValueError(f"evidence exceeds {MAX_EVIDENCE_EXAMPLES} examples")
        context = tuple(self.context)
        observed = tuple(self.observed)
        examples = tuple(self.examples)
        if not all(isinstance(fact, EvidenceFact) for fact in (*context, *observed)):
            raise TypeError("failure evidence context and observations must contain EvidenceFact values")
        if not all(isinstance(example, EvidenceExample) for example in examples):
            raise TypeError("failure evidence examples must contain EvidenceExample values")
        object.__setattr__(self, "context", context)
        object.__setattr__(self, "observed", observed)
        object.__setattr__(self, "examples", examples)
        if not isinstance(self.outcome, CheckOutcome):
            raise TypeError("FailureEvidence outcome must be a CheckOutcome")
        if not self.check_id or not self.failure_code:
            raise ValueError("FailureEvidence requires stable check_id and failure_code values")
        if self.total_examples is not None and (
            isinstance(self.total_examples, bool)
            or not isinstance(self.total_examples, int)
            or self.total_examples < 0
        ):
            raise ValueError("total_examples must be a non-negative integer or None")
        if isinstance(self.omitted_examples, bool) or not isinstance(self.omitted_examples, int):
            raise TypeError("omitted_examples must be an integer")
        if self.omitted_examples < 0:
            raise ValueError("omitted_examples cannot be negative")
        if self.total_examples is not None and self.total_examples < len(self.examples):
            raise ValueError("total_examples cannot be smaller than the retained example count")
        if self.total_examples is None and self.omitted_examples != 0:
            raise ValueError("omitted_examples requires an exact total_examples value")
        if self.total_examples is not None:
            expected_omitted = self.total_examples - len(self.examples)
            if self.omitted_examples != expected_omitted:
                raise ValueError("omitted_examples must reconcile with total_examples")

    @property
    def completeness(self) -> str:
        if self.total_examples is None:
            return "unknown"
        return "exact" if self.omitted_examples == 0 else "truncated"

    def to_dict(self) -> dict[str, object]:
        return {
            "checkId": self.check_id,
            "failureCode": self.failure_code,
            "outcome": self.outcome.value,
            "context": {fact.key: fact.value for fact in self.context},
            "observed": {fact.key: fact.value for fact in self.observed},
            "examples": [example.to_dict() for example in self.examples],
            "exampleCount": {
                "total": self.total_examples,
                "shown": len(self.examples),
                "omitted": self.omitted_examples,
                "completeness": self.completeness,
            },
        }


def _safe_text(value: str, *, limit: int = MAX_EVIDENCE_TEXT) -> str:
    # Escape line breaks and other control characters so a fact cannot forge
    # additional terminal or JSONL log records. Redact common credential forms
    # before truncation because exception strings can contain connection URLs.
    value = re.sub(
        r"(://[^:/@\s]+):[^@/\s]+@", r"\1:***@", value, flags=re.IGNORECASE
    )
    value = re.sub(r"(?i)(password|passwd|token|secret|api[_-]?key)(\s*[=:]\s*)[^\s,;]+", r"\1\2***", value)
    cleaned = "".join(
        char if char >= " " and char != "\x7f" else f"\\u{ord(char):04x}"
        for char in value
    )
    if len(cleaned) > limit:
        return cleaned[: limit - 1] + "…"
    return cleaned


def safe_scalar(value: object) -> EvidenceScalar:
    """Convert an observation into a bounded scalar without retaining payloads."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if value.bit_length() <= 256 else _safe_text(f"<integer with {value.bit_length()} bits>")
    if isinstance(value, float):
        return value if math.isfinite(value) else _safe_text(repr(value))
    if isinstance(value, str):
        return _safe_text(value)
    if isinstance(value, Mapping):
        return _safe_text(f"<{type(value).__name__} with {len(value)} keys>")
    if isinstance(value, (list, tuple, set, frozenset)):
        return _safe_text(f"<{type(value).__name__} with {len(value)} items>")
    return _safe_text(f"<{type(value).__name__}>")


def _facts(values: Mapping[str, object] | Sequence[EvidenceFact] | None) -> tuple[EvidenceFact, ...]:
    if values is None:
        return ()
    if isinstance(values, Mapping):
        # All authored evidence maps are small. Fail before iteration if a
        # future caller exceeds the evidence budget.
        if len(values) > MAX_EVIDENCE_FACTS:
            raise ValueError(f"evidence fact count exceeds {MAX_EVIDENCE_FACTS}")
        return tuple(EvidenceFact(str(key), safe_scalar(value)) for key, value in values.items())
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise TypeError("evidence facts must be a bounded Sequence, not a lazy/unbounded iterable")
    if len(values) > MAX_EVIDENCE_FACTS:
        raise ValueError(f"evidence fact count exceeds {MAX_EVIDENCE_FACTS}")
    facts = tuple(values)
    if not all(isinstance(fact, EvidenceFact) for fact in facts):
        raise TypeError("evidence fact Sequences must contain EvidenceFact values")
    return facts


def make_evidence(
    *,
    check_id: str,
    failure_code: str,
    outcome: CheckOutcome = CheckOutcome.FAILED,
    context: Mapping[str, object] | Sequence[EvidenceFact] | None = None,
    observed: Mapping[str, object] | Sequence[EvidenceFact] | None = None,
    examples: Sequence[EvidenceExample] = (),
    total_examples: int | None = None,
    max_examples: int = MAX_EVIDENCE_EXAMPLES,
) -> FailureEvidence:
    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes, bytearray)):
        raise TypeError("evidence examples must be a bounded Sequence, not a lazy/unbounded iterable")
    if isinstance(max_examples, bool) or not isinstance(max_examples, int):
        raise TypeError("max_examples must be an integer")
    if not 0 <= max_examples <= MAX_EVIDENCE_EXAMPLES:
        raise ValueError(f"max_examples must be in [0, {MAX_EVIDENCE_EXAMPLES}]")
    if total_examples is not None and (
        isinstance(total_examples, bool) or not isinstance(total_examples, int) or total_examples < 0
    ):
        raise ValueError("total_examples must be a non-negative integer or None")
    retained = tuple(examples[:max_examples])
    total = (len(examples) if examples else None) if total_examples is None else total_examples
    omitted = 0 if total is None else max(0, total - len(retained))
    return FailureEvidence(
        check_id=check_id,
        failure_code=failure_code,
        outcome=outcome,
        context=_facts(context),
        observed=_facts(observed),
        examples=retained,
        total_examples=total,
        omitted_examples=omitted,
    )


def example_from_facts(subject: str, facts: Mapping[str, object]) -> EvidenceExample:
    return EvidenceExample(subject=_safe_text(subject), facts=_facts(facts))


def render_evidence_summary(evidence: FailureEvidence) -> str:
    """Small human projection; the full structured payload remains available."""
    context = ", ".join(f"{fact.key}={fact.value!r}" for fact in evidence.context[:6])
    observed = ", ".join(f"{fact.key}={fact.value!r}" for fact in evidence.observed[:6])
    displayed_examples = evidence.examples[:3]
    examples = "; ".join(
        f"{example.subject}: "
        + ", ".join(f"{fact.key}={fact.value!r}" for fact in example.facts[:5])
        for example in displayed_examples
    )
    pieces = [f"{evidence.check_id}/{evidence.failure_code}", evidence.outcome.value]
    if context:
        pieces.append(context)
    if observed:
        pieces.append(observed)
    if evidence.total_examples is not None:
        pieces.append(
            f"examples={len(evidence.examples)}/{evidence.total_examples} "
            f"({evidence.completeness})"
        )
    if examples:
        pieces.append(examples)
        if len(evidence.examples) > len(displayed_examples):
            pieces.append(
                f"rendered {len(displayed_examples)} of {len(evidence.examples)} retained examples"
            )
    if evidence.omitted_examples:
        pieces.append(f"{evidence.omitted_examples} example(s) omitted")
    return " | ".join(pieces)
