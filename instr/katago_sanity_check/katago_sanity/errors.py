from __future__ import annotations

from collections.abc import Mapping, Sequence

from .evidence import (
    CheckOutcome,
    EvidenceExample,
    EvidenceFact,
    FailureEvidence,
    make_evidence,
    render_evidence_summary,
    safe_scalar,
)


class SanityCheckError(RuntimeError):
    """A failed or unevaluable check with its attributable evidence attached."""

    def __init__(self, message: str, *, evidence: FailureEvidence) -> None:
        if not isinstance(evidence, FailureEvidence):
            raise TypeError("SanityCheckError requires structured FailureEvidence")
        safe_message = safe_scalar(message)
        super().__init__(safe_message)
        self.message = safe_message
        self.evidence = evidence
        self.secondary_evidence: tuple[FailureEvidence, ...] = ()

    def add_secondary_evidence(self, evidence: FailureEvidence) -> None:
        """Retain a secondary failure without replacing the primary outcome."""
        if not isinstance(evidence, FailureEvidence):
            raise TypeError("secondary evidence must be structured FailureEvidence")
        self.secondary_evidence = self.secondary_evidence + (evidence,)

    def __str__(self) -> str:
        summary = f"{self.message}\nEvidence: {render_evidence_summary(self.evidence)}"
        if self.secondary_evidence:
            summary += "\nSecondary evidence: " + "; ".join(
                render_evidence_summary(item) for item in self.secondary_evidence[:3]
            )
        return summary


def check_error(
    message: str,
    *,
    check_id: str,
    failure_code: str,
    outcome: CheckOutcome = CheckOutcome.FAILED,
    context: Mapping[str, object] | Sequence[EvidenceFact] | None = None,
    observed: Mapping[str, object] | Sequence[EvidenceFact] | None = None,
    examples: Sequence[EvidenceExample] = (),
    total_examples: int | None = None,
) -> SanityCheckError:
    return SanityCheckError(
        message,
        evidence=make_evidence(
            check_id=check_id,
            failure_code=failure_code,
            outcome=outcome,
            context=context,
            observed=observed,
            examples=examples,
            total_examples=total_examples,
        ),
    )
