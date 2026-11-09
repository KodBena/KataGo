from __future__ import annotations

import random
from typing import Any

from .errors import SanityCheckError
from .models import AnalysisPosition
from .ports import PositionSource
from .sgf import decode_sgf_game, select_analysis_position


def sample_analysis_positions(
    source: PositionSource,
    *,
    sample_count: int,
    rng: random.Random,
    default_rules: str,
) -> tuple[tuple[AnalysisPosition, ...], tuple[dict[str, Any], ...]]:
    """Read candidate SGFs and decode enough positions for one sanity-check run."""
    raw_records = source.sample(max(sample_count * 12, 24))
    if not raw_records:
        raise SanityCheckError("No SGF records found in normalized_position.")

    parsed_positions: list[AnalysisPosition] = []
    parse_failures: list[dict[str, Any]] = []
    for record in raw_records:
        try:
            decoded = decode_sgf_game(record, default_rules=default_rules)
            parsed_positions.append(select_analysis_position(decoded, rng=rng))
        except SanityCheckError as exc:
            parse_failures.append({"positionId": record.position_id, "error": str(exc)})

    if len(parsed_positions) < sample_count:
        raise SanityCheckError(
            f"Could decode only {len(parsed_positions)} of {sample_count} requested samples; "
            f"parse failures: {parse_failures[:5]}"
        )

    rng.shuffle(parsed_positions)
    return tuple(parsed_positions[:sample_count]), tuple(parse_failures)
