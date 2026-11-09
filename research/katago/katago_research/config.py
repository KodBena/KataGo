from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .settings import MAX_SAMPLE_COUNT, MAX_VISITS, VISIT_TARGETS
from .errors import check_error


@dataclass(frozen=True, slots=True)
class SanityCheckConfig:
    ws_url: str
    db_url: str
    samples: int = 1
    max_visits: int = 1200
    timeout: float = 300.0
    default_rules: str = "tromp-taylor"
    seed: int | None = None
    output: Path = Path("cauldron/sanity_check/katago-sanity-check.jsonl")

    def __post_init__(self) -> None:
        if not isinstance(self.ws_url, str) or not self.ws_url.strip():
            raise check_error(
                "ws_url must be a non-empty string.",
                check_id="sanity_check.configuration",
                failure_code="websocket_url_missing",
                context={"field": "ws_url"},
                observed={"actualType": type(self.ws_url).__name__, "isNonEmpty": False},
            )
        if not isinstance(self.db_url, str) or not self.db_url.strip():
            raise check_error(
                "db_url must be a non-empty string.",
                check_id="sanity_check.configuration",
                failure_code="database_url_missing",
                context={"field": "db_url"},
                observed={"actualType": type(self.db_url).__name__, "isNonEmpty": False},
            )
        if isinstance(self.samples, bool) or not isinstance(self.samples, int):
            raise check_error(
                "samples must be an integer.",
                check_id="sanity_check.configuration",
                failure_code="sample_count_not_integer",
                context={"field": "samples"},
                observed={"actualType": type(self.samples).__name__},
            )
        if isinstance(self.max_visits, bool) or not isinstance(self.max_visits, int):
            raise check_error(
                "max_visits must be an integer.",
                check_id="sanity_check.configuration",
                failure_code="max_visits_not_integer",
                context={"field": "max_visits"},
                observed={"actualType": type(self.max_visits).__name__},
            )
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
            raise check_error(
                "timeout must be a finite positive number.",
                check_id="sanity_check.configuration",
                failure_code="timeout_not_numeric",
                context={"field": "timeout"},
                observed={"actualType": type(self.timeout).__name__},
            )
        try:
            timeout_value = float(self.timeout)
        except (OverflowError, ValueError):
            timeout_value = float("inf")
        if not math.isfinite(timeout_value):
            raise check_error(
                "timeout must be finite.",
                check_id="sanity_check.configuration",
                failure_code="timeout_not_finite",
                context={"field": "timeout"},
                observed={"actualTimeout": self.timeout, "finite": False},
            )
        if timeout_value <= 0:
            raise check_error(
                "timeout must be positive.",
                check_id="sanity_check.configuration",
                failure_code="timeout_not_positive",
                context={"field": "timeout"},
                observed={"actualTimeout": self.timeout, "minimumExclusive": 0},
            )
        if not isinstance(self.default_rules, str) or not self.default_rules.strip():
            raise check_error(
                "default_rules must be a non-empty string.",
                check_id="sanity_check.configuration",
                failure_code="default_rules_missing",
                context={"field": "default_rules"},
                observed={"actualType": type(self.default_rules).__name__, "isNonEmpty": False},
            )
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int)):
            raise check_error(
                "seed must be an integer when supplied.",
                check_id="sanity_check.configuration",
                failure_code="seed_not_integer",
                context={"field": "seed"},
                observed={"actualType": type(self.seed).__name__},
            )
        if not isinstance(self.output, Path):
            raise check_error(
                "output must be a pathlib Path.",
                check_id="sanity_check.configuration",
                failure_code="output_path_wrong_type",
                context={"field": "output"},
                observed={"actualType": type(self.output).__name__},
            )
        if self.samples < 1:
            raise check_error(
                "samples must be at least 1",
                check_id="sanity_check.configuration",
                failure_code="sample_count_out_of_range",
                context={"field": "samples"},
                observed={"actualSamples": self.samples, "minimum": 1},
            )
        if self.samples > MAX_SAMPLE_COUNT:
            raise check_error(
                f"samples must be <= {MAX_SAMPLE_COUNT}",
                check_id="sanity_check.configuration",
                failure_code="sample_count_above_resource_limit",
                context={"field": "samples"},
                observed={"actualSamples": self.samples, "maximum": MAX_SAMPLE_COUNT},
            )
        if self.max_visits < max(VISIT_TARGETS):
            raise check_error(
                f"max_visits must be >= {max(VISIT_TARGETS)}",
                check_id="sanity_check.configuration",
                failure_code="max_visits_below_required_threshold",
                context={"field": "max_visits"},
                observed={"actualMaxVisits": self.max_visits, "minimum": max(VISIT_TARGETS)},
            )
        if self.max_visits > MAX_VISITS:
            raise check_error(
                f"max_visits must be <= {MAX_VISITS}",
                check_id="sanity_check.configuration",
                failure_code="max_visits_above_resource_limit",
                context={"field": "max_visits"},
                observed={"actualMaxVisits": self.max_visits, "maximum": MAX_VISITS},
            )
