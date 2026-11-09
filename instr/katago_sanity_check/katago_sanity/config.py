from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .settings import VISIT_TARGETS


@dataclass(frozen=True, slots=True)
class SanityCheckConfig:
    ws_url: str
    db_url: str
    samples: int = 1
    max_visits: int = 1200
    timeout: float = 300.0
    default_rules: str = "tromp-taylor"
    seed: int | None = None
    output: Path = Path("katago-sanity-check.jsonl")

    def __post_init__(self) -> None:
        if self.samples < 1:
            raise ValueError("samples must be at least 1")
        if self.max_visits < max(VISIT_TARGETS):
            raise ValueError(f"max_visits must be >= {max(VISIT_TARGETS)}")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
