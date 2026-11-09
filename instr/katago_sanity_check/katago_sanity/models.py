from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .errors import check_error


@dataclass(frozen=True, slots=True)
class RawPositionRecord:
    position_id: int
    sgf: str
    ruleset: str | None


@dataclass(frozen=True, slots=True)
class AnalysisPosition:
    position_id: int
    board_x_size: int
    board_y_size: int
    initial_stones: tuple[tuple[str, str], ...]
    moves: tuple[tuple[str, str], ...]
    turn: int
    rules: str
    komi: float | None
    initial_player: str | None
    rules_source: str

    def request_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "moves": [[player, move] for player, move in self.moves],
            "initialStones": [[player, move] for player, move in self.initial_stones],
            "rules": self.rules,
            "boardXSize": self.board_x_size,
            "boardYSize": self.board_y_size,
            "analyzeTurns": [self.turn],
        }
        if self.komi is not None:
            fields["komi"] = self.komi
        if self.initial_player is not None:
            fields["initialPlayer"] = self.initial_player
        return fields


@dataclass(frozen=True, slots=True)
class DecodedSgfGame:
    """A decoded main line before the caller chooses which turn to analyze."""

    position_id: int
    board_x_size: int
    board_y_size: int
    initial_stones: tuple[tuple[str, str], ...]
    moves: tuple[tuple[str, str], ...]
    rules: str
    komi: float | None
    initial_player: str | None
    rules_source: str

    def at_turn(self, turn: int) -> AnalysisPosition:
        if turn < 0 or turn > len(self.moves):
            raise check_error(
                f"turn {turn} is outside [0, {len(self.moves)}]",
                check_id="sgf.decoded_game.turn_selection",
                failure_code="selected_turn_out_of_range",
                context={"positionId": self.position_id, "moveCount": len(self.moves)},
                observed={"requestedTurn": turn, "minimum": 0, "maximum": len(self.moves)},
            )
        return AnalysisPosition(
            position_id=self.position_id,
            board_x_size=self.board_x_size,
            board_y_size=self.board_y_size,
            initial_stones=self.initial_stones,
            moves=self.moves,
            turn=turn,
            rules=self.rules,
            komi=self.komi,
            initial_player=self.initial_player,
            rules_source=self.rules_source,
        )


@dataclass(frozen=True, slots=True)
class ValidatedAnalysis:
    model: str
    position_id: int
    turn: int
    partial_reports: int
    final_root_visits: int
    triggered_targets: tuple[int, ...]
    unreached_targets: tuple[int, ...]
