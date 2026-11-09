from __future__ import annotations

import random

from .errors import SanityCheckError
from .models import AnalysisPosition, DecodedSgfGame, RawPositionRecord


def _gtp_column(column: int) -> str:
    """Convert a zero-based board column to GTP letters (skipping I)."""
    if column < 0:
        raise SanityCheckError(f"Negative SGF column: {column}")
    alphabet = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    result = ""
    value = column
    while value >= 0:
        value, remainder = divmod(value, len(alphabet))
        result = alphabet[remainder] + result
        value -= 1
    return result


def _sgf_point_to_gtp(
    point: tuple[int, int], board_width: int, board_height: int
) -> str:
    row, column = point
    if row < 0 or row >= board_height:
        raise SanityCheckError(f"SGF row {row} is outside board height {board_height}.")
    if column < 0 or column >= board_width:
        raise SanityCheckError(f"SGF column {column} is outside board width {board_width}.")
    return f"{_gtp_column(column)}{board_height - row}"


def decode_sgf_game(
    record: RawPositionRecord,
    *,
    default_rules: str,
) -> DecodedSgfGame:
    try:
        from sgfmill import sgf
    except ImportError as exc:  # pragma: no cover - dependency boundary
        raise SanityCheckError("Install sgfmill>=1.1 to decode the database's SGF records.") from exc

    try:
        game = sgf.Sgf_game.from_string(record.sgf)
        root = game.get_root()
        board_size = game.get_size()
        # sgfmill 1.1 returns the board size as one integer (square boards).
        board_width = board_height = int(board_size)
    except Exception as exc:
        raise SanityCheckError(
            f"Position {record.position_id}: invalid SGF ({type(exc).__name__}: {exc})."
        ) from exc

    if board_width <= 0 or board_height <= 0:
        raise SanityCheckError(
            f"Position {record.position_id}: invalid board size {board_width}x{board_height}."
        )

    try:
        black_setup, white_setup, _empty_setup = root.get_setup_stones()
    except Exception as exc:
        raise SanityCheckError(
            f"Position {record.position_id}: could not decode root setup stones: {exc}"
        ) from exc

    setup: list[tuple[str, str]] = []
    setup.extend(
        ("B", _sgf_point_to_gtp(point, board_width, board_height))
        for point in black_setup
    )
    setup.extend(
        ("W", _sgf_point_to_gtp(point, board_width, board_height))
        for point in white_setup
    )

    moves: list[tuple[str, str]] = []
    node = root
    while True:
        try:
            node = node[0]  # follow the SGF main line; ignore side variations
        except IndexError:
            break
        try:
            colour, point = node.get_move()
        except Exception as exc:
            raise SanityCheckError(
                f"Position {record.position_id}: could not decode a main-line move: {exc}"
            ) from exc
        if colour is None:
            continue
        player = str(colour).upper()
        if player not in {"B", "W"}:
            raise SanityCheckError(
                f"Position {record.position_id}: unexpected SGF move colour {colour!r}."
            )
        location = (
            "pass"
            if point is None
            else _sgf_point_to_gtp(point, board_width, board_height)
        )
        moves.append((player, location))

    rules = record.ruleset
    rules_source = "game_source.ruleset" if rules else ""
    if not rules and root.has_property("RU"):
        value = root.get("RU")
        rules = str(value).strip() if value else None
        if rules:
            rules_source = "SGF.RU"
    if not rules:
        rules = default_rules
        rules_source = "configured fallback"

    komi: float | None = None
    if root.has_property("KM"):
        value = root.get("KM")
        if value is not None and str(value).strip():
            try:
                komi = float(value)
            except (TypeError, ValueError):
                # Do not invent a komi. Omitting it deliberately delegates to KataGo's
                # documented fallback, and the report records that it was absent.
                komi = None

    initial_player: str | None = None
    if root.has_property("PL"):
        value = root.get("PL")
        if value:
            candidate = str(value).strip().upper()
            if candidate in {"B", "W"}:
                initial_player = candidate

    return DecodedSgfGame(
        position_id=record.position_id,
        board_x_size=int(board_width),
        board_y_size=int(board_height),
        initial_stones=tuple(setup),
        moves=tuple(moves),
        rules=rules,
        komi=komi,
        initial_player=initial_player,
        rules_source=rules_source,
    )


def select_analysis_position(
    game: DecodedSgfGame, *, rng: random.Random
) -> AnalysisPosition:
    """Select the position turn independently from SGF decoding."""
    return game.at_turn(rng.randrange(len(game.moves) + 1))


def parse_sgf_position(
    record: RawPositionRecord,
    *,
    rng: random.Random,
    default_rules: str,
) -> AnalysisPosition:
    """Compatibility helper combining deterministic decoding and turn selection."""
    decoded = decode_sgf_game(record, default_rules=default_rules)
    return select_analysis_position(decoded, rng=rng)
