from __future__ import annotations

import random

from .errors import SanityCheckError, check_error
from .evidence import CheckOutcome
from .models import AnalysisPosition, DecodedSgfGame, RawPositionRecord
from .settings import MAX_SGF_CHARACTERS


def _gtp_column(column: int, *, position_id: int | None = None) -> str:
    """Convert a zero-based board column to GTP letters (skipping I)."""
    if column < 0:
        raise check_error(
            f"Negative SGF column: {column}",
            check_id="sgf.coordinate.valid",
            failure_code="negative_column",
            context={"positionId": position_id},
            observed={"column": column},
        )
    alphabet = "ABCDEFGHJKLMNOPQRSTUVWXYZ"
    result = ""
    value = column
    while value >= 0:
        value, remainder = divmod(value, len(alphabet))
        result = alphabet[remainder] + result
        value -= 1
    return result


def _sgf_point_to_gtp(
    point: tuple[int, int],
    board_width: int,
    board_height: int,
    *,
    position_id: int | None = None,
) -> str:
    row, column = point
    if row < 0 or row >= board_height:
        raise check_error(
            f"SGF row {row} is outside board height {board_height}.",
            check_id="sgf.coordinate.valid",
            failure_code="row_out_of_bounds",
            context={"positionId": position_id},
            observed={"row": row, "boardHeight": board_height},
        )
    if column < 0 or column >= board_width:
        raise check_error(
            f"SGF column {column} is outside board width {board_width}.",
            check_id="sgf.coordinate.valid",
            failure_code="column_out_of_bounds",
            context={"positionId": position_id},
            observed={"column": column, "boardWidth": board_width},
        )
    return f"{_gtp_column(column, position_id=position_id)}{board_height - row}"


def _sgf_error(
    record: RawPositionRecord,
    *,
    stage: str,
    exc: Exception,
    failure_code: str,
    outcome: CheckOutcome = CheckOutcome.FAILED,
    include_exception_message: bool = False,
) -> SanityCheckError:
    exception_summary = (
        f"{type(exc).__name__}: {exc}"
        if include_exception_message
        else f"{type(exc).__name__}; exception diagnostic redacted to avoid echoing SGF-derived data"
    )
    observed = {
        "stage": stage,
        "exceptionType": type(exc).__name__,
    }
    if include_exception_message:
        observed["exceptionMessage"] = str(exc)
    else:
        observed["exceptionMessageRedacted"] = True
    return check_error(
        f"Position {record.position_id}: {stage} failed ({exception_summary}).",
        check_id="sgf.decode",
        failure_code=failure_code,
        outcome=outcome,
        context={"positionId": record.position_id, "sgfLength": len(record.sgf)},
        observed=observed,
    )


def decode_sgf_game(
    record: RawPositionRecord,
    *,
    default_rules: str,
) -> DecodedSgfGame:
    if len(record.sgf) > MAX_SGF_CHARACTERS:
        raise check_error(
            f"Position {record.position_id}: SGF exceeds the configured input-size limit.",
            check_id="sgf.decode.resource_limit",
            failure_code="sgf_input_exceeds_character_limit",
            outcome=CheckOutcome.UNEVALUABLE,
            context={"positionId": record.position_id},
            observed={"sgfCharacters": len(record.sgf),
                      "maximumSgfCharacters": MAX_SGF_CHARACTERS},
        )
    try:
        from sgfmill import sgf
    except ImportError as exc:  # pragma: no cover - dependency boundary
        raise check_error(
            "Install sgfmill>=1.1 to decode the database's SGF records.",
            check_id="sgf.decode.dependency",
            failure_code="sgfmill_unavailable",
            outcome=CheckOutcome.UNEVALUABLE,
            context={"positionId": record.position_id},
            observed={"dependency": "sgfmill", "exceptionType": type(exc).__name__},
        ) from exc

    try:
        game = sgf.Sgf_game.from_string(record.sgf)
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="SGF syntax parsing",
            exc=exc,
            failure_code="syntax_parse_failed",
            include_exception_message=False,
        ) from exc

    try:
        board_size = game.get_size()
        # sgfmill's Sgf_game.get_size() returns one integer for square boards.
        board_width = board_height = int(board_size)
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="board-size decoding",
            exc=exc,
            failure_code="board_size_decode_failed",
            outcome=CheckOutcome.UNEVALUABLE,
            # Keep only the known, static API-mismatch signature that
            # explained the original failure. Other exception strings may
            # contain values sourced from the SGF and are therefore redacted.
            include_exception_message=(
                isinstance(exc, TypeError)
                and str(exc) == "cannot unpack non-iterable int object"
            ),
        ) from exc

    if board_width <= 0 or board_height <= 0:
        raise check_error(
            f"Position {record.position_id}: invalid board size {board_width}x{board_height}.",
            check_id="sgf.board_size.valid",
            failure_code="non_positive_dimensions",
            context={"positionId": record.position_id, "sgfLength": len(record.sgf)},
            observed={"boardWidth": board_width, "boardHeight": board_height},
        )

    try:
        root = game.get_root()
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="root-node decoding",
            exc=exc,
            failure_code="root_node_decode_failed",
            outcome=CheckOutcome.UNEVALUABLE,
        ) from exc

    try:
        black_setup, white_setup, _empty_setup = root.get_setup_stones()
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="root setup-stone decoding",
            exc=exc,
            failure_code="setup_stones_decode_failed",
        ) from exc

    setup: list[tuple[str, str]] = []
    for point in black_setup:
        setup.append(("B", _sgf_point_to_gtp(
            point, board_width, board_height, position_id=record.position_id
        )))
    for point in white_setup:
        setup.append(("W", _sgf_point_to_gtp(
            point, board_width, board_height, position_id=record.position_id
        )))

    moves: list[tuple[str, str]] = []
    node = root
    while True:
        try:
            node = node[0]  # follow SGF main line; ignore side variations
        except IndexError:
            break
        except Exception as exc:
            raise _sgf_error(
                record,
                stage="main-line traversal",
                exc=exc,
                failure_code="main_line_traversal_failed",
                outcome=CheckOutcome.UNEVALUABLE,
            ) from exc
        try:
            colour, point = node.get_move()
        except Exception as exc:
            raise _sgf_error(
                record,
                stage="main-line move decoding",
                exc=exc,
                failure_code="main_line_move_decode_failed",
            ) from exc
        if colour is None:
            continue
        player = str(colour).upper()
        if player not in {"B", "W"}:
            raise check_error(
                f"Position {record.position_id}: unexpected SGF move colour {colour!r}.",
                check_id="sgf.move.valid",
                failure_code="invalid_move_colour",
                context={"positionId": record.position_id, "sgfLength": len(record.sgf)},
                observed={"moveColour": colour},
            )
        location = (
            "pass"
            if point is None
            else _sgf_point_to_gtp(
                point, board_width, board_height, position_id=record.position_id
            )
        )
        moves.append((player, location))

    rules = record.ruleset
    rules_source = "game_source.ruleset" if rules else ""
    try:
        if not rules and root.has_property("RU"):
            value = root.get("RU")
            rules = str(value).strip() if value else None
            if rules:
                rules_source = "SGF.RU"
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="rules-property decoding",
            exc=exc,
            failure_code="rules_property_decode_failed",
            outcome=CheckOutcome.UNEVALUABLE,
        ) from exc
    if not rules:
        rules = default_rules
        rules_source = "configured fallback"

    komi: float | None = None
    try:
        if root.has_property("KM"):
            value = root.get("KM")
            if value is not None and str(value).strip():
                komi = float(value)
    except (TypeError, ValueError) as exc:
        raise _sgf_error(
            record,
            stage="komi-property decoding",
            exc=exc,
            failure_code="invalid_komi",
        ) from exc
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="komi-property decoding",
            exc=exc,
            failure_code="komi_property_decode_failed",
            outcome=CheckOutcome.UNEVALUABLE,
        ) from exc

    initial_player: str | None = None
    try:
        if root.has_property("PL"):
            value = root.get("PL")
            if value:
                candidate = str(value).strip().upper()
                if candidate not in {"B", "W"}:
                    raise check_error(
                        f"Position {record.position_id}: invalid SGF PL value {candidate!r}.",
                        check_id="sgf.initial_player.valid",
                        failure_code="invalid_player_to_move",
                        context={"positionId": record.position_id},
                        observed={"PL": candidate},
                    )
                initial_player = candidate
    except SanityCheckError:
        raise
    except Exception as exc:
        raise _sgf_error(
            record,
            stage="player-to-move property decoding",
            exc=exc,
            failure_code="player_to_move_decode_failed",
            outcome=CheckOutcome.UNEVALUABLE,
        ) from exc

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
