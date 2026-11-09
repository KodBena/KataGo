from __future__ import annotations

import re
from typing import Sequence

from ..errors import SanityCheckError, check_error
from ..evidence import CheckOutcome
from ..models import RawPositionRecord
from ..settings import MAX_CANDIDATES, MAX_DB_QUERY_SECONDS, MAX_SGF_CHARACTERS


def _safe_database_exception_message(exc: Exception) -> str:
    """Avoid copying credentials if a driver includes a connection URL in its error."""
    message = str(exc)
    message = re.sub(
        r"(postgres(?:ql)?(?:\+[^:/@\s]+)?://[^:/@\s]+):[^@/\s]+@",
        r"\1:***@",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(r"(?i)(password\s*=\s*)[^\s,;]+", r"\1***", message)
    return message


class PostgresPositionSource:
    """Read random normalized SGFs and one available original game-source record."""

    _SQL = """
        SELECT
            np.id AS position_id,
            CASE
                WHEN NULLIF(gs.raw_content, '') IS NOT NULL
                     AND length(gs.raw_content) <= :max_sgf_characters
                THEN gs.raw_content
                ELSE np.canonical_content
            END AS sgf,
            gs.ruleset AS ruleset
        FROM normalized_position AS np
        LEFT JOIN LATERAL (
            SELECT raw_content, ruleset
            FROM game_source
            WHERE position_id = np.id
            ORDER BY (NULLIF(raw_content, '') IS NOT NULL) DESC,
                     created_at DESC NULLS LAST, id DESC
            LIMIT 1
        ) AS gs ON TRUE
        WHERE np.canonical_content LIKE '(;%'
          AND length(np.canonical_content) <= :max_sgf_characters
        ORDER BY random()
        LIMIT :candidate_limit
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def sample(self, limit: int) -> Sequence[RawPositionRecord]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_CANDIDATES):
            raise check_error(
                "PostgreSQL candidate limit must be an integer within the configured bound.",
                check_id="database.position_sampling.request",
                failure_code="candidate_limit_out_of_range",
                outcome=CheckOutcome.FAILED,
                context={"database": "PostgreSQL"},
                observed={"actualType": type(limit).__name__, "actualLimit": limit,
                          "minimum": 1, "maximum": MAX_CANDIDATES},
            )
        try:
            from sqlalchemy import create_engine, text
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise check_error(
                "SQLAlchemy is required. Install the pinned requirements from requirements.txt.",
                check_id="database.position_sampling.dependency",
                failure_code="sqlalchemy_unavailable",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"candidateLimit": limit},
                observed={"dependency": "SQLAlchemy", "exceptionType": type(exc).__name__},
            ) from exc

        try:
            engine = create_engine(
                self._database_url,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 8},
            )
        except Exception as exc:
            raise check_error(
                f"Could not initialize the PostgreSQL client ({type(exc).__name__}).",
                check_id="database.position_sampling.initialize",
                failure_code="postgres_client_initialization_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={"candidateLimit": limit, "database": "PostgreSQL"},
                observed={"exceptionType": type(exc).__name__,
                          "exceptionMessage": _safe_database_exception_message(exc)},
            ) from exc
        primary_failure = None
        try:
            with engine.connect() as connection:
                with connection.begin():
                    # This tool must not mutate the user's study database.
                    connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                    # ORDER BY random() may scan/sort many normalized rows; cap
                    # the database-side work even though returned candidates are limited.
                    connection.exec_driver_sql(
                        f"SET LOCAL statement_timeout = '{MAX_DB_QUERY_SECONDS}s'"
                    )
                    rows = connection.execute(
                        text(self._SQL),
                        {"candidate_limit": limit, "max_sgf_characters": MAX_SGF_CHARACTERS},
                    ).mappings().all()
            return tuple(
                RawPositionRecord(
                    position_id=int(row["position_id"]),
                    sgf=str(row["sgf"]),
                    ruleset=(str(row["ruleset"]).strip() if row["ruleset"] else None),
                )
                for row in rows
            )
        except SanityCheckError as exc:
            primary_failure = exc
            raise
        except Exception as exc:
            primary_failure = check_error(
                f"Could not read random SGFs from PostgreSQL ({type(exc).__name__}: "
                f"{_safe_database_exception_message(exc)}).",
                check_id="database.position_sampling.read",
                failure_code="postgres_read_failed",
                outcome=CheckOutcome.UNEVALUABLE,
                context={
                    "candidateLimit": limit,
                    "database": "PostgreSQL",
                    "queryTimeoutSeconds": MAX_DB_QUERY_SECONDS,
                    "readOnly": True,
                },
                observed={
                    "exceptionType": type(exc).__name__,
                    "exceptionMessage": _safe_database_exception_message(exc),
                },
            )
            raise primary_failure from exc
        finally:
            try:
                engine.dispose()
            except Exception as exc:
                cleanup_failure = check_error(
                    f"Could not dispose the PostgreSQL client ({type(exc).__name__}).",
                    check_id="database.position_sampling.cleanup",
                    failure_code="postgres_client_disposal_failed",
                    outcome=CheckOutcome.UNEVALUABLE,
                    context={"candidateLimit": limit, "database": "PostgreSQL"},
                    observed={
                        "exceptionType": type(exc).__name__,
                        "exceptionMessage": _safe_database_exception_message(exc),
                    },
                )
                if primary_failure is not None:
                    # Preserve the primary read failure and retain cleanup evidence.
                    primary_failure.add_secondary_evidence(cleanup_failure.evidence)
                else:
                    raise cleanup_failure from exc
