from __future__ import annotations

from typing import Sequence

from ..errors import SanityCheckError
from ..models import RawPositionRecord


class PostgresPositionSource:
    """Read random normalized SGFs and one available original game-source record."""

    _SQL = """
        SELECT
            np.id AS position_id,
            COALESCE(NULLIF(gs.raw_content, ''), np.canonical_content) AS sgf,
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
        ORDER BY random()
        LIMIT :candidate_limit
    """

    def __init__(self, database_url: str) -> None:
        self._database_url = database_url

    def sample(self, limit: int) -> Sequence[RawPositionRecord]:
        try:
            from sqlalchemy import create_engine, text
        except ImportError as exc:  # pragma: no cover - dependency boundary
            raise SanityCheckError(
                "SQLAlchemy is required. Install the pinned requirements from requirements.txt."
            ) from exc

        engine = create_engine(
            self._database_url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 8},
        )
        try:
            with engine.connect() as connection:
                with connection.begin():
                    # This tool must not mutate the user's study database.
                    connection.exec_driver_sql("SET TRANSACTION READ ONLY")
                    rows = connection.execute(
                        text(self._SQL), {"candidate_limit": limit}
                    ).mappings().all()
            return tuple(
                RawPositionRecord(
                    position_id=int(row["position_id"]),
                    sgf=str(row["sgf"]),
                    ruleset=(str(row["ruleset"]).strip() if row["ruleset"] else None),
                )
                for row in rows
            )
        except Exception as exc:
            raise SanityCheckError(
                f"Could not read random SGFs from PostgreSQL ({type(exc).__name__}: {exc})."
            ) from exc
        finally:
            engine.dispose()
