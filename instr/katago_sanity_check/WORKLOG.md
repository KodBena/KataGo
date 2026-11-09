# Work log — KataGo diagnostics sanity check

## Checkpoint 2 — split the god-module and correct the SGF size contract

**Scope:** split the first-check utility into cohesive importable modules, preserve the CLI entry point, and fix the parser defect exposed by the user's first database run. Full ADR-0022 evidence-path remediation is deliberately a separate next checkpoint.

**Observed counterexample from the first host run:** every sampled candidate reached `parse_sgf_position` and failed with `TypeError: cannot unpack non-iterable int object`. The failing operation was `board_width, board_height = game.get_size()`. The `sgfmill` 1.1 API documents `Sgf_game.get_size()` as returning one integer board size, so for its square-board representation the same integer supplies width and height. This is an API-shape mismatch in the tool, not evidence that those database records are malformed.

**Implemented:**
- Replaced the ~1,000-line implementation module with the compatibility CLI/import facade `katago_sanity_check.py` and a reusable `katago_sanity` package.
- Split data models, ports, config, settings, SGF decoding, protocol/request validation, PostgreSQL and WebSocket adapters, audit output, sampling, engine workflow, use-case runner, and CLI composition into separate modules.
- Made `run_sanity_check` depend on injected `PositionSource`, `TransportConnector`, and `AuditLog` ports; concrete adapters are supplied at the CLI composition root.
- Split deterministic SGF decoding (`decode_sgf_game`) from random turn selection (`select_analysis_position`); kept `parse_sgf_position` as a compatibility helper.
- Corrected `sgfmill` board-size handling to use the documented integer return value for both dimensions.
- Added regression coverage for integer board size and the separation between decoding and random turn selection.

**Verification:** `python -m compileall -q katago_sanity_check.py katago_sanity`; `pytest -q` (11 passed); CLI `--help`; and runtime resolution of the public Protocol method annotations. The parser regression uses a focused `sgfmill`-shaped test double because this container does not have `sgfmill` installed.

**Not yet verified:** re-running against the user's live PostgreSQL database and WebSocket shim; therefore SGF parsing against actual `sgfmill` objects and the C++ response contract remain live integration checks.

**ADR-0022 status:** not yet remediated. In particular, candidate parse failures are still flattened to strings and truncated in the aggregate exception, and the failed-run audit event still stores only the formatted error. The observed counterexample and root-cause diagnosis above are recorded here so the next checkpoint can act on them; they are not a substitute for the requested structured, attributable evidence path.

**Next checkpoint:** remediate ADR-0022 across the failure surfaces (parse/decode, engine contract validation, stream validation, transport/database boundaries, run aggregation, and audit retention), with negative-path tests proving evidence survives to the caller. Keep observation and hypothesis distinct; do not log unbounded or raw SGF payloads.

---

## Checkpoint 1 — implementation and offline contract tests

**Scope:** build the first bounded deliverable only: a read-only PostgreSQL sampler and a WebSocket protocol sanity check for both expected models.

**Implemented:**
- Read-only sampling from `normalized_position`, preferring `game_source.raw_content` through a lateral join.
- SGF main-line decoding, board dimensions, setup stones, rules, komi, and random turn selection.
- `query_models` and `query_search_params` checks.
- Per-model `rootMoves` diagnostics requests with visit targets 500 and 1000.
- Validation of response attribution, diagnostics sections, visit-count agreement, overshoot, and target reconciliation.
- Append-only JSONL request/response log, flushed on each event.
- Unit tests for pure protocol validation, request construction, policy-vector dimensions, and SGF-to-GTP coordinate conversion.

**Offline verification:** `python -m py_compile katago_sanity_check.py` and `python -m pytest -q` pass (9 tests).

**Not yet verified:** live PostgreSQL connectivity, SGF decoding against the installed `sgfmill` version, WebSocket shim framing, and actual KataGo responses. This execution environment lacks `psycopg` and `sgfmill`, and no WebSocket URL was supplied, so integration execution is intentionally deferred to the host where those services are reachable.

**Next checkpoint:** run the script from a machine that can reach both services; inspect the first JSONL log and correct any mismatch against the actual C++ protocol contract. Do not begin the full experiment driver until this checkpoint passes.
