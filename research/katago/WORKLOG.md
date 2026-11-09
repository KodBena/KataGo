# Work log — KataGo research workspace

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

## Checkpoint 3 — ADR-0022 structured failure evidence

**Scope:** establish one bounded, attributable evidence path for failed and unevaluable checks across SGF decoding/sampling, analysis response validation, PostgreSQL/WebSocket boundaries, configuration preconditions, and the run/audit boundary. Preserve the detected outcome and its evidence through the outer workflow. Do not build the full research-driver database or add live-service behavior.

**Decision implemented:** every `SanityCheckError` now requires a typed `FailureEvidence`; an exception without that payload cannot be constructed. The evidence contract carries stable `checkId`, specific `failureCode`, `outcome` (`failed` or `unevaluable`), scalar evaluation context, observed scalar facts, and bounded examples with exact/truncated/unknown completeness. The payload is immutable and serializes to JSON-safe values. Exception/human text is a bounded projection, not the evidence store.

**Implemented:**
- Added `evidence.py` with frozen evidence records, explicit outcome enum, safe scalar conversion, text bounds, credential-pattern redaction, truncation accounting, a compact human renderer, and pre-copy sequence/count validation so oversized evidence is rejected before materialization.
- Made `SanityCheckError` require `FailureEvidence`. No unstructured constructor path remains in the package.
- SGF decoding now reports a stable check/failure code and captures the position ID, SGF length, failing operation/stage, and exception type. Parser-syntax and unexpected decoder exception text are redacted to avoid reflecting rejected or SGF-derived content. Generic transport, audit, and unexpected workflow exception text is also omitted where it could echo URL paths/query tokens or rejected payload fragments; exception type and operation/request context remain. The board-size API boundary retains its bounded internal exception signature (such as the original `TypeError` message) because that operation-specific evidence identifies the API-shape mismatch without copying SGF data. Invalid `KM` and `PL` values now fail explicitly rather than silently falling back/being ignored.
- Sampling distinguishes candidate/decode failures from the overall sampling operation being `unevaluable`. The quota failure includes seed, requested count, candidate count, attempts, decoded count, exact parse-failure count, and bounded position-ID examples. It retains at most ten failure examples while still counting every candidate.
- The successful sampling report also declares exact/truncated example counts for non-fatal candidate failures.
- Analysis-engine startup checks and analysis stream checks now attach stable identities and observed values. Visit-count mismatch evidence includes both values and the signed difference. Malformed visit-target entries identify the exact field path, index, type, and bounded representation. Unanticipated malformed response shapes are translated to an explicit `unevaluable` validator outcome with request/model/position context; arbitrary exception text is not echoed from these fallback boundaries.
- PostgreSQL and WebSocket boundary errors carry evidence, including operation context and exception class. The database URL itself is not included; WebSocket endpoint context excludes credentials, path, and query parameters. The PostgreSQL transaction remains read-only and now has a 30-second server-side query timeout because `ORDER BY random()` can scan/sort the source table. A disposal failure after a successful read is reported as its own failure; if a read already failed, disposal evidence is retained as secondary evidence without masking the primary.
- Configuration preconditions now carry structured evidence too.
- The runner adds immutable run provenance, serializes the same evidence payload in the `run-failed` JSONL event, distinguishes `failed` from `unevaluable`, renders a bounded terminal summary, and reports secondary audit/cleanup failures without replacing the primary outcome. Low-level WebSocket connect/send/receive/close, audit, and unexpected workflow/CLI fallbacks retain exception type plus operation/endpoint/request context rather than echoing arbitrary exception text (which can contain URL paths/query tokens or rejected payload fragments). The event now includes a `secondaryEvidence` array for cleanup failures captured inside an adapter. When the audit sink itself cannot persist the primary failure event, it prints the complete bounded/sanitized primary and secondary evidence to stderr.
- Raw SGF is not copied into evidence. No SGF excerpt or arbitrary response object is retained in the evidence payload. Candidate reads, SGF length, sample count, visit count, analysis response count, JSONL messages per WebSocket frame, WebSocket frame size, PostgreSQL query time, evidence fact/example counts, and cumulative audit retention now have explicit resource ceilings; POSIX audit files are created/restricted to mode `0600`; large raw SGFs fall back to canonical SGF when the canonical record is within its limit. Lazy/unbounded iterables are rejected by the evidence constructor rather than consumed in full. The human renderer shows at most three examples and explicitly reports when that is fewer than the retained evidence set.

**Negative-path tests:** assertions cover SGF syntax failure, board-size API failure signature, generic decoder exception redaction, and sample-quota counterexamples; root-visit mismatch values/delta; malformed visit-target field path, item index, and observed type; generic validator fallback context; credential redaction and text bounds; CLI invalid-argument and missing-database-URL evidence without echoing supplied values; configuration type/range/non-finite timeout preconditions; direct sampling/adapter resource-limit types; PostgreSQL read plus disposal double-failure preservation and disposal as a sole failure; query-timeout setup; WebSocket per-frame message-count bounds and connection-failure URL-path/query-token redaction; analysis transport attribution to request/model/position; rejection of lazy evidence iterables and oversized sequences before copying; validation of example/count limits; explicit human-summary truncation; secondary adapter evidence in `run-failed`; and audit-sink failure evidence in the stderr fallback when the primary event cannot be persisted.

**Verification:** `python -m compileall -q katago_sanity_check.py katago_sanity`; `pytest -q` (38 passed); CLI `--help`. Live PostgreSQL/WebSocket integration remains unrun in this environment. The initial `get_size()` integer-versus-tuple compatibility defect was corrected in Checkpoint 2; this checkpoint improves failure diagnosis and does not claim a new live database run has passed.

**Known limits / review points:**
- The ten retained parse examples are the first ten failures in candidate order; completeness counts remain exact. A future change could select one representative per distinct failure code if the decoder grows multiple failure classes.
- The v1 schema now reflects the inspected C++ producer paths and source-level field structure; a live response is still needed to verify runtime serializer conformance on the user's deployed binary.
- The JSONL audit still preserves full KataGo request/response objects as explicitly intended for protocol diagnosis; that raw operational artifact is separately capped at 512 MiB and should be stored/accessed as sensitive research data. The CLI audit-file close emits a structured secondary warning and changes a successful exit to failure if it cannot close cleanly; because a failed audit sink cannot reliably persist its own close error, the evidence is printed to stderr.

**Next checkpoint:** run the updated CLI from the user's machine against the backed-up/production-read-only database and the WebSocket shim, inspect the `run-failed` or `run-complete` JSONL events, and correct any actual integration mismatch. Do not proceed to the full SQLite experiment driver until this sanity-check checkpoint is ratified.

---

## Checkpoint 4 — executable diagnostics response contract and schema-derived types

**Scope:** correct the Python/C++ response-shape mismatch identified by the user's live run. The producer paths were inspected in cpp/command/analysis.cpp, cpp/command/analysisdiagnostics.h, and cpp/search/searchresults.cpp. No MCTS behavior or diagnostics serialization was changed.

**Producer facts established from source:**
- analysis.cpp attaches makeAnalysisDiagnosticsEnvelope output as the response's diagnostics member.
- analysisdiagnostics.h places model identity at diagnostics.model.internalName and perspective at diagnostics.perspective.{requested,resolvedPlayer}.
- searchresults.cpp emits diagnostics.policy with status, arrayOrder, board dimensions, passIndex, policy vectors, optimism and root-prior processing metadata. If root NN output is unavailable, policy status is unavailable; if optimism evidence is unavailable, its object contains status, reason, and distribution=null.
- diagnostics.moveDetails is an array. Each element identifies move; childNN and selection are optional subobjects controlled by their respective diagnostics options. Selection values are nested under selection, including preLcb, postLcb, and playSelectionValue. Child time-left is serialized as timeLeftTurns.
- renderNoAnalysis returns a metadata-only noResults response: it includes the diagnostics envelope and visit checkpoint, but no root move/policy/child result fields.

**Implemented:**
- Added protocol/analysis-response-v1.schema.json as the executable v1 wire contract and protocol/generate_types.py as the deterministic generator for checked-in protocol_types.py TypedDict views.
- Added a JSON Schema boundary validator. It distinguishes analysis results, metadata-only no-results results, error envelopes, and warning envelopes before the research validator consumes successful analysis reports.
- Model and perspective attribution now follow exact nested producer paths. Recursive find-a-key-somewhere and find-any-matching-length-array shortcuts were removed.
- Policy checks inspect named vectors and dimensions. Move details are validated as a list with their own move identifiers, paired with moveInfos in the producer's shared serialization order, and checked for child-NN availability and nested selection fields. Selection playSelectionValue is compared with the corresponding moveInfos value.
- A no-results variant is treated as a valid wire response that makes this research measurement unevaluable; the validator no longer asks it for root moves or policy arrays.
- A schema mismatch carries bounded structural counterexample evidence: key sets, absent/null/type states for expected nested metadata, policy keys, and up to three move-detail shape summaries. It does not copy policy vectors or arbitrary response payloads.

**Tests added/updated:** synthetic response fixture transcribed from the inspected serializer's emitted field paths (not captured from a running engine); schema validation; schema-to-TypedDict reproducibility; no-results variant and unevaluable classification; absent-versus-null evidence; array-shaped moveDetails; and unavailable optimistic-head object shape.

**Verification boundary:** producer source paths and field names were inspected on the branch. The branch checkout/build toolchain is not mounted in this execution environment, so Python tests, C++ tests, and live WebSocket rerun have not been executed here. Do not regard the wire schema as ratified until python -m pytest -q passes and one actual response from the running KataGo binary validates against it.

**Contract review correction:** the schema now makes result and no-results diagnostics variants explicit through schema-derived TypedDict subclasses. Root-moves result payloads require policy, move details and visit checkpoint; no-results requires the checkpoint but omits search facts. Move details require childNN and selection for the rootMoves level requested by this tool. Checkpoint variants distinguish pending from unreached targets. The generator emits Python boolean literals correctly. Move-details and moveInfos are paired by serializer order (both are emitted from the same search result vector), avoiding an unnecessary uniqueness assumption about move strings.

**Stream-envelope review correction:** analysis warnings are emitted as `{id, field, warning}` messages by the C++ engine and may precede search reports. The WebSocket adapter now preserves them in the returned/audited message list while applying separate response and total-message bounds; the schema boundary validates then filters warning envelopes before visit-stream semantics. Schema mismatch selection unwraps nested `oneOf` contexts to report the deepest field-level failure, and the human error includes the bounded leaf message. The successful-result variant also explicitly excludes the `noResults` discriminator.

**Final static-review correction:** the TypedDict generator and checked-in output now use identical Python literal quoting for enum/string constants; the policy-vector test asserts the current semantic error wording; the Analysis Engine docs describe `moveDetails` as an array and use the child-NN unavailable variant. A WebSocket adapter regression covers a C++-shaped warning envelope arriving before a final response.

**Fixture provenance:** the current Python success fixture is a manually transcribed structural fixture based on the inspected C++ serializer, not a captured runtime JSONL response. Its schema test proves internal consistency between the schema, generated types and validator; only a live response or a captured serializer fixture can prove the deployed producer conforms to that schema.

---

## Follow-up fix — compatibility facade imports

**Trigger:** the first local test collection after Checkpoint 4 failed before executing tests because `katago_sanity_check.py` still imported `_contains_key`, `_contains_probability_vector`, and `_require_container` from `katago_sanity.analysis`, even though Checkpoint 4 removed those recursive/container helpers. The facade also imported the now-removed `DIAGNOSTIC_POLICY_FIELDS` and `MOVE_DETAIL_FIELDS` settings constants.

**Fix:** removed those obsolete facade imports. Kept the still-existing `_require_mapping` and `_require_sequence` helper re-exports, and retained the still-authoritative `EXPECTED_MODELS`, `RESEARCH_PARAM_FIELDS`, and `VISIT_TARGETS` settings imports.

**Verification:** statically checked the facade against the current `analysis.py` and `settings.py` definitions. A fresh `python -m pytest -q` run is still required; this commit resolves the reported collection-time `ImportError`, but does not claim the full suite passes.

---

## Follow-up fix — schema-first evidence and unexpected accessor test

**Trigger:** the user's first post-facade-fix test run collected successfully and passed 41 tests, with two regression tests failing because their old assumptions no longer matched the schema-first pipeline.

**Fix:** a malformed `pendingTargets[0]` value is now expected to fail at `katago.analysis.response_schema`, before semantic visit-target accounting. The schema-failure projection was strengthened to preserve bounded checkpoint facts: checkpoint keys/state, pending-target list state/count, and up to three indexed type summaries (object summaries contain only key counts, never payload values). The test now asserts the schema path ends at `pendingTargets/0` and the concrete counterexample is retained.

The unexpected-accessor test now uses a schema-valid successful response wrapped in the accessor that raises on `get("isDuringSearch")`. This ensures the failure occurs in the downstream semantic validator and exercises the intended `validator_unexpected_exception` evidence path, rather than being pre-empted by missing required fields in the schema.

**Verification:** the changes are aligned with the observed two failures; a fresh local `python -m pytest -q` run is needed to confirm the suite is green. No production schema constraints were weakened.


## Checkpoint 5 — live wire conformance and workspace consolidation

**Live evidence:** the user ran the updated sanity check against the live read-only PostgreSQL source and KataGo WebSocket shim. The retained witness is `cauldron/sanity_check/protocol-live-2026-11-09.jsonl`. It records a completed run for one sampled position (database ID 19593, turn 24, 19×19, Tromp-Taylor, komi 7.5) against both configured models. Each analysis emitted two partial reports, finished at 1,211 root visits, triggered both requested targets (500 and 1,000), and had no unreached targets. The terminal `run-complete` event reports `status: passed` and two validated analyses.

**What this establishes:** the deployed engine's decoded response stream passed the Python v1 schema/semantic contract for this sampled position and both models; the WebSocket warning/response handling and visit-checkpoint accounting completed end-to-end. This is a one-position protocol-conformance observation, not evidence that the visit-selection anomaly exists, nor a statistically representative model comparison.

**Workspace consolidation:**
- Renamed the former `instr/` workspace to `research/`; this directory is intended to hold investigation projects rather than only the first instrumentation script.
- Renamed the project home from `instr/katago_sanity_check/` to `research/katago/`.
- Renamed the import package from `katago_sanity` to `katago_research`, so its name describes reusable research components rather than the first command that used them.
- Renamed the executable entry point to `sanity_check.py`; tests import package APIs directly rather than relying on a launcher-as-facade.
- Kept `cauldron/` as the evidence/witness area and retained the live JSONL artifact there. The default audit output now goes under `cauldron/sanity_check/`.
- Updated schema-resource lookup, schema identifier, generated-types instructions, test imports, dependency/test configuration, and project documentation to follow the new names.

**Verification boundary:** the live integration run above was executed by the user against their environment. The user also reported that the offline test suite passed before this path-only consolidation. The package/path consolidation itself has not been executed in a local checkout here; a fresh `pytest -q` and CLI `--help` run from `research/katago/` are still required after the move. No research/statistical analysis has been started; position tagging can proceed independently against the retained utilities and evidence.
