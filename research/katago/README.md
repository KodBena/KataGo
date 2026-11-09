# KataGo research workspace

A research workspace for investigating KataGo search behavior and diagnostics. It brings together reusable Python components, executable protocol contracts, the first live integration checker, and retained experimental evidence. The sanity check is one tool in the workspace; the package is intended to be reused by later experiment drivers.

## Workspace layout

- `katago_research/` is the reusable Python package.
- `sanity_check.py` is the protocol-check command-line entry point.
- `tests/` contains offline and contract regression tests.
- `cauldron/` retains raw run evidence and other investigation witnesses.

## Code layout

The command is `python sanity_check.py`; reusable code lives in the `katago_research` package:

- `models.py`, `ports.py`, and `config.py` define the data records, injected interfaces, and run configuration.
- `sgf.py` deterministically decodes SGF main lines. Random turn selection is a separate `select_analysis_position` operation in the sampling workflow.
- `sampling.py` owns candidate sampling and SGF decoding; `analysis.py` owns request semantics; `protocol/analysis-response-v1.schema.json` is the executable response contract and `protocol_types.py` is generated from it.
- `engine_workflow.py` performs the model/search-parameter handshake and per-position model analyses.
- `adapters/` contains PostgreSQL and WebSocket implementations; `audit.py` contains the append-only JSONL writer.
- `runner.py` coordinates the use case through ports; `cli.py` is the composition root that supplies concrete adapters.

Import the package APIs for reuse instead of copying the command. `sanity_check.py` is only the command-line entry point.

## What it checks

1. `query_models` reports both expected searchable `internalName` values.
2. `query_search_params` reports schema version 1 and a non-empty `startupDefaults.searchParams` object.
3. For each sampled position and each model, a `rootMoves` diagnostics request produces valid partial/final responses.
4. Response model attribution, perspective, effective parameter snapshot, policy-head sections (including the board-area-plus-pass vector lengths), child-NN/selection details, move fields, root/edge/child visit fields, and visit checkpoint accounting are present and internally consistent. It also checks the effective/startup values for policy optimism, uncertainty weighting, and LCB selection.
5. Actual root visits agree with `rootInfo.visits`; threshold overshoot is computed from actual visits, and every requested target is accounted for exactly once as triggered or unreached.

The script does not modify PostgreSQL, clear caches, change model configuration, or send elapsed-time report controls. Every request and response is appended and flushed to a JSONL audit log after each step so an interrupted run retains its evidence.

## Install and run

Python 3.11+ is recommended.

```bash
cd research/katago
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m katago_research.protocol.generate_types

export RESEARCH_DATABASE_URL='postgresql+psycopg://USER@HOST/DATABASE'
python sanity_check.py --ws-url ws://HOST:PORT --samples 1 --max-visits 1200
```

Replace `ws://HOST:PORT` with the WebSocket shim URL reachable from the machine running the script. The PostgreSQL URL can instead be passed as `--db-url`.

It samples up to `max(samples * 12, 24)` candidates (hard cap 120) from `normalized_position` in random order, preferring `game_source.raw_content` when an original SGF is available and falling back to `normalized_position.canonical_content`. To bound input size, raw SGFs larger than 1,000,000 characters fall back to the canonical SGF; canonical rows larger than that limit are excluded. It chooses one random main-line turn from each sampled SGF. `game_source.ruleset` takes precedence over the SGF `RU` property; `--default-rules` is used only when neither exists. `KM` and root setup stones are extracted from SGF. SGF variations are ignored, and only the main line is sent, matching LengYue's normalization policy. `sgfmill` 1.1 reports a square board size as one integer; the decoder uses that value for both board dimensions. The JSONL audit record also records whether rules came from `game_source.ruleset`, SGF `RU`, or the explicit fallback.

The default visit targets are 500 and 1000; `--samples` is limited to 1-10 and `--max-visits` to 1,000-100,000. Individual SGFs are limited to 1,000,000 characters, an analysis stream to eight responses, each WebSocket frame to 64 MiB and at most eight JSONL messages per frame. The PostgreSQL random-sampling query has a 30-second server-side statement timeout (the query's `ORDER BY random()` may scan the source table, so the row limit alone is not a compute bound). The append-only audit log has a 512 MiB cumulative cap; rotate it before another run when it reaches that ceiling. On POSIX systems it is created/restricted to mode `0600` because it contains raw analysis-engine request/response data. The default output file is `cauldron/sanity_check/katago-sanity-check.jsonl` and is append-only. Each response is preserved verbatim in the log until the cumulative size cap is reached; on a cap failure the event is not written and the bounded failure evidence is printed to stderr if the audit sink cannot retain it.

Optional reproducibility controls (the seed fixes turn selection and local ordering only; PostgreSQL's `ORDER BY random()` is independent, so a rerun can sample different position IDs):

```bash
python sanity_check.py \
  --ws-url ws://HOST:PORT \
  --samples 3 \
  --max-visits 1500 \
  --seed 20261109 \
  --output run-2026-11-09.jsonl
```

## Notes and limits

- The SQL read runs in a PostgreSQL read-only transaction. It samples from the global `normalized_position` table; no `vsm` tag is needed.
- The original `game_source` SGF is preferred because LengYue's canonical SGF intentionally strips comments, variations, and non-essential metadata. `ruleset` is retained separately in `game_source`.
- If a source SGF has neither `game_source.ruleset` nor SGF `RU`, the explicit `--default-rules` fallback is used and is visible in the sampled-position event in the audit log.
- This is a protocol/serialization sanity check, not a statistical comparison of the two models. It does not try to establish the visit-allocation anomaly.
- The response boundary validates decoded diagnostics messages against the executable v1 JSON Schema before semantic checks. Model attribution and perspective are read from `diagnostics.model` and `diagnostics.perspective`; `moveDetails` is an array with nested `selection`. Regenerate the TypedDict view with `python -m katago_research.protocol.generate_types`.


## Verification boundary

The user completed a live PostgreSQL + WebSocket run on 2026-11-09. Both configured models passed the v1 response contract for one sampled position; each produced two partial reports, reached 1,211 root visits, and triggered the 500 and 1,000 visit targets. The retained witness is `cauldron/sanity_check/protocol-live-2026-11-09.jsonl`. This verifies one end-to-end protocol-conformance case, not the prevalence of any search anomaly.

The user reported the offline suite passing before this directory/package consolidation. Re-run `pytest -q` and `python sanity_check.py --help` from this project directory after the move; this remote reorganization has not itself been executed in a local checkout.

## Failure evidence (ADR-0022)

A failed or unevaluable check raises `SanityCheckError` with a required `FailureEvidence` value. The exception cannot be constructed without evidence. Each payload contains:

- `checkId` and `failureCode`: stable identity for the check and the specific failure condition.
- `outcome`: `failed` when an assertion/check was evaluated and did not hold, or `unevaluable` when a prerequisite, transport, or malformed payload prevented evaluation.
- `context`: the run/subject identity available at the detection boundary (for sampling this includes the seed, requested samples, candidate count, and attempts).
- `observed`: bounded scalar facts such as the actual/expected visit counts or parser stage and exception type. For malformed array entries, the evidence also identifies the field path, item index, and observed type/value representation.
- `examples` and `exampleCount`: attributable counterexamples, with exact/truncated/unknown completeness.

For SGF decode failures the subject is the `normalized_position` ID. The evidence captures the SGF length and failing stage, plus the exception type. Parser and unexpected decoder exception text is redacted because diagnostics can echo rejected or SGF-derived input. The narrow board-size API boundary retains only the known static `TypeError: cannot unpack non-iterable int object` signature that identified the `sgfmill` contract mismatch; other exception messages at that boundary are redacted because they might contain SGF-derived values. Raw SGF is never copied into failure evidence. Sampling retains at most ten parse-failure examples while counting every attempted candidate and every failure exactly. The audit record declares how many are shown and omitted. CLI argument parsing, a missing database URL, and typed configuration preconditions use this same evidence surface; invalid raw argument values and database credentials are not echoed.

The JSONL `run-failed` event contains `status`, a human `error` projection, the structured primary `evidence` object attached to the raised exception, and `secondaryEvidence` when cleanup also fails. Analysis request/response transport and audit errors are enriched with the request ID/action, model, position ID, turn, and board dimensions where available. Low-level transport, audit, and unexpected workflow exception strings are not echoed; exception type and operation context are retained to avoid exposing URL paths/query tokens or untrusted payload fragments. Analysis responses are written before validation, so a protocol-validation failure also has its original response available in the preceding audit events. A formatting or audit-write failure is reported separately and does not replace the primary check outcome. The terminal renderer shows at most three retained examples and says when it is rendering only part of the retained set; the full bounded set remains in the JSONL evidence.

Example shape (illustrative):

```json
{
  "checkId": "position_sampling.decoded_quota",
  "failureCode": "insufficient_decodable_positions",
  "outcome": "unevaluable",
  "context": {
    "seed": 814564926471307445,
    "requestedSamples": 1,
    "candidateCount": 5,
    "candidatesAttempted": 5,
    "decodedCount": 0,
    "parseFailureCount": 5
  },
  "observed": {
    "requiredDecodedCount": 1,
    "actualDecodedCount": 0
  },
  "examples": [
    {
      "subject": "normalized_position:7943",
      "facts": {
        "sourceCheckId": "sgf.decode",
        "sourceFailureCode": "syntax_parse_failed",
        "stage": "SGF syntax parsing",
        "exceptionType": "TypeError",
        "exceptionMessageRedacted": true
      }
    }
  ],
  "exampleCount": {
    "total": 5,
    "shown": 5,
    "omitted": 0,
    "completeness": "exact"
  }
}
```

The example values above illustrate the schema; they are not a claim about the user's latest database run. Exception-derived text is bounded, control characters are escaped, common credential forms are redacted, and arbitrary request/response objects or SGF strings are not embedded in the evidence payload.
