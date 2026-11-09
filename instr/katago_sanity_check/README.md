# KataGo diagnostics sanity check

A read-only, first-step integration check for the new analysis-engine diagnostics. It tests both configured models against randomly sampled LengYue SGFs, using ordinary analysis requests through the existing WebSocket shim.

## Code layout

The command remains `python katago_sanity_check.py`, while reusable code now lives in the `katago_sanity` package:

- `models.py`, `ports.py`, and `config.py` define the data records, injected interfaces, and run configuration.
- `sgf.py` deterministically decodes SGF main lines. Random turn selection is a separate `select_analysis_position` operation in the sampling workflow.
- `sampling.py` owns candidate sampling and SGF decoding; `analysis.py` owns the analysis-engine request/response contract.
- `engine_workflow.py` performs the model/search-parameter handshake and per-position model analyses.
- `adapters/` contains PostgreSQL and WebSocket implementations; `audit.py` contains the append-only JSONL writer.
- `runner.py` coordinates the use case through ports; `cli.py` is the composition root that supplies concrete adapters.

Import the package APIs for reuse instead of copying the script. `katago_sanity_check.py` remains as a backwards-compatible launcher/import facade.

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
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export RESEARCH_DATABASE_URL='postgresql+psycopg://bork@192.168.122.1/omegago'
python katago_sanity_check.py --ws-url ws://HOST:PORT --samples 1 --max-visits 1200
```

Replace `ws://HOST:PORT` with the WebSocket shim URL reachable from the machine running the script. The PostgreSQL URL can instead be passed as `--db-url`.

By default it samples up to 24 candidate rows from `normalized_position` in random order, preferring `game_source.raw_content` when an original SGF is available and falling back to `normalized_position.canonical_content`. It chooses one random main-line turn from each sampled SGF. `game_source.ruleset` takes precedence over the SGF `RU` property; `--default-rules` is used only when neither exists. `KM` and root setup stones are extracted from SGF. SGF variations are ignored, and only the main line is sent, matching LengYue's normalization policy. `sgfmill` 1.1 reports a square board size as one integer; the decoder uses that value for both board dimensions. The JSONL audit record also records whether rules came from `game_source.ruleset`, SGF `RU`, or the explicit fallback.

The default visit targets are 500 and 1000; `--max-visits` must be at least 1000. The default output file is `katago-sanity-check.jsonl` and is append-only. Each response is preserved verbatim in the log.

Optional reproducibility controls:

```bash
python katago_sanity_check.py \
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
- The response validator follows the documented high-level payload contract supplied for this extension. If the implementation uses different key paths for the same documented data, update the validator to the actual published schema rather than weakening validation silently.


## Verification boundary

Offline tests cover the protocol validators, request construction, coordinate conversion, and the `sgfmill` integer board-size API shape with a focused test double. A live database + WebSocket run is still required to verify the installed dependency versions and the actual KataGo response schema.
