# KataGo MCTS Research Diagnostics — Version 1 Design Proposal

**Status: ratified by the user on 2026-11-09.** This document is the accepted v1 design baseline; subsequent implementation changes are staged into separate bounded checkpoints.

## 1. Scope and compatibility

The feature remains an additive, opt-in extension of the existing analysis-engine JSON-lines protocol. It uses the existing `action` field for metadata queries, the existing analysis request path for searches, and the existing response renderer for both partial and final search reports. It does not add another process, model selector, transport, WebSocket implementation, or Python-side functionality.

Ordinary queries that omit diagnostics retain their current output and search behavior. The new parameter-query action does not enqueue a search.

## 2. Request: opt-in diagnostics

The proposed analysis-request field is:

```json
{
  "includeDiagnostics": {
    "version": 1,
    "level": "rootMoves",
    "includePolicyHeads": true,
    "includeChildNNValues": true,
    "includeSelectionBreakdown": true
  }
}
```

Rules:

- Omitted or `false` disables diagnostics. A diagnostics object enables them; the boolean value `true` is not accepted.
- `version` is required and must be the integer `1`.
- `level` is required and must be `root` or `rootMoves`.
- The three detail switches are optional booleans and default to `true`; callers can independently set any of them to `false` to reduce response size.
- A non-object value other than `false`, a missing/invalid version, an unknown level, a non-boolean detail switch, or an unknown key inside the object is a field-specific query error. These reporting controls do not belong in `overrideSettings`.
- The parsed options are reset for every JSON-lines query and copied to every `analyzeTurns` request created from that query.

`root` includes root-level diagnostics only. `rootMoves` also includes one detail record for each root candidate represented by ordinary `moveInfos`, keyed by the same unambiguous move coordinate/pass value.

## 3. Response: versioned additive envelope

Diagnostics appear in the existing analysis response, on every visit-triggered partial report and on the one ordinary final report:

```json
{
  "id": "...",
  "turnNumber": 12,
  "isDuringSearch": true,
  "moveInfos": [],
  "rootInfo": { "visits": 503 },
  "diagnostics": {
    "schemaVersion": 1,
    "model": { "internalName": "..." },
    "perspective": {
      "requested": "sideToMove",
      "resolvedPlayer": "BLACK"
    },
    "analysisPVLen": 15,
    "searchParams": {},
    "policy": {},
    "rootNN": {},
    "moveDetails": [],
    "visitCheckpoint": {}
  }
}
```

The example is illustrative; `moveDetails` is omitted at `level: "root"`, and each optional section follows its detail switch. Existing `moveInfos`, `rootInfo`, `visits`, `edgeVisits`, and `playSelectionValue` remain authoritative and unchanged.

`model.internalName` is taken from the evaluator selected by the request's already-resolved model index, not copied from unvalidated request text. `perspective.requested` records the requested convention (`white`, `black`, or `sideToMove`); `resolvedPlayer` records the concrete root player (`WHITE` or `BLACK`). New raw child values are converted to this same resolved analysis perspective so they can be compared consistently with existing reported values. Probabilities, score units (points), error units, and any canonical NN-only values must be explicitly named/documented; no unlabeled mixture of White-canonical and analysis-perspective values is allowed.

## 4. One source of truth for search parameters

Add the special action `query_search_params`, parallel to `query_models` and `query_version`. It returns a versioned snapshot of the analysis engine's startup-loaded search defaults, without starting a search:

```json
{
  "id": "params-1",
  "action": "query_search_params",
  "schemaVersion": 1,
  "startupDefaults": {
    "searchParams": {},
    "perspective": "sideToMove",
    "analysisPVLen": 15
  },
  "startupOnlyParams": ["useEvalCache", "evalCacheMinVisits", "nodeTableShardsPowerOfTwo"],
  "perQueryControls": [
    "maxVisits",
    "rootFpuReductionMax",
    "rootPolicyTemperature",
    "analysisPVLen",
    "overrideSettings"
  ]
}
```

`startupDefaults.searchParams` must be the effective parameter state after the analysis config has been loaded and KataGo's analysis-mode defaults have been applied. It must not ask the downstream driver to read the remote machine's config file. The serializer must cover all search-affecting `SearchParams` values, including config-backed values that the existing `changeableParametersToJson()` omits (notably `avoidRepeatedPatternUtility`, `antiMirror`, startup-only eval-cache/node-table settings, and the configured human-SL profile when applicable). It should use the existing JSON parameter names where they already exist and stable documented names for additional fields.

`perQueryControls` identifies the analysis protocol's direct per-request controls plus `overrideSettings`. The action reports startup defaults; it is not a substitute for the exact effective parameters of an individual analysis. For that, every diagnostics-enabled analysis response carries `diagnostics.searchParams`, serialized from that request's final `SearchParams` **after** `overrideSettings` and direct query fields (`maxVisits`, `rootFpuReductionMax`, and `rootPolicyTemperature`) have been applied. This makes the analysis response the authoritative per-query snapshot while `query_search_params` exposes remote startup defaults. The same serializer and field names are used in both places.

The per-query snapshot also includes `analysisPVLen`, which is an analysis-engine setting rather than a `SearchParams` member. Values that cannot be changed after initialization are still reported and listed in `startupOnlyParams`; in the current implementation these are `useEvalCache`, `evalCacheMinVisits`, and `nodeTableShardsPowerOfTwo`. They are not silently omitted from the server snapshot.

## 5. Policy evidence

When `includePolicyHeads` is enabled, emit root-only policy arrays with a common documented board-location mapping (row-major board points, pass last). Every array names its processing stage:

- `ordinaryHead`: ordinary/base neural policy head before optimism blending.
- `optimisticHead`: optimistic neural policy head before optimism blending.
- `afterOptimismBlend`: the distribution after the configured policy-optimism blend.
- `effectiveRootPrior`: the effective root prior actually used by root search, after root-specific processing.

The response also records the effective non-root and root optimism coefficients. The `effectiveRootPrior` metadata states which transformations were applied, including legal-move filtering, root policy temperature, Dirichlet noise, avoid-move rescaling, and root hints where applicable. A pre-temperature or pre-noise array is never labeled as the final root prior. Illegal-move representation and array mapping are documented explicitly. The separate head outputs must be retained before the existing blend; they must not be reconstructed from the blended `policyProbs`.

## 6. Raw child NN evidence

When `includeChildNNValues` is enabled at `rootMoves` level, each move detail contains:

- move coordinate/pass;
- `childNNAvailable`;
- a separate `childNN` object when available, otherwise explicit `null`/unavailable;
- raw win and loss probabilities, no-result probability when supported, raw score mean/stdev and lead, short-term win/loss and score errors, and time-left/no-result fields when supported by the model.

These are predictions for the position after the candidate move, not searched child averages. Missing child nodes or missing NN outputs are never filled from MCTS statistics. Perspective and units match the resolved analysis perspective and are stated in the schema.

## 7. Selection decomposition

When `includeSelectionBreakdown` is enabled, each root move has:

- `preLcb`: the value entering LCB selection adjustment;
- `postLcb`: the value immediately after LCB adjustment;
- `playSelectionValue`: the final existing value used for move ordering, equal to the existing `moveInfos[].playSelectionValue`.

Also emit LCB eligibility and adjustment/radius details when the existing selection calculation can provide them directly. These values must come from the same `getPlaySelectionValues` calculation used by ordinary ordering; the serializer must not independently reimplement the LCB formula. The immediate post-LCB value is deliberately distinct from final `playSelectionValue`, because later chosen-move subtraction/pruning, optional human-policy blending, and scaling can still alter the final value. Diagnostics must not change move choice.

## 8. Visit-triggered snapshots; no time-based research cadence

Add the top-level analysis request field:

```json
"reportAtVisits": [500, 1000, 2000]
```

Rules:

- It is an array of positive integers in strictly increasing order; malformed arrays fail with a field-specific error.
- It is independent of `maxVisits`; it requests a partial report when search first observes the root visit counter at or above a target.
- Visit-triggered callbacks are event/count-driven, not scheduled by `reportDuringSearchEvery` or `firstReportDuringSearchAfter`. The implementation should arrange notification from root-visit updates rather than treating a wall-clock interval as the sampling contract.
- Multiple targets crossed before a report can be emitted are grouped into one partial report. Each target is reported at most once.
- Every snapshot records the actual `rootInfo.visits` count, the targets that triggered it, and per-target overshoot (`actualRootVisits - target`). It never labels an overshot count as an exact target sample.
- If a target is not reached before search ends, it is listed as not reached in the final report. If the final search state crosses a target before a partial callback reports it, the final report accounts for that target without creating a duplicate final response.
- `reportAtVisits` is mutually exclusive with both `reportDuringSearchEvery` and `firstReportDuringSearchAfter`; combining them is a field-specific error. Any request with an enabled `includeDiagnostics` object is also rejected if either time-based field is present, even when `reportAtVisits` is omitted. Thus a diagnostics request either uses visit-triggered partial snapshots or produces only its final diagnostic response. Legacy time-based reporting remains available to non-diagnostics clients for backward compatibility.

The existing `rootInfo.visits`, per-move `edgeVisits`, and child-node `visits` keep their current meanings. The final response remains emitted exactly once with `isDuringSearch: false`.

### Upstream timing issue reference

Upstream [KataGo issue #1197](https://github.com/lightvector/KataGo/issues/1197) was specifically titled “firstReportDuringSearchAfter apparently not honored.” The maintainer explained that the initial time could expire before the root NN evaluation became reportable, and described the v1.16.5 mitigation: retry at short intervals with backoff until a real root report exists ([maintainer response](https://github.com/lightvector/KataGo/issues/1197#issuecomment-4531989752)). The supplied source snapshot already contains matching retry/backoff logic in `AsyncBot::internalSearchThreadLoop`. This issue does not establish that every recurring interval is broken; the visit-based design is adopted because the research sampling contract should be based on actual root visits, not elapsed time.

## 9. Proposed implementation order after ratification

1. Implement and document `query_search_params` plus one complete, shared `SearchParams` JSON serializer. This is a standalone protocol capability and can be tested without changing search behavior.
2. Add typed `includeDiagnostics` parsing/reset/copy semantics and response envelope/model/perspective/effective-parameter metadata.
3. Add root search facts and visit counters without NN backend changes.
4. Trace and retain the two policy heads before blending; then serialize root policy stages.
5. Add immediate-child raw NN values.
6. Add selection decomposition by reusing the existing ordering calculation.
7. Implement event-driven `reportAtVisits` snapshots and test threshold/overshoot/final-report behavior.
8. Complete protocol docs, focused tests, build checks, and compatibility audit in separate checkpoints.

Each item is a separate implementation turn and patch/commit. This order is a proposal, not permission to combine stages.
