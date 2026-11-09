# KataGo MCTS Research Diagnostics — Version 1 Design Proposal

**Status: prior v1 baseline ratified; architecture refinements proposed for ratification.** The request/envelope/parameter-query baseline was accepted on 2026-11-09. Section 10.7 records source-grounded refinements that require review before implementation.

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
- The detail switches are optional booleans. Proposed level-dependent defaults: `includePolicyHeads` defaults to `true` at either level; at `level: "root"`, move-specific `includeChildNNValues` and `includeSelectionBreakdown` default to `false`, and explicitly setting either to `true` is an error; at `level: "rootMoves"`, those two switches default to `true` and may be disabled independently. This resolves the mismatch between a root-only level and move-specific detail switches.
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
- `reportAtVisits` requires an enabled `includeDiagnostics` object, because target/overshoot metadata is part of `diagnostics.visitCheckpoint`. It is mutually exclusive with both `reportDuringSearchEvery` and `firstReportDuringSearchAfter`; combining them is a field-specific error. Any request with an enabled `includeDiagnostics` object is also rejected if either time-based field is present, even when `reportAtVisits` is omitted. Thus a diagnostics request either uses visit-triggered partial snapshots or produces only its final diagnostic response. Legacy time-based reporting remains available to non-diagnostics clients for backward compatibility.

The existing `rootInfo.visits`, per-move `edgeVisits`, and child-node `visits` keep their current meanings. The final response remains emitted exactly once with `isDuringSearch: false`.


**Implementation status (Checkpoint 9):** This contract is implemented. Root-visit updates notify the AsyncBot reporting worker through a condition variable; search workers do not serialize reports, and the diagnostics callback path performs no timed wait. The count in `visitCheckpoint.actualRootVisits` is extracted from the exact `rootInfo.visits` value placed in that response. The callback worker groups every target at or below that count and advances only after the serialized snapshot returns. If search finishes before a partial callback accounts for a reached target, final rendering consumes it there. The waiter and notifier share a mutex around condition-variable predicate transitions to prevent a lost wake. Each armed threshold is one-shot and is disarmed on notification, so root visits do not keep taking the notification mutex while the reporting worker serializes; the per-root-visit hot path uses an atomic threshold fast path and only locks once after a target is crossed. An NN-less AsyncBot integration test is included in the `runoutputtests` suite. Full executable build/runtime validation is delegated to the user's checkout.

### Upstream timing issue reference

Upstream [KataGo issue #1197](https://github.com/lightvector/KataGo/issues/1197) was specifically titled “firstReportDuringSearchAfter apparently not honored.” The maintainer explained that the initial time could expire before the root NN evaluation became reportable, and described the v1.16.5 mitigation: retry at short intervals with backoff until a real root report exists ([maintainer response](https://github.com/lightvector/KataGo/issues/1197#issuecomment-4531989752)). The supplied source snapshot already contains matching retry/backoff logic in `AsyncBot::internalSearchThreadLoop`. This issue does not establish that every recurring interval is broken; the visit-based design is adopted because the research sampling contract should be based on actual root visits, not elapsed time.

## 9. Cohesive implementation boundaries after architecture investigation

The earlier fine-grained implementation order is withdrawn. It separated work by
individual evidence type and source layer before the dependencies among those
layers had been traced. The investigation shows that several of those proposed
steps are not independently useful: policy-head retention crosses every NN
backend, common evaluator post-processing, `NNOutput`, cache ownership, and
Search serialization; selection decomposition is only trustworthy when captured
inside the existing move-ordering calculation.

The implementation should follow the following **architectural boundaries**,
not one commit per file, backend, or JSON field:

1. **Search-evidence payload.** One cohesive change spanning backend policy-head
decoding, common evaluator post-processing, `NNOutput` ownership/copy/aggregation,
resident NNCache payload accounting and incomplete-hit handling, Search's root
policy/child/selection evidence extraction, the existing analysis serializer,
focused tests, and protocol documentation. These pieces jointly establish one
truthful root-and-immediate-moves payload. Do not land a serializer that cannot
yet be supplied by Search, a cache representation that cannot be consumed by
Search, or a policy-head field reconstructed from an already-blended output.
2. **Visit-triggered reporting.** One cohesive change spanning `reportAtVisits`
validation and reset/propagation, the post-`setPosition` root-visit observer,
notifications from root-stat updates, the AsyncBot callback worker, partial and
final checkpoint metadata, race/overshoot/final-drain tests, and protocol
documentation. The observer must be event/count-driven; the diagnostics path
must not use a timed wait or either legacy time-based report field.
3. **Integration and closeout.** Verify ordinary requests remain unchanged,
model identity and settings snapshots remain correct, diagnostics do not change
MCTS move choice, in-memory and persistent cache cases behave as specified, all
partial/final report cases are covered, and the relevant build/test targets pass.

`query_search_params`, typed `includeDiagnostics` parsing, and the versioned
metadata envelope are already implemented in the preceding accepted patches;
they are not reasons to create further intermediate abstractions. Existing
`rootInfo` and `moveInfos` already own much of the search evidence and should
remain authoritative (see Section 10.1).

The two implementation changes above may touch many files because the feature
crosses genuine ownership boundaries. Their patch/commit boundaries should be
the complete, reviewable behavior of each concern, not artificial sub-steps
that leave temporary or duplicate representations behind.

## 10. Cross-layer data map and proposed v1 refinements

This section records the source investigation that precedes the remaining
implementation. It distinguishes facts already emitted by KataGo from evidence
that must be retained or exposed at its actual calculation site.

### 10.1 Existing response fields are the source of truth

`Search::getAnalysisJson` in `cpp/search/searchresults.cpp` already emits:

- `rootInfo.visits` and the existing searched root statistics;
- raw root NN values in `rootInfo` (`rawWinrate`, `rawLead`,
  `rawScoreSelfplay`, `rawScoreSelfplayStdev`, `rawNoResultProb`,
  `rawStWrError`, `rawStScoreError`, and `rawVarTimeLeft`);
- per-move `moveInfos` values including `visits`, `edgeVisits`, `weight`,
  `edgeWeight`, `prior`, searched winrate/score/utility values, `lcb`,
  `utilityLcb`, `order`, and final `playSelectionValue`.

These fields must not be copied into a second diagnostics namespace. In
particular, `edgeVisits` is the root edge's allocation count; `visits` is the
child node's visit count. They are not interchangeable, and both remain in
`moveInfos` with their existing meanings. Root raw NN data remains in
`rootInfo`; diagnostics adds no duplicate `rootNN` object.

`Search::getAnalysisData` already carries the immediate child `SearchNode*`
through `AnalysisData::node`. A child node's `getNNOutput()` is the available
source for its raw post-move evaluation. A missing child or missing NN output
must be serialized as unavailable/null, never replaced with FPU values or
searched MCTS aggregates.

### 10.2 Policy heads are blended in logit space

The supported backend result-decoding paths (Eigen, ONNX, TensorRT, OpenCL,
Metal, and the shared CUDA/ROCm implementation) combine the ordinary and
optimistic policy channels as

`baseLogit + (optimisticLogit - baseLogit) * policyOptimism`.

These values are logits at that point, despite the historical `policyProbs`
name. `NNEvaluator::evaluate` subsequently applies common policy post-processing
including policy temperature/scaling, legal-move filtering, softmax, and pass
handling. Therefore:

- retain each raw head's logits before the existing logit blend;
- derive independently normalized ordinary and optimistic head distributions
  by applying the same common post-processing to each retained head;
- report `afterOptimismBlend` from the actual existing blended output after its
  normal common post-processing;
- never describe the operation as a linear mixture of probability arrays or
  reconstruct either head from the blended distribution.

The separately reported distributions are evidence views; they must not feed
back into MCTS or replace the existing blended path. Report the actual optimism
coefficient used for the root output and the configured/effective non-root
coefficient. Some model formats use only one policy channel (including older
model versions); for those, the optimistic head is genuinely unavailable and
must be represented as such, not fabricated by copying the ordinary head.

The root's static policy prior is available from
`NNOutput::getPolicyProbsMaybeNoised()`. At the root this points to the output
after root-specific temperature, Dirichlet noise, avoid-move rescaling, and root
hint processing when those transformations are enabled. That is the appropriate
source for `effectiveRootPrior`. The policy array's location mapping remains
row-major board points with pass last; illegal/unavailable entries should be
encoded explicitly (proposed `null`) rather than exposing the internal negative
sentinel as an undocumented number.

`wideRootNoise` and `antiMirror` are later selection-time behaviors in the
search exploration path, not static transformations in that root prior array.
They must be identified separately in effective search settings/metadata; do
not claim that the static prior array already includes them.

### 10.3 Root and child NN value evidence

Root raw NN values are already emitted by the ordinary `rootInfo` path and must
remain there. For immediate children, `AnalysisData::node` points to the child
whose NN output represents the position **after the candidate move**. Expose
that output only when `includeChildNNValues` is enabled at `rootMoves` level.

NN output values are stored in White-canonical perspective. The child serializer
must apply the same one-time perspective conversion used for existing reported
root values. For a Black analysis perspective, win/loss are swapped and signed
score/lead values are negated; probabilities that are not player-relative,
standard deviations, and error magnitudes retain their sign. Copy the established
root field conventions where applicable: `rawStWrError` is reported as
`shorttermWinlossError * 0.5`, `rawStScoreError` is the score-error value, and
`rawVarTimeLeft` is in turns. Score and lead are in points. Do not introduce a
second, slightly different unit convention for child data.

If a child has no NN output (for example, it has not been evaluated or is
terminal), explicitly report unavailable/null. The searched values in
`moveInfos` remain separate and unchanged.

### 10.4 Capture selection stages inside the authoritative calculation

`Search::getPlaySelectionValues` in `cpp/search/searchresults.cpp` is the
calculation that supplies ordinary move ordering and the `playSelectionValue`
reported by `moveInfos`. Its existing path computes the candidate values,
calculates LCB/radius values and eligibility, and conditionally adjusts the
best eligible move. Later chosen-move pruning/subtraction, optional human-policy
blending, and final scaling can still change the value.

Capture the following at the existing calculation sites:

- `preLcb`: the selection value immediately before the LCB adjustment block;
- `postLcb`: the value immediately after that block;
- `playSelectionValue`: the existing final value used for ordering (already
  present in `moveInfos`);
- LCB radius, candidate eligibility, and whether an adjustment was actually
  applied.

Eligibility and adjustment are different facts: the best LCB candidate may be
eligible even when LCB selection is disabled, or when the configured legacy
selection condition prevents the adjustment. The diagnostic values should be
returned through a narrowly-scoped optional side result from the same function;
the JSON serializer must not reimplement the formula. With diagnostics disabled,
the ordinary calculation and output must remain unchanged. The new fields must
not alter move order or selected move.

### 10.5 NNCache: retain the resident cache, do not redesign it

The two policy-head values can be retained as optional diagnostic evidence on
`NNOutput`, which is already the shared object held by the resident in-memory
NNCache. Copy/assignment and multiple-symmetry aggregation must preserve the
optional arrays; `nnOutputFootprintBytes` must account for their allocated
memory so the existing cache byte budgets remain truthful.

No diagnostics flag should be added to `NNInputs::getHash`: that flag changes
which evidence is retained, not the model's evaluation. The current hash already
includes effective `nnPolicyTemperature` and `policyOptimism`, so those search
inputs remain distinct as they are today.

The `NNOutput` evidence needs two distinct facts: (a) whether the requested
head evidence was captured and its common post-processing completed, and (b)
whether this model architecture actually has a distinct optimistic head. Keep
these separate (for example, an internal `policyHeadEvidenceCaptured` marker
plus an `optimisticHeadAvailable` property). A completed single-head evaluation
is captured-but-optimistic-unavailable; an ordinary legacy cache entry or a
persistent v1 entry whose head evidence was never collected is
not-captured. Cache completeness must be tested using the capture marker, not
by checking whether the optimistic array is non-null. This avoids repeatedly
re-evaluating single-head models and avoids mistaking old entries for valid
single-head evidence. The capture marker is internal cache/evaluation state;
it does not need to become a second public schema control.

A cache hit with no retained head evidence is incomplete **only for a request
that explicitly asks for policy-head diagnostics**. That root evaluation should
perform a fresh forward pass that captures the heads and pass the enriched
`NNOutput` through the existing same-key cache `set` path. The inspected direct,
probed, chained, and two-level cache paths already replace/shadow same-key
entries; no new cache key, lookup layer, or cache subsystem is proposed. An
ordinary request continues to accept the ordinary cached entry without extra
work. Root `SearchNode`s can themselves be reused across searches, so checking
only `NNEvaluator` cache hits is insufficient: the root's existing `NNOutput`
must also be checked for captured head evidence in
`Search::maybeRecomputeExistingNNOutput`. If it is missing, the existing root
re-initialization path must request the evidence and replace the root output;
if it is already present, it is reused. Multiple-symmetry evaluation already
bypasses NNCache because symmetry is not in the hash; its existing averaging
path should average the retained per-head distributions alongside the blended
policy.

Persistent `.nnevals` v1 entries do not contain separate policy heads. Do not
change that persistent format in this work. When a diagnostics root request
hits such an entry, recompute that root output once and promote the enriched
entry into the resident level-one cache through the existing two-level
replacement path (which shadows the old level-zero source). Subsequent requests
in that process can reuse the enriched resident entry. After a process restart,
an old persistent v1 entry may again require one diagnostic root forward pass.
This is the bounded cost of preserving the existing persistent format while
keeping the resident NNCache usable; it does not require disabling NNCache.

### 10.6 Visit-triggered reporting is an event, not a timer

Root visits are updated through the root statistics update path in
`cpp/search/searchupdatehelpers.cpp` (`addLeafValue` and
`recomputeNodeStats`/`updateStatsAfterPlayout`). With multiple search threads,
updates may be accumulated and become visible in batches. A requested visit
threshold is therefore a trigger threshold, not a promise of an exact sample
count; overshoot is expected and must be reported explicitly.

There is one additional startup edge case: `Search::setPosition` may filter
reused root children and rewrite `rootNode->stats.visits` before the search
starts. Initialize/check the target observer after that setup (at the search
begun boundary) so a reused tree already above a target does not miss the
checkpoint. During search, the root-stat update path should only record/notify
crossed targets. The AsyncBot callback worker should perform response
serialization; search workers must not serialize JSON or block on the callback.

For diagnostics requests, the callback worker waits on a notification/queue
without a timed sampling interval. Multiple targets crossed before a callback
is rendered may be grouped. Each partial response reports its actual
`rootInfo.visits`, all targets attributed to that snapshot, and their overshoot.
At search end, drain any pending notification, account for any remaining targets
that the final actual root count has reached, list unreached targets, and emit
the ordinary final response exactly once. No diagnostics research snapshot may
be scheduled using `reportDuringSearchEvery` or
`firstReportDuringSearchAfter`.

### 10.7 Proposed v1 contract refinements requiring ratification

The source investigation recommends the following refinements to the previously
ratified proposal. They preserve the objective while avoiding duplicated or
misleading fields:

1. **No duplicate root NN object.** Keep existing raw root NN fields in
   `rootInfo`; do not emit `diagnostics.rootNN`.
2. **Name the policy stages honestly.** The model blends policy logits, not
   normalized probabilities. Retain the separate logits internally and emit
   independently post-processed head distributions plus the actual blended
   distribution and post-root-transform prior. Do not imply a probability-space
   blend.
3. **Represent single-head models honestly.** When the loaded model does not
   expose a distinct optimistic policy head, emit an explicit unavailable/null
   value and a reason/status; do not duplicate the ordinary head.
4. **Make `level` meaningful.** At `level: "root"`, root policy-head evidence
   remains available, while the move-specific `includeChildNNValues` and
   `includeSelectionBreakdown` switches default to `false`; explicitly setting
   either to `true` at this level is a validation error. At `level: "rootMoves"`,
   both default to `true` and may be disabled independently. This replaces the
   current parser's unconditional `true` defaults, which otherwise allow
   accepted requests to silently ask for move evidence that the chosen level
   cannot return.
5. **Preserve NNCache without changing its format or key.** Keep resident
   NNCache and same-key replacement; recompute only a diagnostics root cache hit
   whose head evidence was not captured. Track evidence-capture completeness
   separately from whether the model has a distinct optimistic head, so valid
   single-head evaluations are reusable. Keep persistent `.nnevals` v1
   unchanged; old disk entries incur one extra root forward pass before being
   promoted to resident memory. Do not redesign or disable the cache merely
   for diagnostics.
6. **Bind visit checkpoints to diagnostics.** `reportAtVisits` requires an
   enabled `includeDiagnostics` object, since the trigger/overshoot metadata is
   part of `diagnostics.visitCheckpoint`. A diagnostics-enabled request rejects
   either legacy time-based report field, whether or not `reportAtVisits` is
   supplied. A diagnostics request with no `reportAtVisits` emits final-only
   diagnostics. Non-diagnostics requests retain legacy time-based reporting.

These are proposals for user ratification before implementation. In particular,
item 4 changes the defaults of already-implemented request parsing, and item 6
constrains the request contract beyond the original work order's preference.
