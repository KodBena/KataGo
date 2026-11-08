# MCTS Research Diagnostics Work Log

## Current state
- Latest checkpoint: Checkpoint 2 — v1 diagnostics design proposal (`design-ratification`; awaiting user ratification).
- Repository provenance: the supplied `KataGo-KodBena.tar.xz` is a source-only archive; its SHA-256 is `6c7f01c5a53be3083d22a5ea1402a6e860cf6311fecc26d09a25ee143338066c`. It contains no `.git` directory or Git objects, so branch, `HEAD`, ancestry, and local working-tree cleanliness cannot be established.
- Working tree: the user applies patches and creates commits in their actual local Git checkout; local commit identity and exact `HEAD` remain unknown here.
- Checkpoint delivery: patch-based. Each patch includes the work-log update and has a suggested exact commit message.
- Next task: after ratification, implement `query_search_params` and the shared complete `SearchParams` JSON snapshot as one bounded protocol capability. Do not begin until the user ratifies this design checkpoint.

## Checkpoint 0 — initial Git-baseline verification
- Status: blocked
- Decision/result: The supplied archive contains the KataGo source tree and relevant touchpoint files, but no `.git` directory and no pre-existing work log. `git status` and `git log` cannot run in the extracted archive. At that point, branch identity, `HEAD`, history, and working-tree changes could not be verified. No synthetic repository or fabricated commit identity was created.
- Files: `DIAGNOSTICS_WORKLOG.md` (created as a separate checkpoint artifact); no source files changed.
- Checks: archive listing — PASS (source tree present); `git status --short --branch` — BLOCKED (not a Git repository); `git log -5 --oneline` — BLOCKED (not a Git repository); build/tests — NOT RUN.
- Commit: not created; the archive has no Git metadata.
- Open items: branch and commit provenance remain unavailable and must be checked in the user's actual local repository after patches are applied.
- Next task: inspect the supplied source snapshot and map the current equivalents of the work-order touchpoints without pretending its Git provenance is known.

## Checkpoint 1 — source-snapshot architecture reconnaissance
- Status: complete
- Decision/result:
  - The source snapshot contains the core architecture assumed by the work order: multi-model hosting and model selection through `AnalysisModelHosts`; a resolved searchable-model index carried by each `AnalyzeRequest`; one `AsyncBot` per hosted searchable model per analysis worker; one common `renderAnalysis` path for partial and final reports; and `Search::getAnalysisJson` as the authority for ordinary response fields.
  - The request parser's reusable `AnalyzeRequest rbase` is reset on every new query. Each selected `analyzeTurns` position is then copied into its own `AnalyzeRequest`. A future diagnostics option must be reset with the other per-query flags and copied at that request-construction point.
  - `AnalysisModelHosts` already resolves exact `internalName` values and refuses unknown/ambiguous names. A diagnostic response can identify the actual selected model from the resolved evaluator; it must not echo an unvalidated requested string or add another model selector.
  - Existing move output includes both child-node `visits` and parent-edge `edgeVisits`, plus `weight`, `edgeWeight`, `prior`, `lcb`, `utilityLcb`, `order`, and `playSelectionValue`. Existing root output includes raw NN values. The existing `getPolicy` path serializes the root `NNOutput::policyProbs`, whereas root search can use `getPolicyProbsMaybeNoised()` from `noisedPolicyProbs`; these are distinct stages and must not be given the same label.
  - `NNOutput` currently stores one `policyProbs` array, `policyOptimismUsed`, and an optional root-transformed `noisedPolicyProbs` array. It does not retain the base and optimistic policy-head distributions separately. The blend is currently performed during backend result decoding in the Eigen, CUDA/ROCm, ONNX, TensorRT, and Metal backend paths. Preserving both heads therefore requires a deliberate cross-backend/data-structure design; reconstructing them later from `policyProbs` is not possible.
  - Root-specific policy processing is performed after NN evaluation: `maybeAddPolicyNoiseAndTemp` can temperature-transform, add Dirichlet noise, rescale after `avoidMoveUntil`, and apply a root hint. The current effective search prior is the root node's `getPolicyProbsMaybeNoised()` result when that transformation object exists. The ordinary `policy` response is not that final root prior.
  - Raw child NN access is structurally available: root/child `SearchNode` objects expose `getNNOutput()`, and `Search::getNodeRawNNValues` already converts a node's raw output into `ReportedSearchValues`. The underlying NN predictions are stored in canonical White perspective; the existing analysis serializer applies its requested-perspective flip when producing root raw fields. New child fields need one explicit perspective convention and must leave absent/unexpanded NN outputs null/unavailable.
  - `Search::getAnalysisData` calls the shared `getPlaySelectionValues` implementation with LCB computation enabled and captures its final selection vector for `playSelectionValue`. In that implementation the LCB bonus is applied at the LCB block, but subsequent `chosenMoveSubtract`/`chosenMovePrune`, optional human-SL chosen-move blending, and final scale normalization can still change the values. Therefore the literal post-LCB intermediate is not necessarily identical to the existing final `playSelectionValue`. The diagnostic should preserve all three meanings: pre-LCB, immediately post-LCB, and final existing selection value. This is a source-grounded refinement that must be ratified before implementing the schema.
  - The current partial-report scheduler is wall-clock based: `AsyncBot::internalSearchThreadLoop` waits on a time period and invokes the callback; there is no visit-threshold callback API. The existing reports can expose actual `rootInfo.visits`; a future visit-target API would require a separately scoped scheduling decision. The work order's fallback of documenting actual visits/overshoot with time-based reports is feasible as a first milestone.
  - The effective search parameters are already held in the per-request `SearchParams` after defaults and `overrideSettings` are applied. `SearchParams::changeableParametersToJson` names relevant fields including `policyOptimism`, `rootPolicyOptimism`, `rootNoiseEnabled`, `rootDirichletNoiseTotalConcentration`, `rootDirichletNoiseWeight`, `rootPolicyTemperature`, `rootPolicyTemperatureEarly`, `useLcbForSelection`, `lcbStdevs`, `minVisitPropForLCB`, `useNonBuggyLcb`, `useUncertainty`, `uncertaintyCoeff`, `uncertaintyExponent`, and `uncertaintyMaxWeight`.
  - Relevant current source map:
    - `cpp/command/analysis.cpp`: `AnalyzeRequest`; `expectedKeys`; per-query reset; model resolution; optional field parsing; per-`analyzeTurns` request copy; shared partial/final renderer.
    - `cpp/command/analysismodels.h/.cpp`: hosted-model namespace, exact `internalName` resolution, and searchable evaluator lookup.
    - `cpp/search/search.h`: analysis JSON API, root/child raw-NN APIs, root visit API, and selection-value API.
    - `cpp/search/searchresults.cpp`: existing response serialization; `getAnalysisData`; root/child value extraction; `getPlaySelectionValues` and LCB adjustment.
    - `cpp/search/searchnode.h`: child access and `getNNOutput()`/`getHumanOutput()`.
    - `cpp/neuralnet/nninputs.h`: current `NNOutput` storage shape.
    - `cpp/neuralnet/nneval.cpp` plus `eigenbackend.cpp`, `cudaandrocmbackend.inc`, `onnxbackend.cpp`, `trtbackend.cpp`, and `metalbackend.cpp`: current model-output decoding and policy optimism blend.
    - `cpp/search/searchnnhelpers.cpp` and `cpp/search/searchhelpers.cpp`: root/non-root optimism selection and root policy transformations.
    - `cpp/search/searchparams.h/.cpp`: effective setting definitions and JSON field names.
    - `cpp/search/asyncbot.cpp`: time-based analysis callback scheduler.
    - `docs/Analysis_Engine.md`: current request fields, ordinary response field semantics, and partial/final response contract.
    - `cpp/tests/testanalysismodels.cpp`, `testanalysiscacheactions.cpp`, and `testanalysiscachelifecycle.cpp`: nearby analysis-engine test coverage; `cpp/runcmdtests.sh` and `cpp/runsearchtests.sh` are relevant test entry points to evaluate when implementation begins.
  - The archive includes additional model/cache integration in the analysis protocol (`cacheContext`, cache actions, and cache lifecycle components) beyond the diagnostics feature itself. Those facilities must be preserved and should not be refactored as part of this work.
  - No implementation or protocol documentation changes were made. The source snapshot cannot be compared reliably with the reviewed 2026-09-07 commit, because neither its Git base nor the reviewed commit's object graph is present. This checkpoint records an archive-specific baseline, not branch ancestry or cleanliness.
- Files: `DIAGNOSTICS_WORKLOG.md` only. No C++ source or protocol documentation files changed.
- Baseline identity: archive SHA-256 `6c7f01c5a53be3083d22a5ea1402a6e860cf6311fecc26d09a25ee143338066c`.
- Key source SHA-256 fingerprints:
  - `cpp/command/analysis.cpp`: `c1ce52dbbc3cfa65a23972fd3a33ebef87c32299bd21f9427e4e2d12bad8cd68`
  - `cpp/command/analysismodels.h`: `c05db827c3ecc51914d76b8175db5f0aa0ac56bd4d815d060cbcd4a7c584b0b5`
  - `cpp/command/analysismodels.cpp`: `05684d6c932ab360d4d3a33740188786c3593d3f6b229e451bc639240d3ef2aa`
  - `cpp/search/search.h`: `6a6f0aa197f4b84274ad016bc3cef982aa63ef28f4a4d88169fa10a584c78850`
  - `cpp/search/searchresults.cpp`: `cc86885e6e3c3db9cd31f27c30bdf3bb819c4fd5f1798289162454ddfb599e91`
  - `cpp/search/searchnode.h`: `8abe1a607aa01bb634c21a5620534e7a1d00d5b9f5f60811f4cef26883dccfdc`
  - `cpp/neuralnet/nninputs.h`: `53a18a9e653bb27b7ed7548b0908dd1f5fe3c83375f94cda9388db08eac0c607`
  - `cpp/neuralnet/nneval.cpp`: `75defa599a6a285bddec7b628510c6b9bd76b6df6be7f7ee42b785ad2e73157a`
  - `cpp/search/searchnnhelpers.cpp`: `9da3811926ec7c113d1d25fd4ddb21d66ee36ef89d3228a88f178e51973c5a2d`
  - `cpp/search/searchhelpers.cpp`: `aa1c9a64a35fe23f537f8926f6ab4519b7a90a7f1e3f738e0e714819b27437ba`
  - `cpp/search/searchparams.h`: `a454baa29540a85d11089e0c284801f23582440ea11b051d927189df6686df0e`
  - `cpp/search/searchparams.cpp`: `a534d714220a7e004d03941d8c562c991a5fd426890e2694e79e3e5a0f89845a`
  - `cpp/search/asyncbot.cpp`: `38240730635fd475f7e3f598de86f585b04403d18855681abc334fb87bb737ba`
  - `docs/Analysis_Engine.md`: `d5fd33bb34a98dfa6d98e5db855a9682aaf91c42e47b00caf4d8adaa4f7660ce`
- Checks:
  - `tar -tJf /mnt/data/KataGo-KodBena.tar.xz` — PASS (archive enumerated; no `.git` paths present).
  - Source symbol/path inspection with `rg` and line-numbered reads of the files listed above — PASS.
  - SHA-256 fingerprinting of the supplied archive and key touchpoint files — PASS.
  - `git status` / branch / `HEAD` / recent history — BLOCKED (archive is not a Git repository).
  - Build/tests — NOT RUN (reconnaissance only; no implementation changes).
- Commit: not created in this environment. Apply the accompanying patch in the actual local Git checkout and commit there; the exact hash is local to that checkout. Recommended local commit message: `docs: record KataGo diagnostics reconnaissance baseline`.
- Open items: (1) verify branch/HEAD/status in the user's Git checkout when available; (2) ratify the v1 request and response schema; (3) ratify the selection diagnostic distinction between the immediate post-LCB intermediate and final `playSelectionValue`; (4) choose an initial perspective convention for new child raw-NN fields; (5) define whether v1 uses time-based snapshots plus actual visits/overshoot or adds `reportAtVisits`.
- Next task: Stage 0 design-ratification checkpoint — settle the v1 diagnostics request schema, response envelope, effective-settings fields, policy stage names, raw-value perspective, selection decomposition, and visit-snapshot semantics. No implementation is authorized until that design checkpoint is ratified.

## Checkpoint 2 — v1 diagnostics design proposal
- Status: design-ratification
- Decision/result:
  - The user accepted the selection interpretation from Checkpoint 1: expose three values, not two — pre-LCB, immediately post-LCB, and the unchanged final `playSelectionValue` used for ordering. This reflects the current `getPlaySelectionValues` pipeline, where later chosen-move and scaling steps can alter the final value.
  - Proposed `includeDiagnostics` v1 object: required integer `version: 1` and `level: "root" | "rootMoves"`; optional detail switches `includePolicyHeads`, `includeChildNNValues`, and `includeSelectionBreakdown` default to true. Omission/false disables diagnostics; malformed object fields receive field-specific errors. Full schema is in `DIAGNOSTICS_V1_DESIGN.md` and remains pending ratification.
  - Added the proposed `query_search_params` action as a server-side source of truth for startup-loaded analysis settings. It reports effective startup search parameters, default perspective, and analysis PV length, plus per-query override controls. Every diagnostics-enabled analysis response separately reports the exact effective `SearchParams` after `overrideSettings` and direct query fields have been applied. Both use one complete shared serializer. This avoids requiring a remote research driver to read the server's configuration file.
  - The existing `SearchParams::changeableParametersToJson()` covers the main tunable set, including optimism, root policy temperature/noise, LCB, and uncertainty, but deliberately omits some config-backed or startup-only fields. The proposed complete serializer must include all search-affecting `SearchParams` values rather than silently reusing that partial set; special handling is needed for `humanSLProfile`.
  - The user vetoed time-based reporting for the research workflow. The design therefore requires a new `reportAtVisits` positive, strictly increasing target array for research partial snapshots. Targets are triggered by actual root visit counts, not by `reportDuringSearchEvery` or `firstReportDuringSearchAfter`. Multiple crossed targets may share a report; each snapshot records actual visits, targets triggered, and explicit overshoot. Unreached targets are recorded in the final report; the final response remains exactly once. Combining `reportAtVisits` with either time-based field is proposed as a request error. Legacy time-based reporting remains available to non-research clients for backward compatibility; the research driver must not send either time-based field.
  - Upstream issue [lightvector/KataGo#1197](https://github.com/lightvector/KataGo/issues/1197) concerns `firstReportDuringSearchAfter`: the maintainer explained that the timer could expire before root NN values were ready, and described the v1.16.5 mitigation of retrying with backoff until a real report exists ([response](https://github.com/lightvector/KataGo/issues/1197#issuecomment-4531989752)). This is not evidence that every recurring interval fails. The supplied archive already contains corresponding retry/backoff logic in `AsyncBot::internalSearchThreadLoop`. The visit-based sampling design is selected because experiment checkpoints should be based on actual visits, not elapsed time.
  - Proposed response envelope identifies the resolved model by its actual `internalName`, records requested and resolved perspective, adds `analysisPVLen` and the exact effective parameter snapshot, and preserves all existing ordinary response fields. Raw child values are proposed in the same resolved analysis perspective as current reported values, with units explicitly documented. Policy arrays are root-only and stage-labeled: ordinary head, optimistic head, post-blend distribution, and final effective root prior with transformations stated. Child NN values remain distinct from searched values and explicitly unavailable when absent.
  - Proposed implementation remains staged: parameter-query action/serializer first; typed diagnostics parsing/envelope; existing search facts; policy-head retention; child raw NN; LCB decomposition; visit-triggered reports; then separate docs/tests/build/audit checkpoints. The detailed contract and ordering are in `DIAGNOSTICS_V1_DESIGN.md`.
- Files: `DIAGNOSTICS_V1_DESIGN.md` (new design proposal); `DIAGNOSTICS_WORKLOG.md` (checkpoint ledger update). No C++ source or protocol documentation changed.
- Checks: `sha256sum /mnt/data/KataGo-KodBena.tar.xz` — PASS (matches Checkpoints 0–1 archive fingerprint); source inspection of `analysis.cpp`, `searchparams.cpp/.h`, `setup.cpp`, `asyncbot.cpp`, and `Analysis_Engine.md` — PASS; upstream issue #1197 maintainer response — VERIFIED; patch application check against a clean checkpoint-1 work-log base — PASS.
- Commit: no Git commit is created in this environment. Suggested local commit message: `docs: propose visit-based MCTS diagnostics protocol v1`.
- Open items: user ratification of the proposed action name/response, complete `SearchParams` serialization (especially human-SL profile representation), defaults for detail switches, perspective/unit conventions, and event-driven root-visit notification semantics. The exact implementation of event-driven notification must be designed so it does not fall back to a time-based sampling cadence.
- Next task: after ratification, implement `query_search_params` and the shared complete `SearchParams` JSON snapshot as one bounded protocol capability; stop after its patch, test instructions, and handoff.
