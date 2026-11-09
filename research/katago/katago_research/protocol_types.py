"""Generated from protocol/analysis-response-v1.schema.json; do not edit by hand."""
from __future__ import annotations

from typing import Any, Literal, NotRequired, Required, TypedDict

class AnalysisModel(TypedDict, total=False):
    internalName: Required[str]

class AnalysisPerspective(TypedDict, total=False):
    requested: Required[Literal["sideToMove", "white", "black"]]
    resolvedPlayer: Required[Literal["WHITE", "BLACK"]]

SearchParameters = dict[str, Any]

PolicyVector = list[int | float | None]

class OptimisticHeadAvailable(TypedDict, total=False):
    status: Required[Literal["available"]]
    distribution: Required[PolicyVector]

class OptimisticHeadUnavailable(TypedDict, total=False):
    status: Required[Literal["unavailable"]]
    reason: Required[str]
    distribution: Required[None]

OptimisticHead = (OptimisticHeadAvailable) | (OptimisticHeadUnavailable)

PolicyTransformMetadata = dict[str, Any]

class PolicyDiagnosticsAvailable(TypedDict, total=False):
    status: Required[Literal["available"]]
    arrayOrder: Required[Literal["rowMajorBoardPointsThenPass"]]
    boardWidth: Required[int]
    boardHeight: Required[int]
    passIndex: Required[int]
    illegalOrOutOfBoard: NotRequired[Literal["null"]]
    ordinaryHead: Required[(PolicyVector) | (None)]
    optimisticHead: Required[OptimisticHead]
    afterOptimismBlend: Required[PolicyVector]
    effectiveRootPrior: Required[PolicyVector]
    optimism: Required[dict[str, Any]]
    effectiveRootPriorProcessing: Required[PolicyTransformMetadata]

class PolicyDiagnosticsUnavailable(TypedDict, total=False):
    status: Required[Literal["unavailable"]]
    reason: Required[str]

PolicyDiagnostics = (PolicyDiagnosticsAvailable) | (PolicyDiagnosticsUnavailable)

class ChildNNAvailable(TypedDict, total=False):
    available: Required[Literal[True]]
    perspective: Required[Literal["WHITE", "BLACK"]]
    winProbability: Required[int | float]
    lossProbability: Required[int | float]
    noResultProbability: Required[int | float]
    scoreMeanPoints: Required[int | float]
    scoreStdevPoints: Required[int | float]
    leadPoints: Required[int | float]
    shorttermWinlossErrorInWinrate: Required[int | float | None]
    shorttermScoreErrorPoints: Required[int | float | None]
    timeLeftTurns: Required[int | float | None]

class ChildNNUnavailable(TypedDict, total=False):
    available: Required[Literal[False]]
    reason: Required[str]

ChildNN = (ChildNNAvailable) | (ChildNNUnavailable)

class SelectionDiagnostics(TypedDict, total=False):
    preLcb: Required[int | float]
    postLcb: Required[int | float]
    playSelectionValue: Required[int | float]
    lcbCandidateEligible: Required[bool]
    lcbAdjustmentApplied: Required[bool]
    utilityLcb: Required[int | float]
    lcbRadius: Required[int | float]

class MoveDetail(TypedDict, total=False):
    move: Required[str]
    childNN: Required[ChildNN]
    selection: Required[SelectionDiagnostics]

class VisitOvershoot(TypedDict, total=False):
    target: Required[int]
    visits: Required[int]

class VisitCheckpointPartial(TypedDict, total=False):
    actualRootVisits: Required[int]
    triggeredTargets: Required[list[int]]
    overshoot: Required[list[VisitOvershoot]]
    pendingTargets: Required[list[int]]

class VisitCheckpointFinal(TypedDict, total=False):
    actualRootVisits: Required[int]
    triggeredTargets: Required[list[int]]
    overshoot: Required[list[VisitOvershoot]]
    unreachedTargets: Required[list[int]]

class VisitCheckpointNoResults(TypedDict, total=False):
    actualRootVisits: Required[None]
    triggeredTargets: Required[list[int]]
    overshoot: Required[list[VisitOvershoot]]
    unreachedTargets: Required[list[int]]

VisitCheckpoint = (VisitCheckpointPartial) | (VisitCheckpointFinal) | (VisitCheckpointNoResults)

class AnalysisMoveInfo(TypedDict, total=False):
    move: Required[str]
    visits: Required[int]
    edgeVisits: Required[int]
    order: Required[int]
    playSelectionValue: Required[int | float]

class AnalysisRootInfo(TypedDict, total=False):
    visits: Required[int]

class AnalysisDiagnostics(TypedDict, total=False):
    schemaVersion: Required[Literal[1]]
    model: Required[AnalysisModel]
    perspective: Required[AnalysisPerspective]
    analysisPVLen: Required[int]
    searchParams: Required[SearchParameters]
    policy: NotRequired[PolicyDiagnostics]
    moveDetails: NotRequired[list[MoveDetail]]
    visitCheckpoint: NotRequired[VisitCheckpoint]

class AnalysisResult(TypedDict, total=False):
    id: Required[str]
    turnNumber: Required[int]
    isDuringSearch: Required[bool]
    moveInfos: Required[list[AnalysisMoveInfo]]
    rootInfo: Required[AnalysisRootInfo]
    diagnostics: Required[AnalysisResultDiagnostics]

class NoResults(TypedDict, total=False):
    id: Required[str]
    turnNumber: Required[int]
    isDuringSearch: Required[Literal[False]]
    noResults: Required[Literal[True]]
    diagnostics: Required[NoResultsDiagnostics]

class AnalysisError(TypedDict, total=False):
    error: Required[str]
    field: NotRequired[str]
    id: NotRequired[str]

class AnalysisWarning(TypedDict, total=False):
    warning: Required[str]
    field: NotRequired[str]
    id: NotRequired[str]

class AnalysisResultDiagnostics(AnalysisDiagnostics, total=False):
    moveDetails: Required[list[MoveDetail]]
    policy: Required[PolicyDiagnostics]
    visitCheckpoint: Required[VisitCheckpoint]

class NoResultsDiagnostics(AnalysisDiagnostics, total=False):
    visitCheckpoint: Required[VisitCheckpoint]

AnalysisResponse = AnalysisResult | NoResults | AnalysisError | AnalysisWarning
