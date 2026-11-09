#ifndef SEARCH_SEARCHDIAGNOSTICS_H_
#define SEARCH_SEARCHDIAGNOSTICS_H_

// Reporting-only controls for the bounded, root-scoped analysis diagnostics payload.
// These values deliberately live beside Search rather than in the command parser so the
// search serializer consumes the same typed contract without depending on command code.
struct AnalysisDiagnosticsOptions {
  enum class Level {
    ROOT,
    ROOT_MOVES,
  };

  bool enabled = false;
  Level level = Level::ROOT_MOVES;
  bool includePolicyHeads = true;
  // Root-move detail is opt-in at level "root" and on by default at "rootMoves".
  bool includeChildNNValues = false;
  bool includeSelectionBreakdown = false;
};

#endif  // SEARCH_SEARCHDIAGNOSTICS_H_
