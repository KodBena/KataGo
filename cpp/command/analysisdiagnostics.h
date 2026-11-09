#ifndef ANALYSISDIAGNOSTICS_H_
#define ANALYSISDIAGNOSTICS_H_

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../external/nlohmann_json/json.hpp"
#include "../search/searchparams.h"
#include "../search/searchdiagnostics.h"

struct AnalysisDiagnosticsOptionsError {
  std::string field;
  std::string message;
};

// Parse the top-level "includeDiagnostics" value. A missing field is handled by the caller
// leaving the default-constructed options disabled. The explicit value false also disables it.
// A true value is intentionally not accepted: enabling diagnostics requires an object that
// identifies its schema version and requested level.
[[nodiscard]] inline std::optional<AnalysisDiagnosticsOptionsError>
parseAnalysisDiagnosticsOptions(
  const nlohmann::json& value,
  AnalysisDiagnosticsOptions& options
) {
  options = AnalysisDiagnosticsOptions();

  if(value.is_boolean() && !value.get<bool>())
    return std::nullopt;

  if(!value.is_object())
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics",
      "Must be false or an object with version and level fields"
    };

  const auto versionIt = value.find("version");
  if(versionIt == value.end())
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.version",
      "Required integer schema version; supported version is 1"
    };
  if(!versionIt->is_number_integer())
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.version",
      "Must be the integer 1"
    };
  if(*versionIt != 1)
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.version",
      "Unsupported diagnostics schema version; supported version is 1"
    };

  const auto levelIt = value.find("level");
  if(levelIt == value.end())
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.level",
      "Required string; must be \"root\" or \"rootMoves\""
    };
  if(!levelIt->is_string())
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.level",
      "Must be \"root\" or \"rootMoves\""
    };
  const std::string level = levelIt->get<std::string>();
  if(level == "root")
    options.level = AnalysisDiagnosticsOptions::Level::ROOT;
  else if(level == "rootMoves")
    options.level = AnalysisDiagnosticsOptions::Level::ROOT_MOVES;
  else
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.level",
      "Unknown level; must be \"root\" or \"rootMoves\""
    };

  // Level defaults are part of the request contract: "root" requests only root policy
  // heads by default, while "rootMoves" also requests the immediate-child details.
  options.includePolicyHeads = true;
  options.includeChildNNValues = options.level == AnalysisDiagnosticsOptions::Level::ROOT_MOVES;
  options.includeSelectionBreakdown = options.level == AnalysisDiagnosticsOptions::Level::ROOT_MOVES;

  for(auto it = value.begin(); it != value.end(); ++it) {
    if(it.key() != "version" && it.key() != "level" &&
       it.key() != "includePolicyHeads" && it.key() != "includeChildNNValues" &&
       it.key() != "includeSelectionBreakdown") {
      return AnalysisDiagnosticsOptionsError{
        "includeDiagnostics." + it.key(),
        "Unknown diagnostics option"
      };
    }
  }

  auto parseDetailSwitch = [&value](
    const char* key,
    bool& destination
  ) -> std::optional<AnalysisDiagnosticsOptionsError> {
    const auto it = value.find(key);
    if(it == value.end())
      return std::nullopt;
    if(!it->is_boolean())
      return AnalysisDiagnosticsOptionsError{
        std::string("includeDiagnostics.") + key,
        "Must be a boolean"
      };
    destination = it->get<bool>();
    return std::nullopt;
  };

  if(auto error = parseDetailSwitch("includePolicyHeads", options.includePolicyHeads))
    return error;
  if(auto error = parseDetailSwitch("includeChildNNValues", options.includeChildNNValues))
    return error;
  if(auto error = parseDetailSwitch("includeSelectionBreakdown", options.includeSelectionBreakdown))
    return error;

  if(options.level == AnalysisDiagnosticsOptions::Level::ROOT && options.includeChildNNValues)
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.includeChildNNValues",
      "Not available at level \"root\"; use level \"rootMoves\""
    };
  if(options.level == AnalysisDiagnosticsOptions::Level::ROOT && options.includeSelectionBreakdown)
    return AnalysisDiagnosticsOptionsError{
      "includeDiagnostics.includeSelectionBreakdown",
      "Not available at level \"root\"; use level \"rootMoves\""
    };

  options.enabled = true;
  return std::nullopt;
}


// Parse the top-level visit checkpoint list. Targets are positive signed 64-bit integers
// in strictly increasing order. An empty list is rejected because it requests no snapshots.
[[nodiscard]] inline std::optional<AnalysisDiagnosticsOptionsError>
parseReportAtVisits(
  const nlohmann::json& value,
  std::vector<int64_t>& targets
) {
  targets.clear();
  if(!value.is_array())
    return AnalysisDiagnosticsOptionsError{
      "reportAtVisits",
      "Must be a non-empty array of positive, strictly increasing 64-bit integers"
    };
  if(value.empty())
    return AnalysisDiagnosticsOptionsError{
      "reportAtVisits",
      "Must contain at least one positive visit target"
    };

  std::vector<int64_t> parsedTargets;
  parsedTargets.reserve(value.size());
  int64_t previous = 0;
  for(size_t i = 0; i < value.size(); i++) {
    const nlohmann::json& item = value[i];
    const std::string field = "reportAtVisits[" + std::to_string(i) + "]";
    if(!item.is_number_integer())
      return AnalysisDiagnosticsOptionsError{field, "Must be a positive 64-bit integer"};

    int64_t target;
    if(item.is_number_unsigned()) {
      const uint64_t unsignedTarget = item.get<uint64_t>();
      if(unsignedTarget > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        return AnalysisDiagnosticsOptionsError{field, "Must fit in a positive signed 64-bit integer"};
      target = static_cast<int64_t>(unsignedTarget);
    }
    else
      target = item.get<int64_t>();

    if(target <= 0)
      return AnalysisDiagnosticsOptionsError{field, "Must be a positive integer"};
    if(target <= previous)
      return AnalysisDiagnosticsOptionsError{field, "Targets must be strictly increasing"};

    parsedTargets.push_back(target);
    previous = target;
  }
  targets = std::move(parsedTargets);
  return std::nullopt;
}

// Per-request progress through a validated visit-target list. The AsyncBot callback worker is
// the sole writer during search; final rendering happens after that worker joins. Keeping target
// ownership and the consumed position together prevents duplicate target attribution.
class AnalysisVisitTargetProgress {
 public:
  void reset(std::vector<int64_t> targets) {
    targets_ = std::move(targets);
    nextIndex_ = 0;
  }

  bool empty() const { return targets_.empty(); }
  const std::vector<int64_t>& targets() const { return targets_; }

  std::vector<int64_t> consumeReached(int64_t actualRootVisits) {
    std::vector<int64_t> triggered;
    while(nextIndex_ < targets_.size() && targets_[nextIndex_] <= actualRootVisits) {
      triggered.push_back(targets_[nextIndex_]);
      nextIndex_++;
    }
    return triggered;
  }

  std::vector<int64_t> remaining() const {
    return std::vector<int64_t>(targets_.begin() + nextIndex_, targets_.end());
  }

 private:
  std::vector<int64_t> targets_;
  size_t nextIndex_ = 0;
};

// Build the visit checkpoint metadata attached to a partial or final diagnostics response.
// A partial response lists targets still pending; the final response names them unreached.
[[nodiscard]] inline nlohmann::json makeAnalysisVisitCheckpoint(
  const std::optional<int64_t>& actualRootVisits,
  const std::vector<int64_t>& triggeredTargets,
  const std::vector<int64_t>& remainingTargets,
  bool isFinal
) {
  nlohmann::json checkpoint;
  checkpoint["actualRootVisits"] = actualRootVisits.has_value() ?
    nlohmann::json(actualRootVisits.value()) : nlohmann::json(nullptr);
  checkpoint["triggeredTargets"] = triggeredTargets;
  checkpoint["overshoot"] = nlohmann::json::array();
  if(actualRootVisits.has_value()) {
    for(int64_t target : triggeredTargets) {
      checkpoint["overshoot"].push_back({
        {"target", target},
        {"visits", actualRootVisits.value() - target}
      });
    }
  }
  checkpoint[isFinal ? "unreachedTargets" : "pendingTargets"] = remainingTargets;
  return checkpoint;
}

// Build the metadata-only v1 diagnostics envelope. Search facts, policy arrays, and child
// evaluations are added by later checkpoints; keeping this small helper pure makes the initial
// response contract directly testable without starting a search.
[[nodiscard]] inline nlohmann::json makeAnalysisDiagnosticsEnvelope(
  const std::string& modelInternalName,
  Player perspective,
  Player rootPlayer,
  int analysisPVLen,
  const SearchParams& params
) {
  const char* requestedPerspective = perspective == C_EMPTY ? "sideToMove" :
    perspective == P_WHITE ? "white" : "black";
  const Player resolvedPlayer = perspective == C_EMPTY ? rootPlayer : perspective;
  const char* resolvedPlayerName = resolvedPlayer == P_WHITE ? "WHITE" : "BLACK";

  nlohmann::json diagnostics;
  diagnostics["schemaVersion"] = 1;
  diagnostics["model"]["internalName"] = modelInternalName;
  diagnostics["perspective"]["requested"] = requestedPerspective;
  diagnostics["perspective"]["resolvedPlayer"] = resolvedPlayerName;
  diagnostics["analysisPVLen"] = analysisPVLen;
  diagnostics["searchParams"] = params.allParametersToJson();
  return diagnostics;
}

#endif  // ANALYSISDIAGNOSTICS_H_
