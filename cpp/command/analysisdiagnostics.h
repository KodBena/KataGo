#ifndef ANALYSISDIAGNOSTICS_H_
#define ANALYSISDIAGNOSTICS_H_

#include <optional>
#include <string>

#include "../external/nlohmann_json/json.hpp"

// Typed request controls for the opt-in analysis diagnostics payload.
// This describes only the request contract; response serialization is added separately.
struct AnalysisDiagnosticsOptions {
  enum class Level {
    ROOT,
    ROOT_MOVES,
  };

  bool enabled = false;
  Level level = Level::ROOT_MOVES;
  bool includePolicyHeads = true;
  bool includeChildNNValues = true;
  bool includeSelectionBreakdown = true;
};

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

  options.enabled = true;
  return std::nullopt;
}

#endif  // ANALYSISDIAGNOSTICS_H_
