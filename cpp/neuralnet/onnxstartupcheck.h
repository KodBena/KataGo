#ifndef NEURALNET_ONNXSTARTUPCHECK_H_
#define NEURALNET_ONNXSTARTUPCHECK_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <optional>

namespace ONNXStartupCheck {

// Model versions before 9 do not define varTimeLeft or the short-term error heads.
// Keep those fields absent from the legacy shape rather than comparing placeholder
// values that are not predictions for that model version.
enum class ScoreHeadSchema {
  Legacy,
  Version9,
};

inline ScoreHeadSchema scoreHeadSchemaForModelVersion(int modelVersion) {
  return modelVersion >= 9 ? ScoreHeadSchema::Version9 : ScoreHeadSchema::Legacy;
}

struct Version9ScoreHeads {
  double varTimeLeft = 0.0;
  double shorttermWinlossError = 0.0;
  double shorttermScoreError = 0.0;
};

struct ScoreHeads {
  double whiteScoreMean = 0.0;
  double whiteScoreMeanSq = 0.0;
  double whiteLead = 0.0;
  std::optional<Version9ScoreHeads> version9;
};

// Errors are normalized independently per field. The floors are in the field's own
// units: points, points-squared, turns, or probability. This keeps unlike score-head
// denominations separate while allowing comparisons near zero. The average limit is
// deliberately lenient for low-precision providers; the maximum prevents one bad
// evaluation from disappearing in a batch average.
struct HeadError {
  static constexpr double MAX_AVERAGE_NORMALIZED_ERROR = 0.10;
  static constexpr double MAX_SINGLE_NORMALIZED_ERROR = 0.25;

  double sumNormalizedAbsoluteError = 0.0;
  double maxNormalizedAbsoluteError = 0.0;

  void add(double reference, double actual, double scaleFloor) {
    const double denominator = std::max(scaleFloor, std::fabs(reference));
    const double error = std::fabs(actual - reference) / denominator;
    sumNormalizedAbsoluteError += error;
    maxNormalizedAbsoluteError = std::max(maxNormalizedAbsoluteError, error);
  }

  double average(int numEvals) const {
    return numEvals > 0 ? sumNormalizedAbsoluteError / numEvals : 0.0;
  }

  bool passed(int numEvals) const {
    return numEvals > 0 &&
      average(numEvals) <= MAX_AVERAGE_NORMALIZED_ERROR &&
      maxNormalizedAbsoluteError <= MAX_SINGLE_NORMALIZED_ERROR;
  }
};

struct Version9ScoreHeadErrors {
  HeadError varTimeLeft;
  HeadError shorttermWinlossError;
  HeadError shorttermScoreError;
};

struct ScoreHeadErrors {
  static constexpr double SCORE_POINTS_SCALE_FLOOR = 1.0;
  static constexpr double SCORE_SQUARED_POINTS_SCALE_FLOOR = 1.0;
  static constexpr double VAR_TIME_LEFT_TURNS_SCALE_FLOOR = 1.0;
  static constexpr double SHORTTERM_WINLOSS_VALUE_SCALE_FLOOR = 0.05;
  static constexpr double SHORTTERM_SCORE_POINTS_SCALE_FLOOR = 1.0;

  int numEvals = 0;
  HeadError whiteScoreMean;
  HeadError whiteScoreMeanSq;
  HeadError whiteLead;
  std::optional<Version9ScoreHeadErrors> version9;

  explicit ScoreHeadErrors(ScoreHeadSchema schema) {
    if(schema == ScoreHeadSchema::Version9)
      version9.emplace();
  }

  void add(const ScoreHeads& reference, const ScoreHeads& actual) {
    assert(reference.version9.has_value() == version9.has_value());
    assert(actual.version9.has_value() == version9.has_value());
    numEvals++;

    whiteScoreMean.add(reference.whiteScoreMean, actual.whiteScoreMean, SCORE_POINTS_SCALE_FLOOR);
    whiteScoreMeanSq.add(reference.whiteScoreMeanSq, actual.whiteScoreMeanSq, SCORE_SQUARED_POINTS_SCALE_FLOOR);
    whiteLead.add(reference.whiteLead, actual.whiteLead, SCORE_POINTS_SCALE_FLOOR);

    if(version9.has_value()) {
      version9->varTimeLeft.add(
        reference.version9->varTimeLeft, actual.version9->varTimeLeft, VAR_TIME_LEFT_TURNS_SCALE_FLOOR);
      version9->shorttermWinlossError.add(
        reference.version9->shorttermWinlossError, actual.version9->shorttermWinlossError, SHORTTERM_WINLOSS_VALUE_SCALE_FLOOR);
      version9->shorttermScoreError.add(
        reference.version9->shorttermScoreError, actual.version9->shorttermScoreError, SHORTTERM_SCORE_POINTS_SCALE_FLOOR);
    }
  }

  bool passed() const {
    return whiteScoreMean.passed(numEvals) &&
      whiteScoreMeanSq.passed(numEvals) &&
      whiteLead.passed(numEvals) &&
      (!version9.has_value() ||
       (version9->varTimeLeft.passed(numEvals) &&
        version9->shorttermWinlossError.passed(numEvals) &&
        version9->shorttermScoreError.passed(numEvals)));
  }
};

}  // namespace ONNXStartupCheck

#endif  // NEURALNET_ONNXSTARTUPCHECK_H_
