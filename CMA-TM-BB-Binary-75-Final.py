# CMA-TM Binary algorithm for belief-sensitive syllogistic reasoning.
# Updated version of CMA-TM-BB-Binary-75-Final.py:
#   Step 3 (uninformative): run threshold 0.65; the fallback prediction is the
#     participant's final training response.
#   Steps 4-5 (logic/belief bias): acceptance rates compared across groups of
#     problem types (valid vs invalid; believable vs unbelievable).
#   Step 10: other problem types count as evidence through their dominant
#     pattern; the majority response is used only for comparable types.
# Either input file works: Trippas2018-Normalised-Ratings-training-test-3.csv
# or Trippas2018-training-test-5-3.csv.

"""Predict missing belief-bias responses from one semicolon-delimited CSV file.

The steps follow the accompanying flowchart
(CMA-TM-BB-Binary-75-Flow-Chart-updated.txt). Training-derived values are
collected once per participant and reused for every missing response.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


# Step 3: minimum share of training covered by the longest identical-response run.
UNINFORMATIVE_RUN_MIN = 0.65
# Steps 4-5: acceptance-rate bounds for overt logic or belief bias.
OVERT_BIAS_ACCEPT_MIN = 0.80
OVERT_BIAS_REJECT_MAX = 0.20
# Step 6: acceptance-rate bounds for a type's dominant pattern.
ACCEPTANCE_DOMINANCE_MIN = 0.65
REJECTION_DOMINANCE_MAX = 0.35
# Step 6: majority response of a comparable type.
MAJORITY_ACCEPT_MIN = 0.50

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_INPUT_FILE = SCRIPT_DIRECTORY / "Trippas2018-training-test-5-3.csv"
DEFAULT_OUTPUT_FILE = SCRIPT_DIRECTORY / "Predictions-binary-75.csv"
REQUIRED_COLUMNS = {
    "id",
    "sequence",
    "response",
    "experiment_id",
    "enc_task",
    "enc_resp",
    "is_believable",
    "is_valid",
}

# Step 11: atmosphere mapping from sorted premise quantifiers to conclusion mood.
GENERAL_ATMOSPHERE_MAP = {
    "AA": "A",
    "EE": "E",
    "II": "I",
    "OO": "O",
    "AI": "I",
    "AE": "E",
    "AO": "O",
    "EI": "O",
    "EO": "O",
    "IO": "O",
}

# Step 2: (is_believable, is_valid) -> problem type.
TYPE_BY_FLAGS = {
    (True, False): 1,
    (True, True): 2,
    (False, True): 3,
    (False, False): 4,
}


class ReasoningLevel(str, Enum):
    """Permitted credulity and scepticism states."""

    HIGH = "high"
    LOW = "low"
    AMBIGUOUS = "ambiguous"
    NONCONFORMING = "nonconforming"


# Step 7: (problem type, dominant pattern) -> (credulity, scepticism).
REASONING_PATTERN_MAP = {
    (1, "acceptance"): (ReasoningLevel.HIGH, ReasoningLevel.LOW),
    (1, "comparable"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.AMBIGUOUS,
    ),
    (1, "rejection"): (ReasoningLevel.LOW, ReasoningLevel.HIGH),
    (2, "acceptance"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.AMBIGUOUS,
    ),
    (2, "comparable"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.NONCONFORMING,
    ),
    (2, "rejection"): (
        ReasoningLevel.LOW,
        ReasoningLevel.NONCONFORMING,
    ),
    (3, "acceptance"): (ReasoningLevel.LOW, ReasoningLevel.HIGH),
    (3, "comparable"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.AMBIGUOUS,
    ),
    (3, "rejection"): (ReasoningLevel.HIGH, ReasoningLevel.LOW),
    (4, "acceptance"): (
        ReasoningLevel.LOW,
        ReasoningLevel.NONCONFORMING,
    ),
    (4, "comparable"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.NONCONFORMING,
    ),
    (4, "rejection"): (
        ReasoningLevel.AMBIGUOUS,
        ReasoningLevel.AMBIGUOUS,
    ),
}


class Strategy(str, Enum):
    """Participant-level prediction strategy, in the order checked (Steps 3-5)."""

    UNINFORMATIVE = "uninformative"
    LOGIC_BIAS = "logic_bias"
    BELIEF_BIAS = "belief_bias"
    TYPE_SPECIFIC = "type_specific"


class ResponseMajority(str, Enum):
    """Majority response for one problem type (Step 6)."""

    ACCEPTED = "accepted"
    REJECTED = "rejected"
    NOT_OBSERVED = "not_observed"


@dataclass(frozen=True)
class TypeStatistics:
    acceptance_rate: float
    dominant_response: str


@dataclass(frozen=True)
class ReasoningPattern:
    credulity: ReasoningLevel
    skepticism: ReasoningLevel


@dataclass(frozen=True)
class RunSummary:
    ratio: float
    fallback_prediction: bool | None


@dataclass(frozen=True)
class ParticipantTrainingResults:
    strategy: Strategy
    run: RunSummary
    type_statistics: dict[int, TypeStatistics] = field(default_factory=dict)
    reasoning_patterns: dict[int, ReasoningPattern] = field(default_factory=dict)

    def majority_response(self, problem_type: int) -> ResponseMajority:
        """Step 6b: accepted if the type's acceptance rate is at least 0.5.

        Used in Step 10 only for the test problem's own comparable type.
        """

        statistics = self.type_statistics.get(problem_type)
        if statistics is None:
            return ResponseMajority.NOT_OBSERVED
        if statistics.acceptance_rate >= MAJORITY_ACCEPT_MIN:
            return ResponseMajority.ACCEPTED
        return ResponseMajority.REJECTED


def to_bool(value: Any) -> bool:
    """Convert a response value to bool ("true", any case, is True)."""

    return str(value).strip().lower() == "true"


def extract_qualifiers(
    encoded_task: Any, encoded_response: Any
) -> tuple[str, str]:
    """Return the sorted premise key and the offered conclusion's quantifier."""

    premise_key = "".join(sorted(str(encoded_task)[:2]))
    response_qualifier = str(encoded_response)[0]
    return premise_key, response_qualifier


def load_data(csv_file: str | Path) -> pd.DataFrame:
    """Steps 1-2: load the CSV, check its columns and assign problem types."""

    data = pd.read_csv(csv_file, delimiter=";")
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Input CSV is missing required columns: {missing}")

    for column in ("is_believable", "is_valid"):
        data[column] = (
            data[column].astype(str).str.strip().str.lower().eq("true")
        )

    data["type"] = [
        TYPE_BY_FLAGS[(believable, valid)]
        for believable, valid in zip(
            data["is_believable"], data["is_valid"], strict=True
        )
    ]
    return data


def compute_type_statistics(
    training_data: pd.DataFrame,
) -> dict[int, TypeStatistics]:
    """Step 6: acceptance rate and dominant pattern for each observed type."""

    statistics: dict[int, TypeStatistics] = {}
    accepted = training_data["response"].map(to_bool)

    for problem_type, type_data in training_data.assign(
        _accepted=accepted
    ).groupby("type"):
        acceptance_rate = float(type_data["_accepted"].mean())
        if acceptance_rate >= ACCEPTANCE_DOMINANCE_MIN:
            dominant = "acceptance"
        elif acceptance_rate <= REJECTION_DOMINANCE_MAX:
            dominant = "rejection"
        else:
            dominant = "comparable"

        statistics[int(problem_type)] = TypeStatistics(
            acceptance_rate=acceptance_rate,
            dominant_response=dominant,
        )

    return statistics


def build_reasoning_patterns(
    statistics: dict[int, TypeStatistics],
) -> dict[int, ReasoningPattern]:
    """Step 7: credulity and scepticism levels for each observed type."""

    return {
        problem_type: ReasoningPattern(
            *REASONING_PATTERN_MAP[(problem_type, stat.dominant_response)]
        )
        for problem_type, stat in statistics.items()
    }


def summarize_longest_run(training_data: pd.DataFrame) -> RunSummary:
    """Step 3: longest run of identical training responses, as a share of training.

    The fallback prediction is the participant's final training response.
    """
    responses = training_data["response"].map(to_bool).tolist()
    if not responses:
        return RunSummary(0.0, None)

    best_length, start = 0, 0
    for index in range(1, len(responses) + 1):
        if index == len(responses) or responses[index] != responses[start]:
            best_length = max(best_length, index - start)
            start = index

    return RunSummary(best_length / len(responses), responses[-1])


def analyze_participant_training(
    training_data: pd.DataFrame,
) -> ParticipantTrainingResults:
    """Steps 3-7: select a strategy; compute type-specific results only if needed."""

    run = summarize_longest_run(training_data)
    training_types = frozenset(int(value) for value in training_data["type"])

    # Step 3, uninformative: all four types occur in training, and one run of
    # identical responses covers at least UNINFORMATIVE_RUN_MIN of it.
    if training_types == frozenset({1, 2, 3, 4}) and run.ratio >= UNINFORMATIVE_RUN_MIN:
        return ParticipantTrainingResults(
            strategy=Strategy.UNINFORMATIVE,
            run=run,
        )

    accepted = training_data["response"].map(to_bool)

    def group_acceptance(types: list[int]) -> float | None:
        """Acceptance rate over the given problem types; None if none observed."""
        in_group = training_data["type"].isin(types)
        return float(accepted[in_group].mean()) if in_group.any() else None

    valid = group_acceptance([2, 3])
    invalid = group_acceptance([1, 4])
    believable = group_acceptance([1, 2])
    unbelievable = group_acceptance([3, 4])

    # Step 4, logic bias: valid problems mostly accepted AND invalid mostly rejected.
    if (
        valid is not None and invalid is not None
        and valid >= OVERT_BIAS_ACCEPT_MIN and invalid <= OVERT_BIAS_REJECT_MAX
    ):
        return ParticipantTrainingResults(strategy=Strategy.LOGIC_BIAS, run=run)

    # Step 5, belief bias: believable problems mostly accepted AND unbelievable
    # mostly rejected.
    if (
        believable is not None and unbelievable is not None
        and believable >= OVERT_BIAS_ACCEPT_MIN
        and unbelievable <= OVERT_BIAS_REJECT_MAX
    ):
        return ParticipantTrainingResults(strategy=Strategy.BELIEF_BIAS, run=run)

    # Steps 6-7: type-specific analysis.
    statistics = compute_type_statistics(training_data)

    return ParticipantTrainingResults(
        strategy=Strategy.TYPE_SPECIFIC,
        run=run,
        type_statistics=statistics,
        reasoning_patterns=build_reasoning_patterns(statistics),
    )


def atmosphere_prediction(row: Mapping[str, Any]) -> bool:
    """Step 11: TRUE if the offered conclusion's quantifier matches the atmosphere."""

    key, response_qualifier = extract_qualifiers(
        row["enc_task"], row["enc_resp"]
    )
    return GENERAL_ATMOSPHERE_MAP[key] == response_qualifier


def predict_type_specific(
    row: Mapping[str, Any], training_results: ParticipantTrainingResults
) -> bool:
    """Steps 9-10: predict a test problem for a TYPE-SPECIFIC participant."""

    problem_type = int(row["type"])
    pattern = training_results.reasoning_patterns.get(problem_type)
    majority = training_results.majority_response

    # Step 9: route by the participant's credulity and scepticism levels for the
    # test problem's type.
    if pattern is None:
        return atmosphere_prediction(row)
    if pattern.credulity is ReasoningLevel.HIGH:
        return bool(row["is_believable"])
    if pattern.skepticism is ReasoningLevel.HIGH:
        return bool(row["is_valid"])
    if pattern.skepticism is ReasoningLevel.NONCONFORMING:
        return atmosphere_prediction(row)

    # Step 10: credulity and scepticism are both ambiguous.
    # Other types count as evidence only through their dominant pattern;
    # the majority response is used only for the test problem's own
    # (comparable) type in 10A and 10C.
    believability = bool(row["is_believable"])
    validity = bool(row["is_valid"])
    statistics = training_results.type_statistics

    def observed(t: int) -> bool:
        return t in statistics

    def acceptance_dominant(t: int) -> bool:
        return observed(t) and statistics[t].dominant_response == "acceptance"

    def rejection_dominant(t: int) -> bool:
        return observed(t) and statistics[t].dominant_response == "rejection"

    if problem_type == 1:
        # 10A: Type 1 test problem (believable and invalid).
        if not (observed(2) or observed(4)):
            return atmosphere_prediction(row)
        if not (rejection_dominant(4) or acceptance_dominant(2)):
            return atmosphere_prediction(row)
        if majority(1) is ResponseMajority.ACCEPTED:
            return believability
        return validity

    if problem_type == 2:
        # 10B: Type 2 test problem (believable and valid).
        if not (observed(1) or observed(3)):
            return atmosphere_prediction(row)
        if acceptance_dominant(3) or rejection_dominant(1):
            return validity
        return believability

    if problem_type == 3:
        # 10C: Type 3 test problem (unbelievable and valid).
        if not (observed(2) or observed(4)):
            return atmosphere_prediction(row)
        if not (acceptance_dominant(2) or rejection_dominant(4)):
            return atmosphere_prediction(row)
        if majority(3) is ResponseMajority.ACCEPTED:
            return validity
        return believability

    # 10D: Type 4 test problem (unbelievable and invalid).
    if not (observed(1) or observed(3)):
        return atmosphere_prediction(row)
    if acceptance_dominant(1) or rejection_dominant(3):
        return believability
    return validity


def predict_row(
    row: Mapping[str, Any], training_results: ParticipantTrainingResults
) -> bool:
    """Step 8: predict one test problem using the selected strategy."""

    if training_results.strategy is Strategy.UNINFORMATIVE:
        if training_results.run.fallback_prediction is None:
            raise ValueError(
                "Uninformative strategy has no fallback prediction"
            )
        return training_results.run.fallback_prediction
    if training_results.strategy is Strategy.LOGIC_BIAS:
        return bool(row["is_valid"])
    if training_results.strategy is Strategy.BELIEF_BIAS:
        return bool(row["is_believable"])
    return predict_type_specific(row, training_results)


def predict_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, Counter]:
    """Predict all missing responses; also count the strategies selected."""

    predictions: list[dict[str, Any]] = []
    strategy_counts: Counter = Counter()

    for participant_id, participant_data in data.groupby("id"):
        training_data = participant_data[participant_data["response"].notna()]
        test_data = participant_data[participant_data["response"].isna()]
        training_results = analyze_participant_training(training_data)
        strategy_counts[training_results.strategy.value] += 1

        for row in test_data.itertuples(index=False):
            prediction = predict_row(row._asdict(), training_results)
            predictions.append(
                {
                    "id": participant_id,
                    "sequence": row.sequence,
                    "experiment_id": row.experiment_id,
                    "predicted_responses": prediction,
                }
            )

    predictions_frame = pd.DataFrame(
        predictions,
        columns=["id", "sequence", "experiment_id", "predicted_responses"],
    )
    return predictions_frame, strategy_counts


def run(
    input_csv: str | Path,
    output_csv: str | Path = DEFAULT_OUTPUT_FILE,
) -> int:
    """Load one CSV, generate predictions, save them, and report strategy counts."""

    data = load_data(input_csv)
    predictions, strategy_counts = predict_dataset(data)
    predictions.to_csv(output_csv, sep=";", index=False)

    print("Participants per strategy:")
    for strategy in Strategy:
        print(f"    {strategy.value:14} {strategy_counts.get(strategy.value, 0)}")

    return len(predictions)


def main() -> None:
    """Run with the single CSV beside this script; write output beside it."""

    prediction_count = run(DEFAULT_INPUT_FILE, DEFAULT_OUTPUT_FILE)
    print(
        f"Finished: {prediction_count} predictions saved to "
        f"{DEFAULT_OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
