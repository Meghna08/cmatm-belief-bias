"""CMA-TM-BB-PC: predict binary responses and Pearson-weighted ratings.

The binary stage is imported from the CMA-TM Binary algorithm file named in
BINARY_ALGORITHM_FILE, so changes to the binary algorithm apply here without
editing this script.

The rating stage (collaborative filtering):
  1. Pearson correlation between every pair of participants, computed from
     their training ratings, pairing every rating of one participant with
     every rating of the other within each shared problem type.
  2. Only positively correlated participants are kept as neighbours.
  3. For each participant and each binary response (accept / reject), the
     predicted rating is the weighted mean of the participant's own mean
     training rating for that response (weight 1) and each neighbour's mean
     training rating for that response (weight = their correlation).
  4. The weighted mean is turned into an integer rating: the adjacent integer
     that occurs more often among the participant's own training ratings for
     that response; a frequency tie returns the midpoint rounded half up.

NOTE: Code uses the ``rating_new`` or normaised ratings as described in
README-Ratings-Input.md.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
BINARY_ALGORITHM_FILE = SCRIPT_DIRECTORY / "CMA-TM-BB-Binary-75-Final.py"
DEFAULT_INPUT_FILE = (
    SCRIPT_DIRECTORY / "Trippas2018-Normalised-Ratings-training-test-3.csv"
)
DEFAULT_OUTPUT_FILE = SCRIPT_DIRECTORY / "Predictions-PC.csv"
RATING_COLUMN = "rating_new"
RATING_EPSILON = 1e-6
# Own mean rating used when the participant has no training rows for a response.
FALLBACK_REJECT_RATING = 3.0
FALLBACK_ACCEPT_RATING = 5.0
# Minimum number of rating pairs for a correlation to be used.
MIN_RATING_PAIRS = 2


def load_binary_algorithm(path: str | Path) -> ModuleType:
    """Import the binary algorithm from its file (the name may contain hyphens)."""

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Binary algorithm file not found: {path}")
    module_name = "cmatm_bb_binary"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module  # needed by the dataclasses in the module
    spec.loader.exec_module(module)
    return module


binary = load_binary_algorithm(BINARY_ALGORITHM_FILE)


def load_data(csv_file: str | Path) -> pd.DataFrame:
    """Load the CSV with the binary algorithm's loader and check the ratings."""

    data = binary.load_data(csv_file)
    if RATING_COLUMN not in data.columns:
        raise ValueError(f"Input CSV is missing required column: {RATING_COLUMN}")
    return data


def positive_pearson_matrix(
    participant_ids: pd.Index, training_data: pd.DataFrame
) -> np.ndarray:
    """Pearson correlations between participants; non-positive values set to 0.

    Within each problem type, every training rating of participant A is paired
    with every training rating of participant B. Pairs from all shared types
    enter one correlation, computed from per-type counts, sums and sums of
    squares instead of listing the pairs explicitly.
    """

    participant_count = len(participant_ids)
    counts = np.zeros((participant_count, 4))
    rating_sums = np.zeros((participant_count, 4))
    squared_sums = np.zeros((participant_count, 4))
    position = {participant_id: i for i, participant_id in enumerate(participant_ids)}

    per_type = training_data.groupby(["id", "type"])[RATING_COLUMN].agg(
        count="count",
        rating_sum="sum",
        squared_sum=lambda values: float(np.square(values).sum()),
    )
    for (participant_id, problem_type), values in per_type.iterrows():
        row, column = position[participant_id], int(problem_type) - 1
        counts[row, column] = values["count"]
        rating_sums[row, column] = values["rating_sum"]
        squared_sums[row, column] = values["squared_sum"]

    # Sums over all rating pairs (X: participant A's rating, Y: participant B's).
    pair_counts = counts @ counts.T                # N
    x_sums = rating_sums @ counts.T                # sum X
    y_sums = x_sums.T                              # sum Y
    xy_sums = rating_sums @ rating_sums.T          # sum XY
    x_squared_sums = squared_sums @ counts.T       # sum X^2
    y_squared_sums = x_squared_sums.T              # sum Y^2

    covariance = pair_counts * xy_sums - x_sums * y_sums
    x_variance = pair_counts * x_squared_sums - np.square(x_sums)
    y_variance = pair_counts * y_squared_sums - np.square(y_sums)
    denominator = np.sqrt(np.maximum(x_variance, 0.0) * np.maximum(y_variance, 0.0))

    with np.errstate(divide="ignore", invalid="ignore"):
        correlations = covariance / denominator
    usable = (
        (pair_counts >= MIN_RATING_PAIRS)
        & np.isfinite(correlations)
        & (correlations > 0.0)
    )
    positive = np.where(usable, correlations, 0.0)
    np.fill_diagonal(positive, 0.0)
    return positive


def to_integer_rating(weighted_mean: float, own_rating_counts: pd.Series) -> str:
    """Turn a weighted mean into an integer rating.

    Choose the adjacent integer that occurs more often among the participant's
    own training ratings for the response; a frequency tie returns the midpoint
    rounded half up.
    """

    if abs(weighted_mean - round(weighted_mean)) < RATING_EPSILON:
        return str(int(round(weighted_mean)))

    lower_bound = math.floor(weighted_mean)
    upper_bound = math.ceil(weighted_mean)
    lower_frequency = int(own_rating_counts.get(lower_bound, 0))
    upper_frequency = int(own_rating_counts.get(upper_bound, 0))

    if lower_frequency > upper_frequency:
        chosen_rating = lower_bound
    elif upper_frequency > lower_frequency:
        chosen_rating = upper_bound
    else:
        chosen_rating = math.floor((lower_bound + upper_bound) / 2 + 0.5)
    return str(chosen_rating)


def build_collaborative_ratings(data: pd.DataFrame) -> dict[Any, dict[bool, str]]:
    """Predicted rating for each participant and each binary response."""

    training_data = data[data["response"].notna()].copy()
    if training_data[RATING_COLUMN].isna().any():
        raise ValueError(f"Training rows must have non-missing {RATING_COLUMN} values")

    training_data["_accepted"] = training_data["response"].map(binary.to_bool)
    participant_ids = pd.Index(sorted(training_data["id"].unique()))
    position = {participant_id: i for i, participant_id in enumerate(participant_ids)}
    correlations = positive_pearson_matrix(participant_ids, training_data)

    # Mean training rating per participant for rejected (column 0) and
    # accepted (column 1) problems; `available` marks which means exist.
    means = np.zeros((len(participant_ids), 2))
    available = np.zeros((len(participant_ids), 2))
    for (participant_id, accepted), mean_rating in (
        training_data.groupby(["id", "_accepted"])[RATING_COLUMN].mean().items()
    ):
        row, column = position[participant_id], int(bool(accepted))
        means[row, column] = mean_rating
        available[row, column] = 1.0

    own_rating_counts = {
        (participant_id, bool(accepted)): rows[RATING_COLUMN].value_counts()
        for (participant_id, accepted), rows in training_data.groupby(
            ["id", "_accepted"], sort=False
        )
    }

    # Weighted mean: own mean (weight 1) plus neighbours' means (weight r).
    own_values = np.where(
        available > 0.0, means, np.array([FALLBACK_REJECT_RATING, FALLBACK_ACCEPT_RATING])
    )
    weighted_means = (own_values + correlations @ means) / (1.0 + correlations @ available)

    ratings: dict[Any, dict[bool, str]] = {}
    for participant_id in participant_ids:
        row = position[participant_id]
        ratings[participant_id] = {
            accepted: to_integer_rating(
                float(weighted_means[row, int(accepted)]),
                own_rating_counts.get((participant_id, accepted), pd.Series(dtype="int64")),
            )
            for accepted in (False, True)
        }
    return ratings


def predict_dataset(
    data: pd.DataFrame, include_ids: set[Any] | None = None
) -> pd.DataFrame:
    """Predict missing binary responses and their Pearson-weighted ratings."""

    predictions: list[dict[str, Any]] = []
    collaborative_ratings = build_collaborative_ratings(data)

    for participant_id, participant_data in data.groupby("id"):
        if include_ids is not None and participant_id not in include_ids:
            continue
        training_data = participant_data[participant_data["response"].notna()]
        test_data = participant_data[participant_data["response"].isna()]
        if test_data.empty:
            continue

        training_results = binary.analyze_participant_training(training_data)
        ratings_by_response = collaborative_ratings[participant_id]

        for row in test_data.itertuples(index=False):
            prediction = binary.predict_row(row._asdict(), training_results)
            predictions.append(
                {
                    "id": participant_id,
                    "sequence": row.sequence,
                    "experiment_id": row.experiment_id,
                    "believability": row.is_believable,
                    "validity": row.is_valid,
                    "predicted_responses": prediction,
                    "predicted_ratings": ratings_by_response[prediction],
                }
            )

    return pd.DataFrame(
        predictions,
        columns=[
            "id",
            "sequence",
            "experiment_id",
            "believability",
            "validity",
            "predicted_responses",
            "predicted_ratings",
        ],
    )


def run(
    input_csv: str | Path,
    output_csv: str | Path = DEFAULT_OUTPUT_FILE,
    include_ids: set[Any] | None = None,
) -> int:
    """Load one CSV, generate predictions, and save the result."""

    data = load_data(input_csv)
    predictions = predict_dataset(data, include_ids)
    predictions.to_csv(output_csv, sep=";", index=False)
    return len(predictions)


def main() -> None:
    """Run with the CSV beside this script; write output beside it."""

    print(f"Binary algorithm: {BINARY_ALGORITHM_FILE.name}")
    prediction_count = run(DEFAULT_INPUT_FILE, DEFAULT_OUTPUT_FILE)
    print(
        f"Finished: {prediction_count} predictions saved to "
        f"{DEFAULT_OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()
