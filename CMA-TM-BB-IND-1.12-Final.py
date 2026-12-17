"""CMA-TM-BB-IND: predict binary responses and ratings from one normalized CSV.

The binary stage is imported from the CMA-TM Binary algorithm file named in
BINARY_ALGORITHM_FILE, so changes to the binary algorithm apply here without
editing this script. The rating stage is the Ind rule: for the predicted
binary response, use the participant's training rows with the same response,
average their ``rating_new`` values, and pick the adjacent integer that occurs
more often.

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

import pandas as pd


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
BINARY_ALGORITHM_FILE = SCRIPT_DIRECTORY / "CMA-TM-BB-Binary-75-Final.py"
DEFAULT_INPUT_FILE = (
    SCRIPT_DIRECTORY / "Trippas2018-Normalised-Ratings-training-test-3.csv"
)
DEFAULT_OUTPUT_FILE = SCRIPT_DIRECTORY / "Predictions-Ind.csv"
RATING_COLUMN = "rating_new"
RATING_EPSILON = 1e-6
FALLBACK_ACCEPT_RATING = 5
FALLBACK_REJECT_RATING = 3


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


def predict_rating(binary_prediction: bool, training_data: pd.DataFrame) -> str:
    """Convert a binary prediction to a participant-specific rating.

    Use the training rows whose response matches the predicted binary response,
    average their ``rating_new`` values, and select the adjacent integer that
    occurs more often. A frequency tie returns the midpoint rounded to the
    nearest integer, with half-point values rounded upward. Without matching
    rows, return 5 for acceptance and 3 for rejection.
    """

    observed_responses = training_data["response"].map(binary.to_bool)
    matching_rows = training_data[observed_responses == binary_prediction]

    if matching_rows.empty:
        fallback = FALLBACK_ACCEPT_RATING if binary_prediction else FALLBACK_REJECT_RATING
        return str(fallback)

    average_rating = matching_rows[RATING_COLUMN].mean()
    if abs(average_rating - round(average_rating)) < RATING_EPSILON:
        return str(round(average_rating))

    lower_bound = math.floor(average_rating)
    upper_bound = math.ceil(average_rating)
    counts = matching_rows[RATING_COLUMN].value_counts()
    lower_frequency = int(counts.get(lower_bound, 0))
    upper_frequency = int(counts.get(upper_bound, 0))

    if lower_frequency > upper_frequency:
        chosen_rating = lower_bound
    elif upper_frequency > lower_frequency:
        chosen_rating = upper_bound
    else:
        chosen_rating = math.floor((lower_bound + upper_bound) / 2 + 0.5)
    return str(chosen_rating)


def predict_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Predict all missing binary responses and their ratings."""

    predictions: list[dict[str, Any]] = []

    for participant_id, participant_data in data.groupby("id"):
        training_data = participant_data[participant_data["response"].notna()]
        test_data = participant_data[participant_data["response"].isna()]
        if test_data.empty:
            continue

        training_results = binary.analyze_participant_training(training_data)
        ratings_by_response = {
            False: predict_rating(False, training_data),
            True: predict_rating(True, training_data),
        }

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
) -> int:
    """Load one CSV, generate predictions, and save the result."""

    data = load_data(input_csv)
    predictions = predict_dataset(data)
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
