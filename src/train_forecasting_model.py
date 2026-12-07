"""Train and evaluate the prepared 24-hour soil-moisture forecaster.

Run from the repository root:
    python src/train_forecasting_model.py

The script uses the existing chronological train/validation/test labels in
data/processed/soil_moisture_forecasting.csv. It never shuffles rows and refuses
to overwrite either output artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ml.build_forecasting_dataset import FEATURE_COLUMNS, TARGET_COLUMN


DEFAULT_DATASET_PATH = ROOT / "data" / "processed" / "soil_moisture_forecasting.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "soil_moisture_forecaster.joblib"
DEFAULT_RESULTS_PATH = ROOT / "models" / "evaluation_results.json"
CURRENT_MOISTURE_FEATURE = "soil_moisture_current_pct"
SPLITS = ("train", "validation", "test")
EXPECTED_HORIZON_MINUTES = 24 * 60
TARGET_TOLERANCE_MINUTES = 30


class ForecastingDatasetError(ValueError):
    """Raised when the prepared CSV fails its training-time contract."""


class ForecastingArtifactExistsError(FileExistsError):
    """Raised rather than replacing an existing model or evaluation artifact."""


def _read_dataset(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError("Forecasting dataset not found: {}".format(path))
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise ForecastingDatasetError(
            "Could not read forecasting dataset '{}': {}".format(path, error)
        ) from error
    return validate_dataset(frame)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Check schema, numeric quality, future-target timing, and stored splits."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ForecastingDatasetError("Forecasting dataset must be a non-empty DataFrame.")

    required = set(FEATURE_COLUMNS) | {
        TARGET_COLUMN,
        "feature_timestamp",
        "target_timestamp",
        "target_horizon_minutes",
        "probe_id",
        "split",
    }
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise ForecastingDatasetError(
            "Forecasting dataset is missing required columns: {}".format(
                ", ".join(missing_columns)
            )
        )

    result = frame.copy()
    numeric_columns = list(FEATURE_COLUMNS) + [TARGET_COLUMN, "target_horizon_minutes"]
    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ForecastingDatasetError(
                "Column '{}' contains missing, non-numeric, or infinite values."
                .format(column)
            )

    for column in (
        "soil_moisture_current_pct",
        "soil_moisture_lag_1_pct",
        "soil_moisture_lag_2_pct",
        "soil_moisture_lag_3_pct",
        "soil_moisture_rolling_6h_mean_pct",
        "soil_moisture_rolling_6h_min_pct",
        "soil_moisture_rolling_6h_max_pct",
        TARGET_COLUMN,
    ):
        if not result[column].between(0, 100).all():
            raise ForecastingDatasetError(
                "Column '{}' contains values outside 0-100.".format(column)
            )

    feature_times = pd.to_datetime(result["feature_timestamp"], errors="coerce")
    target_times = pd.to_datetime(result["target_timestamp"], errors="coerce")
    if feature_times.isna().any() or target_times.isna().any():
        raise ForecastingDatasetError(
            "Feature and target timestamps must all be valid."
        )
    if not (target_times > feature_times).all():
        raise ForecastingDatasetError(
            "Every target timestamp must be strictly after its feature timestamp."
        )
    calculated_horizon = (
        (target_times - feature_times).dt.total_seconds() / 60
    )
    minimum_horizon = EXPECTED_HORIZON_MINUTES - TARGET_TOLERANCE_MINUTES
    maximum_horizon = EXPECTED_HORIZON_MINUTES + TARGET_TOLERANCE_MINUTES
    if not calculated_horizon.between(minimum_horizon, maximum_horizon).all():
        raise ForecastingDatasetError(
            "Target timestamps must be 24 hours ±30 minutes after features."
        )
    if not np.allclose(
        calculated_horizon.to_numpy(),
        result["target_horizon_minutes"].to_numpy(dtype=float),
        rtol=0,
        atol=1e-6,
    ):
        raise ForecastingDatasetError(
            "target_horizon_minutes does not match the stored timestamps."
        )

    if result[["probe_id", "split"]].isna().any().any():
        raise ForecastingDatasetError("Probe IDs and split labels cannot be missing.")
    if set(result["split"].unique()) != set(SPLITS):
        raise ForecastingDatasetError(
            "Dataset must contain exactly these partitions: {}.".format(
                ", ".join(SPLITS)
            )
        )
    for split in SPLITS:
        if result["split"].eq(split).sum() == 0:
            raise ForecastingDatasetError(
                "Partition '{}' is empty.".format(split)
            )

    timestamps_per_split = result.groupby("feature_timestamp")["split"].nunique()
    if (timestamps_per_split > 1).any():
        raise ForecastingDatasetError(
            "Rows sharing a feature timestamp must stay in the same partition."
        )

    split_frames = {
        split: result[result["split"] == split]
        for split in SPLITS
    }
    if not (
        feature_times[result["split"].eq("train")].max()
        < feature_times[result["split"].eq("validation")].min()
        < feature_times[result["split"].eq("test")].min()
    ):
        raise ForecastingDatasetError(
            "Partitions are not in chronological order."
        )
    if not (
        target_times[result["split"].eq("train")].max()
        < feature_times[result["split"].eq("validation")].min()
    ):
        raise ForecastingDatasetError(
            "A training target crosses the validation boundary."
        )
    if not (
        target_times[result["split"].eq("validation")].max()
        < feature_times[result["split"].eq("test")].min()
    ):
        raise ForecastingDatasetError(
            "A validation target crosses the test boundary."
        )

    if "target_measurement_id" in result.columns:
        duplicates = result.duplicated(
            ["probe_id", "target_measurement_id"], keep=False
        )
        if duplicates.any():
            raise ForecastingDatasetError(
                "A target measurement is assigned to multiple origins for a probe."
            )
    return result


def _metrics(actual: pd.Series | np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    actual_array = np.asarray(actual, dtype=float)
    prediction_array = np.asarray(predicted, dtype=float)
    return {
        "mae": float(mean_absolute_error(actual_array, prediction_array)),
        "rmse": float(np.sqrt(mean_squared_error(actual_array, prediction_array))),
        "r2": float(r2_score(actual_array, prediction_array)),
    }


def _evaluate_by_probe(
    frame: pd.DataFrame, predictions: np.ndarray
) -> dict[str, dict[str, float | int]]:
    result: dict[str, dict[str, float | int]] = {}
    prediction_series = pd.Series(predictions, index=frame.index)
    for probe, group in frame.groupby("probe_id", sort=True):
        result[str(probe)] = {
            "samples": int(len(group)),
            **_metrics(
                group[TARGET_COLUMN],
                prediction_series.loc[group.index].to_numpy(),
            ),
        }
    return result


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_with_artifact(
    artifact: dict[str, Any], features: pd.DataFrame
) -> np.ndarray:
    """Predict only when incoming columns exactly match the saved feature schema."""
    expected_columns = list(artifact.get("feature_names", []))
    if not expected_columns:
        raise ValueError("Model artifact has no feature_names metadata.")
    if not isinstance(features, pd.DataFrame):
        raise TypeError("Prediction features must be a pandas DataFrame.")
    if list(features.columns) != expected_columns:
        raise ValueError(
            "Prediction feature columns must exactly match the saved model schema "
            "and order: {}.".format(", ".join(expected_columns))
        )
    values = features.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Prediction features must be finite.")
    if artifact["selected_predictor"] == "persistence":
        if CURRENT_MOISTURE_FEATURE not in features.columns:
            raise ValueError(
                "Persistence prediction requires '{}'.".format(
                    CURRENT_MOISTURE_FEATURE
                )
            )
        return features[CURRENT_MOISTURE_FEATURE].to_numpy(dtype=float)
    if artifact["selected_predictor"] != "random_forest":
        raise ValueError("Unsupported selected predictor in model artifact.")
    estimator = artifact.get("random_forest")
    if estimator is None:
        raise ValueError("Model artifact does not contain a Random Forest.")
    return np.asarray(estimator.predict(features), dtype=float)


def _write_new_artifact(path: Path, writer: Any, binary: bool) -> None:
    """Create an output exclusively, so an existing artifact is never replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "xb" if binary else "x"
    with path.open(mode, encoding=None if binary else "utf-8") as output:
        writer(output)


def train_forecaster(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    n_estimators: int = 200,
) -> dict[str, Any]:
    """Fit on train only, select by validation MAE, then evaluate test once."""
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    results_path = Path(results_path)
    if model_path.exists():
        raise ForecastingArtifactExistsError(
            "Refusing to overwrite existing model: {}".format(model_path)
        )
    if results_path.exists():
        raise ForecastingArtifactExistsError(
            "Refusing to overwrite existing evaluation results: {}".format(
                results_path
            )
        )
    if n_estimators < 1:
        raise ValueError("n_estimators must be at least 1.")

    frame = _read_dataset(dataset_path)
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    test = frame[frame["split"] == "test"]
    if min(len(train), len(validation), len(test)) == 0:
        raise ForecastingDatasetError("Train, validation, and test must be non-empty.")

    feature_names = list(FEATURE_COLUMNS)
    x_train = train.loc[:, feature_names]
    y_train = train[TARGET_COLUMN]
    x_validation = validation.loc[:, feature_names]
    y_validation = validation[TARGET_COLUMN]
    x_test = test.loc[:, feature_names]
    y_test = test[TARGET_COLUMN]

    random_forest = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=1,
    )
    random_forest.fit(x_train, y_train)

    validation_predictions = {
        "random_forest": random_forest.predict(x_validation),
        "persistence": validation[CURRENT_MOISTURE_FEATURE].to_numpy(dtype=float),
    }
    validation_metrics = {
        name: _metrics(y_validation, values)
        for name, values in validation_predictions.items()
    }
    selected_predictor = min(
        validation_metrics,
        key=lambda name: validation_metrics[name]["mae"],
    )

    test_predictions = {
        "random_forest": random_forest.predict(x_test),
        "persistence": test[CURRENT_MOISTURE_FEATURE].to_numpy(dtype=float),
    }
    test_metrics = {
        name: _metrics(y_test, values)
        for name, values in test_predictions.items()
    }
    per_probe_test_metrics = {
        name: _evaluate_by_probe(test, values)
        for name, values in test_predictions.items()
    }

    feature_importances = {
        name: float(value)
        for name, value in zip(feature_names, random_forest.feature_importances_)
    }
    split_counts = {
        name: int(frame["split"].eq(name).sum())
        for name in SPLITS
    }
    dataset_hash = _file_sha256(dataset_path)
    evaluation: dict[str, Any] = {
        "task": "approximately_24_hour_soil_moisture_forecasting",
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": dataset_hash,
        "sample_count": int(len(frame)),
        "split_counts": split_counts,
        "feature_names": feature_names,
        "target_name": TARGET_COLUMN,
        "target_horizon_minutes": {
            "minimum": float(
                (pd.to_datetime(frame["target_timestamp"])
                 - pd.to_datetime(frame["feature_timestamp"]))
                .dt.total_seconds()
                .div(60)
                .min()
            ),
            "maximum": float(
                (pd.to_datetime(frame["target_timestamp"])
                 - pd.to_datetime(frame["feature_timestamp"]))
                .dt.total_seconds()
                .div(60)
                .max()
            ),
            "nominal": EXPECTED_HORIZON_MINUTES,
            "tolerance_minutes": TARGET_TOLERANCE_MINUTES,
        },
        "selection_metric": "validation_mae",
        "selected_predictor": selected_predictor,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "selected_test_metrics": test_metrics[selected_predictor],
        "test_metrics_by_probe": per_probe_test_metrics,
        "random_forest_feature_importances": feature_importances,
        "model_configuration": {
            "estimator": "RandomForestRegressor",
            "n_estimators": n_estimators,
            "random_state": 42,
            "n_jobs": 1,
        },
        "baseline": {
            "name": "persistence",
            "prediction": CURRENT_MOISTURE_FEATURE,
        },
        "limitations": [
            "Sensor units and calibration are not independently documented.",
            "SUT00003 and SUT00005 contain long zero plateaus requiring sensor-owner review.",
            "Adjacent approximately 24-hour forecast windows overlap substantially.",
            "Metrics describe this dataset and are not validated field performance.",
        ],
    }
    artifact: dict[str, Any] = {
        "artifact_version": 1,
        "task": evaluation["task"],
        "selected_predictor": selected_predictor,
        "random_forest": random_forest,
        "feature_names": feature_names,
        "target_name": TARGET_COLUMN,
        "dataset_path": str(dataset_path.resolve()),
        "dataset_sha256": dataset_hash,
        "model_configuration": evaluation["model_configuration"],
        "selection_metric": evaluation["selection_metric"],
        "validation_metrics": validation_metrics,
    }

    # Check again immediately before exclusive creation to avoid replacing outputs.
    if model_path.exists() or results_path.exists():
        raise ForecastingArtifactExistsError(
            "An output artifact appeared during training; refusing to overwrite."
        )
    _write_new_artifact(
        model_path,
        lambda output: joblib.dump(artifact, output),
        binary=True,
    )
    try:
        _write_new_artifact(
            results_path,
            lambda output: json.dump(evaluation, output, indent=2, sort_keys=True),
            binary=False,
        )
    except Exception:
        # Preserve the successfully written model; surface the results-write error.
        raise
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the soil-moisture forecasting model."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    evaluation = train_forecaster(
        dataset_path=args.dataset,
        model_path=args.model,
        results_path=args.results,
        n_estimators=args.n_estimators,
    )
    print("Selected predictor: {}".format(evaluation["selected_predictor"]))
    print("Validation metrics: {}".format(
        json.dumps(evaluation["validation_metrics"], sort_keys=True)
    ))
    print("Test metrics: {}".format(
        json.dumps(evaluation["test_metrics"], sort_keys=True)
    ))
    print("Saved model: {}".format(args.model))
    print("Saved evaluation: {}".format(args.results))


if __name__ == "__main__":
    main()
