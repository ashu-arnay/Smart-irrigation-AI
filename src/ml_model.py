"""Optional, dataset-gated regression for observed irrigation demand.

Training requires a suitable, real labeled CSV. Predictions require a saved
artifact created by successful dataset validation and training. See
``data/README.md`` for the expected schema and provenance requirements.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Mapping, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    TimeSeriesSplit,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "irrigation_dataset.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "irrigation_demand.joblib"

FEATURE_COLUMNS = (
    "soil_moisture",
    "temperature",
    "humidity",
    "rainfall",
)
TARGET_COLUMN = "irrigation_demand_percent"
FIELD_ID_COLUMN = "field_id"
TIMESTAMP_COLUMN = "timestamp"
MINIMUM_ROWS = 10
MINIMUM_FIELD_GROUPS = 3
MINIMUM_TIMESTAMP_GROUPS = 6

FEATURE_RANGES = {
    "soil_moisture": (0.0, 100.0),
    "temperature": (0.0, 50.0),
    "humidity": (0.0, 100.0),
    "rainfall": (0.0, 100.0),
    TARGET_COLUMN: (0.0, 100.0),
}


class DatasetUnavailableError(FileNotFoundError):
    """Raised when the expected real labeled dataset is not present."""


class DatasetValidationError(ValueError):
    """Raised when a dataset does not satisfy the documented data contract."""


class ModelUnavailableError(FileNotFoundError):
    """Raised when prediction is requested before a model has been trained."""


class ModelArtifactError(ValueError):
    """Raised when a saved model artifact is incompatible with this module."""


@dataclass(frozen=True)
class DatasetInspection:
    """Structural quality summary for an accepted irrigation dataset."""

    dataset_path: str
    row_count: int
    missing_feature_values: dict[str, int]
    target_min: float
    target_max: float
    split_strategy: str


@dataclass(frozen=True)
class TrainingReport:
    """Training and held-out evaluation results for the selected regressor."""

    selected_algorithm: str
    cross_validation_mae: float
    candidate_validation_mae: dict[str, float]
    test_mae: float
    test_r2: Optional[float]
    candidate_test_metrics: dict[str, dict[str, Optional[float]]]
    training_rows: int
    test_rows: int
    split_strategy: str
    model_path: str


def _read_validated_dataset(path: Path) -> tuple[pd.DataFrame, DatasetInspection]:
    if not path.is_file():
        raise DatasetUnavailableError(
            "Irrigation dataset not found at '{}'. ML training and predictions "
            "remain disabled until a genuine labeled CSV is supplied.".format(path)
        )
    try:
        frame = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        raise DatasetValidationError(
            "Could not read the irrigation CSV '{}': {}".format(path, error)
        ) from error
    return _validate_dataset_frame(frame, str(path))


def _validate_dataset_frame(
    frame: pd.DataFrame, dataset_path: str = "<in-memory>"
) -> tuple[pd.DataFrame, DatasetInspection]:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame.")
    if frame.empty:
        raise DatasetValidationError("Dataset contains no records.")

    required_columns = set(FEATURE_COLUMNS) | {TARGET_COLUMN}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise DatasetValidationError(
            "Dataset is missing required columns: {}.".format(
                ", ".join(missing_columns)
            )
        )
    if FIELD_ID_COLUMN not in frame.columns and TIMESTAMP_COLUMN not in frame.columns:
        raise DatasetValidationError(
            "Add a '{}' or '{}' column so training can use a leakage-aware split."
            .format(FIELD_ID_COLUMN, TIMESTAMP_COLUMN)
        )
    if len(frame) < MINIMUM_ROWS:
        raise DatasetValidationError(
            "Dataset needs at least {} labeled rows for a train/test split."
            .format(MINIMUM_ROWS)
        )

    validated = frame.copy()
    for column in FEATURE_COLUMNS + (TARGET_COLUMN,):
        original = validated[column]
        numeric = pd.to_numeric(original, errors="coerce")
        malformed = original.notna() & numeric.isna()
        if malformed.any():
            raise DatasetValidationError(
                "Column '{}' contains non-numeric values.".format(column)
            )
        validated[column] = numeric

    if validated[TARGET_COLUMN].isna().any():
        raise DatasetValidationError(
            "Target '{}' must not contain missing values.".format(TARGET_COLUMN)
        )

    missing_features: dict[str, int] = {}
    for column in FEATURE_COLUMNS:
        values = validated[column]
        if values.notna().sum() == 0:
            raise DatasetValidationError(
                "Feature '{}' is entirely missing.".format(column)
            )
        minimum, maximum = FEATURE_RANGES[column]
        outside_range = values.notna() & (
            (values < minimum) | (values > maximum)
        )
        if outside_range.any():
            raise DatasetValidationError(
                "Feature '{}' must be between {} and {}.".format(
                    column, minimum, maximum
                )
            )
        missing_features[column] = int(values.isna().sum())

    target = validated[TARGET_COLUMN]
    target_minimum, target_maximum = FEATURE_RANGES[TARGET_COLUMN]
    if ((target < target_minimum) | (target > target_maximum)).any():
        raise DatasetValidationError(
            "Target '{}' must be between 0 and 100.".format(TARGET_COLUMN)
        )
    if target.nunique() < 2:
        raise DatasetValidationError(
            "Target '{}' must contain at least two distinct demand values."
            .format(TARGET_COLUMN)
        )

    if FIELD_ID_COLUMN in validated.columns:
        groups = validated[FIELD_ID_COLUMN]
        if groups.isna().any():
            raise DatasetValidationError(
                "Column '{}' must not contain missing values.".format(
                    FIELD_ID_COLUMN
                )
            )
        if groups.astype("string").str.strip().eq("").any():
            raise DatasetValidationError(
                "Column '{}' must not contain blank values.".format(
                    FIELD_ID_COLUMN
                )
            )
        if groups.nunique() < MINIMUM_FIELD_GROUPS:
            raise DatasetValidationError(
                "At least {} distinct field IDs are required for a grouped split."
                .format(MINIMUM_FIELD_GROUPS)
            )
        split_strategy = "held-out field_id groups"
    else:
        timestamps = pd.to_datetime(
            validated[TIMESTAMP_COLUMN], errors="coerce", utc=True
        )
        if timestamps.isna().any():
            raise DatasetValidationError(
                "Column '{}' must contain valid timestamps.".format(
                    TIMESTAMP_COLUMN
                )
            )
        if timestamps.nunique() < MINIMUM_TIMESTAMP_GROUPS:
            raise DatasetValidationError(
                "At least {} distinct timestamps are required for a time split."
                .format(MINIMUM_TIMESTAMP_GROUPS)
            )
        validated[TIMESTAMP_COLUMN] = timestamps
        split_strategy = "chronological timestamp split"

    inspection = DatasetInspection(
        dataset_path=dataset_path,
        row_count=len(validated),
        missing_feature_values=missing_features,
        target_min=float(target.min()),
        target_max=float(target.max()),
        split_strategy=split_strategy,
    )
    return validated, inspection


def _build_regression_pipeline(regressor) -> Pipeline:
    """Build preprocessing and estimator together to prevent imputation leakage."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", regressor),
        ]
    )


def _time_holdout_indices(timestamps: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Split whole timestamp groups, keeping later observations for testing."""
    unique_timestamps = pd.Index(timestamps.drop_duplicates())
    test_group_count = max(2, int(np.ceil(len(unique_timestamps) * 0.2)))
    if test_group_count >= len(unique_timestamps):
        raise DatasetValidationError(
            "Not enough distinct timestamps for a chronological holdout."
        )

    test_start = unique_timestamps[-test_group_count]
    test_mask = (timestamps >= test_start).to_numpy()
    train_indices = np.flatnonzero(~test_mask)
    test_indices = np.flatnonzero(test_mask)
    if len(train_indices) < 4 or len(test_indices) < 2:
        raise DatasetValidationError(
            "Dataset is too small for a time-ordered train/test split."
        )
    return train_indices, test_indices


def _time_group_cross_validation(timestamps: pd.Series) -> list:
    """Create chronological folds without splitting equal timestamps."""
    unique_timestamps = pd.Index(timestamps.drop_duplicates())
    split_count = min(5, len(unique_timestamps) - 2)
    if split_count < 2:
        raise DatasetValidationError(
            "Not enough distinct training timestamps for cross-validation."
        )

    folds = []
    for training_times, validation_times in TimeSeriesSplit(
        n_splits=split_count
    ).split(np.arange(len(unique_timestamps))):
        training_values = unique_timestamps.take(training_times)
        validation_values = unique_timestamps.take(validation_times)
        train_mask = timestamps.isin(training_values).to_numpy()
        validation_mask = timestamps.isin(validation_values).to_numpy()
        folds.append(
            (np.flatnonzero(train_mask), np.flatnonzero(validation_mask))
        )
    return folds


def _validate_prediction_inputs(inputs: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(inputs, Mapping):
        raise TypeError("Prediction inputs must be a mapping of feature names to values.")
    missing = set(FEATURE_COLUMNS) - set(inputs)
    extra = set(inputs) - set(FEATURE_COLUMNS)
    if missing or extra:
        details = []
        if missing:
            details.append("missing: {}".format(", ".join(sorted(missing))))
        if extra:
            details.append("unexpected: {}".format(", ".join(sorted(extra))))
        raise ValueError("Invalid prediction features ({}).".format("; ".join(details)))

    validated = {}
    for name in FEATURE_COLUMNS:
        value = inputs[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("{} must be a real number.".format(name))
        numeric_value = float(value)
        if not isfinite(numeric_value):
            raise ValueError("{} must be finite.".format(name))
        minimum, maximum = FEATURE_RANGES[name]
        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                "{} must be between {} and {}.".format(name, minimum, maximum)
            )
        validated[name] = numeric_value
    return validated


class IrrigationMLModel:
    """Inspect data, train/evaluate regressors, persist and load predictions.

    The Random Forest and Decision Tree are compared using cross-validation
    confined to the training partition. The selected candidate is evaluated
    once on a separate field-group or chronological test partition.
    """

    def __init__(
        self,
        dataset_path: Path = DEFAULT_DATASET_PATH,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.model_path = Path(model_path)

    def inspect_dataset(self) -> DatasetInspection:
        """Load and structurally verify the configured genuine-label CSV."""
        _, inspection = _read_validated_dataset(self.dataset_path)
        return inspection

    def model_is_available(self) -> bool:
        """Return whether a previously trained artifact exists at the model path."""
        return self.model_path.is_file()

    def model_matches_dataset(self) -> bool:
        """Check that the current CSV is the one used to train the saved model."""
        if not self.model_is_available() or not self.dataset_path.is_file():
            return False
        artifact = self.load_model()
        return artifact["dataset_sha256"] == _file_sha256(self.dataset_path)

    def train(self) -> TrainingReport:
        """Train candidates only after validating the real labeled dataset."""
        frame, inspection = _read_validated_dataset(self.dataset_path)
        features = frame.loc[:, list(FEATURE_COLUMNS)]
        target = frame[TARGET_COLUMN]

        if FIELD_ID_COLUMN in frame.columns:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=0.2, random_state=42
            )
            train_indices, test_indices = next(
                splitter.split(features, target, groups=frame[FIELD_ID_COLUMN])
            )
            groups_train = frame[FIELD_ID_COLUMN].iloc[train_indices]
            if groups_train.nunique() < 2:
                raise DatasetValidationError(
                    "The training partition needs at least two distinct field IDs."
                )
            cv = GroupKFold(n_splits=min(5, groups_train.nunique()))
            cv_groups = groups_train
        else:
            ordered = frame.sort_values(
                TIMESTAMP_COLUMN, kind="stable"
            ).reset_index(drop=True)
            features = ordered.loc[:, list(FEATURE_COLUMNS)]
            target = ordered[TARGET_COLUMN]
            train_indices, test_indices = _time_holdout_indices(
                ordered[TIMESTAMP_COLUMN]
            )
            training_timestamps = ordered[TIMESTAMP_COLUMN].iloc[train_indices]
            cv = _time_group_cross_validation(training_timestamps)
            cv_groups = None

        x_train = features.iloc[train_indices]
        x_test = features.iloc[test_indices]
        y_train = target.iloc[train_indices]
        y_test = target.iloc[test_indices]

        candidates = {
            "random_forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=1,
            ),
            "decision_tree": DecisionTreeRegressor(random_state=42),
        }
        fitted_candidates: dict[str, Pipeline] = {}
        candidate_test_metrics: dict[str, dict[str, Optional[float]]] = {}
        cross_validation_mae: dict[str, float] = {}

        for name, regressor in candidates.items():
            pipeline = _build_regression_pipeline(regressor)
            scores = cross_val_score(
                pipeline,
                x_train,
                y_train,
                groups=cv_groups,
                cv=cv,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
            )
            cross_validation_mae[name] = float(-scores.mean())

            pipeline.fit(x_train, y_train)
            predictions = pipeline.predict(x_test)
            test_r2 = (
                float(r2_score(y_test, predictions))
                if len(y_test) >= 2
                else None
            )
            candidate_test_metrics[name] = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "r2": test_r2,
            }
            fitted_candidates[name] = pipeline

        selected_algorithm = min(
            cross_validation_mae, key=cross_validation_mae.get
        )
        selected_metrics = candidate_test_metrics[selected_algorithm]
        report = TrainingReport(
            selected_algorithm=selected_algorithm,
            cross_validation_mae=cross_validation_mae[selected_algorithm],
            candidate_validation_mae=cross_validation_mae,
            test_mae=float(selected_metrics["mae"]),
            test_r2=selected_metrics["r2"],
            candidate_test_metrics=candidate_test_metrics,
            training_rows=len(train_indices),
            test_rows=len(test_indices),
            split_strategy=inspection.split_strategy,
            model_path=str(self.model_path),
        )

        artifact = {
            "artifact_version": 1,
            "pipeline": fitted_candidates[selected_algorithm],
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "selected_algorithm": selected_algorithm,
            "training_report": asdict(report),
            "dataset_path": str(self.dataset_path.resolve()),
            "dataset_sha256": _file_sha256(self.dataset_path),
            "scikit_learn_version": sklearn.__version__,
        }
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, self.model_path)
        return report

    def load_model(self) -> dict:
        """Load a compatible saved estimator and its evaluation metadata."""
        if not self.model_path.is_file():
            raise ModelUnavailableError(
                "No trained ML model is available at '{}'. Supply and verify "
                "the dataset, then train a model first.".format(self.model_path)
            )
        artifact = joblib.load(self.model_path)
        required_keys = {
            "artifact_version",
            "pipeline",
            "feature_columns",
            "target_column",
            "selected_algorithm",
            "training_report",
            "dataset_sha256",
        }
        if not isinstance(artifact, dict) or not required_keys.issubset(artifact):
            raise ModelArtifactError("Saved model artifact has an invalid format.")
        if (
            artifact["artifact_version"] != 1
            or tuple(artifact["feature_columns"]) != FEATURE_COLUMNS
            or artifact["target_column"] != TARGET_COLUMN
        ):
            raise ModelArtifactError(
                "Saved model artifact does not match the current feature schema."
            )
        return artifact

    def predict(self, inputs: Mapping[str, float]) -> float:
        """Predict demand percent from validated environmental conditions."""
        validated = _validate_prediction_inputs(inputs)
        artifact = self.load_model()
        row = pd.DataFrame([validated], columns=list(FEATURE_COLUMNS))
        prediction = float(artifact["pipeline"].predict(row)[0])
        if not isfinite(prediction) or not 0.0 <= prediction <= 100.0:
            raise RuntimeError(
                "The saved model produced a demand outside the 0-100% range."
            )
        return prediction

    def predict_from_conditions(
        self,
        soil_moisture: float,
        temperature: float,
        humidity: float,
        rainfall: float,
    ) -> float:
        """Convenience method matching the fuzzy engine's environmental inputs."""
        return self.predict(
            {
                "soil_moisture": soil_moisture,
                "temperature": temperature,
                "humidity": humidity,
                "rainfall": rainfall,
            }
        )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as dataset_file:
        for chunk in iter(lambda: dataset_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
