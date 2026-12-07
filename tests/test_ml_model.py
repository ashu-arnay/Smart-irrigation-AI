import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.ml_model import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    DatasetUnavailableError,
    DatasetValidationError,
    IrrigationMLModel,
    ModelUnavailableError,
    _build_regression_pipeline,
    _time_group_cross_validation,
    _time_holdout_indices,
    _validate_dataset_frame,
    _validate_prediction_inputs,
)


class IrrigationMLModelTests(unittest.TestCase):
    def test_preprocessing_pipeline_uses_median_imputation(self):
        pipeline = _build_regression_pipeline(
            RandomForestRegressor(n_estimators=2, random_state=1)
        )

        self.assertIsInstance(pipeline.named_steps["imputer"], SimpleImputer)
        self.assertEqual(pipeline.named_steps["imputer"].strategy, "median")
        self.assertEqual(
            pipeline.named_steps["regressor"].__class__.__name__,
            "RandomForestRegressor",
        )

    def test_dataset_loader_is_disabled_when_csv_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = IrrigationMLModel(
                dataset_path=Path(temp_dir) / "irrigation_dataset.csv",
                model_path=Path(temp_dir) / "model.joblib",
            )

            with self.assertRaises(DatasetUnavailableError):
                model.inspect_dataset()

    def test_training_is_disabled_when_csv_is_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = IrrigationMLModel(
                dataset_path=Path(temp_dir) / "irrigation_dataset.csv",
                model_path=Path(temp_dir) / "model.joblib",
            )

            with self.assertRaises(DatasetUnavailableError):
                model.train()
            self.assertFalse(model.model_is_available())

    def test_prediction_is_disabled_without_trained_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model = IrrigationMLModel(
                dataset_path=Path(temp_dir) / "irrigation_dataset.csv",
                model_path=Path(temp_dir) / "missing_model.joblib",
            )

            with self.assertRaises(ModelUnavailableError):
                model.predict_from_conditions(30, 25, 50, 0)

    def test_prediction_rejects_out_of_range_conditions(self):
        with self.assertRaisesRegex(ValueError, "soil_moisture"):
            _validate_prediction_inputs(
                {
                    "soil_moisture": 101,
                    "temperature": 25,
                    "humidity": 50,
                    "rainfall": 0,
                }
            )

    def test_prediction_rejects_missing_features(self):
        with self.assertRaisesRegex(ValueError, "missing"):
            _validate_prediction_inputs({"soil_moisture": 30})

    def test_dataset_validation_rejects_missing_schema_without_training(self):
        frame = pd.DataFrame({"soil_moisture": [None]})

        with self.assertRaisesRegex(DatasetValidationError, "missing required"):
            _validate_dataset_frame(frame)

    def test_dataset_validation_requires_group_or_time_split_metadata(self):
        columns = list(FEATURE_COLUMNS) + [TARGET_COLUMN]
        frame = pd.DataFrame([{column: None for column in columns}])

        with self.assertRaises(DatasetValidationError):
            _validate_dataset_frame(frame)

    def test_time_splits_keep_equal_timestamps_together(self):
        timestamps = pd.Series(
            pd.date_range("2026-01-01", periods=8).repeat(2)
        )

        training_indices, test_indices = _time_holdout_indices(timestamps)
        self.assertLess(
            timestamps.iloc[training_indices].max(),
            timestamps.iloc[test_indices].min(),
        )
        for train_indices, validation_indices in _time_group_cross_validation(
            timestamps.iloc[training_indices].reset_index(drop=True)
        ):
            self.assertLess(
                timestamps.iloc[training_indices].iloc[train_indices].max(),
                timestamps.iloc[training_indices]
                .iloc[validation_indices]
                .min(),
            )


if __name__ == "__main__":
    unittest.main()
