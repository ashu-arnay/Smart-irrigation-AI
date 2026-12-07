import json
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

from src.ml.build_forecasting_dataset import FEATURE_COLUMNS
from src.train_forecasting_model import (
    DEFAULT_DATASET_PATH,
    ForecastingArtifactExistsError,
    ForecastingDatasetError,
    predict_with_artifact,
    train_forecaster,
    validate_dataset,
)


class ForecastingTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.real_dataset = pd.read_csv(DEFAULT_DATASET_PATH)

    def test_training_uses_real_prepared_splits_and_writes_new_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "models" / "forecaster.joblib"
            results_path = directory / "models" / "evaluation.json"

            results = train_forecaster(
                model_path=model_path,
                results_path=results_path,
                n_estimators=5,
            )

            self.assertTrue(model_path.is_file())
            self.assertTrue(results_path.is_file())
            self.assertEqual(results["sample_count"], len(self.real_dataset))
            self.assertEqual(results["feature_names"], list(FEATURE_COLUMNS))
            self.assertEqual(
                results["split_counts"],
                self.real_dataset["split"].value_counts().to_dict(),
            )
            self.assertIn(
                results["selected_predictor"],
                {"random_forest", "persistence"},
            )

            artifact = joblib.load(model_path)
            stored_results = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertEqual(
                artifact["feature_names"], list(FEATURE_COLUMNS)
            )
            self.assertEqual(
                stored_results["selected_predictor"],
                results["selected_predictor"],
            )

            features = self.real_dataset.loc[
                self.real_dataset["split"] == "test",
                list(FEATURE_COLUMNS),
            ].head(3)
            predictions = predict_with_artifact(artifact, features)
            self.assertEqual(len(predictions), 3)

    def test_prediction_rejects_mismatched_feature_columns(self):
        artifact = {
            "feature_names": list(FEATURE_COLUMNS),
            "selected_predictor": "persistence",
        }
        features = pd.DataFrame(
            {
                column: [0.0]
                for column in reversed(FEATURE_COLUMNS)
            }
        )

        with self.assertRaisesRegex(ValueError, "exactly match"):
            predict_with_artifact(artifact, features)

    def test_validation_rejects_target_that_is_not_future(self):
        frame = self.real_dataset.copy()
        frame.loc[0, "target_timestamp"] = frame.loc[0, "feature_timestamp"]

        with self.assertRaisesRegex(ForecastingDatasetError, "strictly after"):
            validate_dataset(frame)

    def test_training_refuses_to_overwrite_existing_model(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            model_path = directory / "existing.joblib"
            results_path = directory / "evaluation.json"
            model_path.write_bytes(b"keep")

            with self.assertRaises(ForecastingArtifactExistsError):
                train_forecaster(
                    model_path=model_path,
                    results_path=results_path,
                    n_estimators=1,
                )

            self.assertEqual(model_path.read_bytes(), b"keep")
            self.assertFalse(results_path.exists())


if __name__ == "__main__":
    unittest.main()
