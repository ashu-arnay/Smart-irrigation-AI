import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ml.build_forecasting_dataset import (
    FEATURE_COLUMNS,
    PROBE_IDS,
    RAW_FILE,
    TARGET_COLUMN,
    _deduplicate_observations,
    _read_candidate_rows,
    build_forecasting_dataset,
    write_dataset_artifacts,
)


class ForecastingDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = build_forecasting_dataset()
        cls.dataset = cls.result.dataset
        cls.raw_candidates = _read_candidate_rows(RAW_FILE)

    def test_dataset_uses_only_the_five_observed_candidate_probes(self):
        self.assertEqual(set(self.dataset["probe_id"]), set(PROBE_IDS))
        self.assertNotIn("SUT00006", set(self.dataset["probe_id"]))
        self.assertNotIn("SUT000001", set(self.dataset["probe_id"]))

    def test_targets_are_valid_strictly_future_and_within_tolerance(self):
        self.assertTrue(
            (self.dataset["target_timestamp"] > self.dataset["feature_timestamp"]).all()
        )
        self.assertTrue(self.dataset[TARGET_COLUMN].between(0, 100).all())
        self.assertTrue(
            self.dataset["target_horizon_minutes"].between(1410, 1470).all()
        )

    def test_each_probe_target_observation_is_assigned_once(self):
        assignments = self.dataset.groupby(
            ["probe_id", "target_timestamp"]
        ).size()
        self.assertTrue((assignments == 1).all())
        self.assertEqual(len(assignments), len(self.dataset))

    def test_invalid_moisture_is_excluded_but_zero_is_preserved_and_flagged(self):
        moisture_features = [
            column
            for column in FEATURE_COLUMNS
            if column.endswith("_pct")
        ]
        for column in moisture_features:
            self.assertTrue(self.dataset[column].between(0, 100).all())

        self.assertTrue(self.dataset["current_moisture_is_zero"].any())
        self.assertTrue(self.dataset["target_is_zero"].any())
        self.assertTrue(
            any(item["invalid_below_0"] > 0 for item in self.result.sensor_quality)
        )
        self.assertTrue(
            any(item["invalid_above_100"] > 0 for item in self.result.sensor_quality)
        )
        sut_1 = next(
            item
            for item in self.result.sensor_quality
            if item["probe_id"] == "SUT00001"
        )
        self.assertEqual(sut_1["raw_exact_minus_20_readings"], 2579)
        self.assertIn("plateaus are highlighted below", self.result.report)

    def test_engineered_features_are_complete_and_do_not_include_target_metadata(self):
        self.assertFalse(self.dataset[list(FEATURE_COLUMNS)].isna().any().any())
        self.assertNotIn("target_is_zero", FEATURE_COLUMNS)
        self.assertNotIn("target_timestamp", FEATURE_COLUMNS)
        self.assertTrue(
            (
                self.dataset["soil_moisture_rolling_6h_min_pct"]
                <= self.dataset["soil_moisture_current_pct"]
            ).all()
        )
        self.assertTrue(
            (
                self.dataset["soil_moisture_rolling_6h_max_pct"]
                >= self.dataset["soil_moisture_current_pct"]
            ).all()
        )
        self.assertTrue(
            np.isfinite(
                self.dataset[
                    "soil_moisture_trend_pct_points_per_hour"
                ].to_numpy()
            ).all()
        )

    def test_lags_and_rolling_features_use_only_observations_at_or_before_origin(self):
        for probe in PROBE_IDS:
            with self.subTest(probe=probe):
                raw_probe = self.raw_candidates[
                    self.raw_candidates["fk_iot_node"] == probe
                ]
                deduplicated, _, _ = _deduplicate_observations(raw_probe)
                moisture = deduplicated[
                    np.isfinite(deduplicated["moisture_pct"])
                    & deduplicated["moisture_pct"].between(0, 100)
                ].sort_values("measurement_timestamp").reset_index(drop=True)
                sample = self.dataset[
                    self.dataset["probe_id"] == probe
                ].iloc[0]
                feature_time = pd.Timestamp(sample["feature_timestamp"])
                matching_position = np.flatnonzero(
                    moisture["measurement_timestamp"].to_numpy()
                    == feature_time.to_datetime64()
                )
                self.assertEqual(len(matching_position), 1)
                position = int(matching_position[0])
                self.assertGreaterEqual(position, 3)
                self.assertEqual(
                    sample["soil_moisture_lag_1_pct"],
                    moisture.loc[position - 1, "moisture_pct"],
                )
                self.assertEqual(
                    sample["soil_moisture_lag_2_pct"],
                    moisture.loc[position - 2, "moisture_pct"],
                )
                self.assertEqual(
                    sample["soil_moisture_lag_3_pct"],
                    moisture.loc[position - 3, "moisture_pct"],
                )
                six_hour_start = feature_time - pd.DateOffset(hours=6)
                history = moisture[
                    moisture["measurement_timestamp"].between(
                        six_hour_start, feature_time, inclusive="both"
                    )
                ]["moisture_pct"]
                self.assertTrue(
                    (moisture.loc[moisture.index.isin(history.index),
                                  "measurement_timestamp"]
                                  <= feature_time).all()
                )
                self.assertAlmostEqual(
                    sample["soil_moisture_rolling_6h_mean_pct"],
                    history.mean(),
                )

    def test_chronological_splits_keep_shared_timestamps_together_and_purge_targets(self):
        self.assertEqual(set(self.dataset["split"]), {"train", "validation", "test"})
        for split in ("train", "validation", "test"):
            self.assertEqual(
                set(self.dataset.loc[self.dataset["split"] == split, "probe_id"]),
                set(PROBE_IDS),
            )
        timestamp_split_counts = self.dataset.groupby("feature_timestamp")[
            "split"
        ].nunique()
        self.assertTrue((timestamp_split_counts == 1).all())

        train = self.dataset[self.dataset["split"] == "train"]
        validation = self.dataset[self.dataset["split"] == "validation"]
        test = self.dataset[self.dataset["split"] == "test"]
        self.assertLess(
            train["target_timestamp"].max(),
            validation["feature_timestamp"].min(),
        )
        self.assertLess(
            validation["target_timestamp"].max(),
            test["feature_timestamp"].min(),
        )
        self.assertLess(
            train["feature_timestamp"].max(),
            validation["feature_timestamp"].min(),
        )
        self.assertLess(
            validation["feature_timestamp"].max(),
            test["feature_timestamp"].min(),
        )

    def test_report_and_csv_artifacts_are_written_to_requested_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            csv_path = temporary_path / "processed" / "forecast.csv"
            report_path = temporary_path / "analysis" / "report.md"

            write_dataset_artifacts(self.result, csv_path, report_path)

            written = pd.read_csv(csv_path)
            self.assertEqual(len(written), len(self.dataset))
            self.assertTrue(report_path.is_file())
            self.assertIn("No model has been fitted", report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
