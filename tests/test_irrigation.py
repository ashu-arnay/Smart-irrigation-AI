import unittest

from src.irrigation import IrrigationDecisionEngine, SUPPORTED_CROPS


class IrrigationDecisionEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = IrrigationDecisionEngine()

    def test_supports_each_requested_crop(self):
        for crop in SUPPORTED_CROPS:
            with self.subTest(crop=crop):
                result = self.engine.recommend(50, crop)
                self.assertEqual(result.crop_type, crop)
                self.assertIn(crop, result.recommendation)

    def test_statuses_follow_documented_demand_ranges(self):
        expected = (
            (0, "No Irrigation"),
            (10, "No Irrigation"),
            (10.01, "Low"),
            (35, "Low"),
            (35.01, "Moderate"),
            (70, "Moderate"),
            (70.01, "High"),
            (100, "High"),
        )
        for demand, status in expected:
            with self.subTest(demand=demand):
                self.assertEqual(
                    self.engine.recommend(demand, "Wheat").status, status
                )

    def test_water_estimate_uses_configurable_area_depth_and_crop_factor(self):
        engine = IrrigationDecisionEngine(
            area_m2=50,
            maximum_water_depth_mm=12,
            crop_adjustment_factors={"Wheat": 1.2},
        )

        result = engine.recommend(50, "Wheat")

        self.assertAlmostEqual(result.estimated_water_liters, 360)
        self.assertEqual(result.area_m2, 50)
        self.assertEqual(result.maximum_water_depth_mm, 12)
        self.assertEqual(result.crop_adjustment_factor, 1.2)

    def test_zero_demand_means_no_water(self):
        result = self.engine.recommend(0, "Rice")

        self.assertEqual(result.status, "No Irrigation")
        self.assertEqual(result.estimated_water_liters, 0)

    def test_crop_adjustment_changes_volume_not_demand_or_status(self):
        engine = IrrigationDecisionEngine(
            crop_adjustment_factors={"Tomato": 1.5}
        )

        wheat = engine.recommend(60, "Wheat")
        tomato = engine.recommend(60, "Tomato")

        self.assertEqual(wheat.demand_percent, tomato.demand_percent)
        self.assertEqual(wheat.status, tomato.status)
        self.assertAlmostEqual(
            tomato.estimated_water_liters,
            wheat.estimated_water_liters * 1.5,
        )

    def test_recommend_from_conditions_uses_fuzzy_engine(self):
        result = self.engine.recommend_from_conditions(
            soil_moisture=15,
            temperature=40,
            humidity=20,
            rainfall=0,
            crop_type="Maize",
        )

        self.assertGreater(result.demand_percent, 70)
        self.assertEqual(result.status, "High")
        self.assertGreater(result.estimated_water_liters, 0)

    def test_crop_name_is_case_insensitive_and_trimmed(self):
        result = self.engine.recommend(25, "  tOmAtO ")

        self.assertEqual(result.crop_type, "Tomato")

    def test_invalid_demand_is_rejected(self):
        for demand in (-1, 101, float("inf"), float("nan")):
            with self.subTest(demand=demand):
                with self.assertRaises(ValueError):
                    self.engine.recommend(demand, "Wheat")

    def test_non_numeric_demand_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "irrigation_demand"):
            self.engine.recommend("high", "Wheat")

    def test_unsupported_crop_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported crop_type"):
            self.engine.recommend(50, "Barley")

    def test_non_string_crop_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "crop_type"):
            self.engine.recommend(50, None)

    def test_invalid_estimation_assumptions_are_rejected(self):
        for kwargs in (
            {"area_m2": 0},
            {"maximum_water_depth_mm": float("inf")},
            {"crop_adjustment_factors": {"Rice": -1}},
            {"crop_adjustment_factors": {"Barley": 1}},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises((TypeError, ValueError)):
                    IrrigationDecisionEngine(**kwargs)


if __name__ == "__main__":
    unittest.main()
