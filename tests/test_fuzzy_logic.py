import unittest

from src.fuzzy_logic import FuzzyIrrigationEngine


class FuzzyIrrigationEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = FuzzyIrrigationEngine()

    def test_dry_soil_and_hot_dry_weather_increase_demand(self):
        demand = self.engine.predict(
            soil_moisture=15,
            temperature=40,
            humidity=20,
            rainfall=0,
        )

        self.assertGreaterEqual(demand, 70)
        self.assertLessEqual(demand, 100)

    def test_wet_soil_and_heavy_rain_have_low_demand(self):
        demand = self.engine.predict(
            soil_moisture=90,
            temperature=20,
            humidity=60,
            rainfall=80,
        )

        self.assertGreaterEqual(demand, 0)
        self.assertLessEqual(demand, 20)

    def test_heavy_rain_reduces_demand_for_the_same_dry_soil_conditions(self):
        without_rain = self.engine.predict(30, 18, 70, 0)
        with_heavy_rain = self.engine.predict(30, 18, 70, 80)

        self.assertLess(with_heavy_rain, without_rain)

    def test_hot_dry_air_increases_demand_for_adequate_soil(self):
        mild_weather = self.engine.predict(60, 20, 60, 0)
        hot_dry_weather = self.engine.predict(60, 40, 20, 0)

        self.assertGreater(hot_dry_weather, mild_weather)

    def test_all_input_boundaries_are_accepted(self):
        for values in (
            (0, 0, 0, 0),
            (100, 50, 100, 100),
        ):
            with self.subTest(values=values):
                demand = self.engine.predict(*values)
                self.assertGreaterEqual(demand, 0)
                self.assertLessEqual(demand, 100)

    def test_out_of_range_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "soil_moisture"):
            self.engine.predict(101, 20, 50, 0)

    def test_non_numeric_input_is_rejected(self):
        with self.assertRaisesRegex(TypeError, "temperature"):
            self.engine.predict(30, "warm", 50, 0)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "humidity"):
            self.engine.predict(30, 20, float("nan"), 0)


if __name__ == "__main__":
    unittest.main()
