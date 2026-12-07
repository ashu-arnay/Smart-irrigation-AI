"""Explainable Mamdani fuzzy inference for generic irrigation demand.

Inputs use trapezoidal fuzzy sets; the irrigation demand is inferred with the
Mamdani min/max operators and converted to a crisp percentage by centroid
defuzzification. Rainfall is an accumulated amount in mm; the caller chooses
and consistently supplies the observation period.
"""

from __future__ import annotations

from math import isfinite
from numbers import Real

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


class FuzzyIrrigationEngine:
    """Estimate irrigation demand as a percentage from environmental inputs.

    The engine is crop-independent. Its output is a demand score from 0 to 100,
    not a water volume; crop settings and volume estimates belong in the
    separate irrigation decision layer.
    """

    INPUT_RANGES = {
        "soil_moisture": (0.0, 100.0),
        "temperature": (0.0, 50.0),
        "humidity": (0.0, 100.0),
        "rainfall": (0.0, 100.0),
    }

    def __init__(self) -> None:
        soil_moisture = ctrl.Antecedent(np.arange(0, 101, 1), "soil_moisture")
        temperature = ctrl.Antecedent(np.arange(0, 51, 1), "temperature")
        humidity = ctrl.Antecedent(np.arange(0, 101, 1), "humidity")
        rainfall = ctrl.Antecedent(np.arange(0, 101, 1), "rainfall")
        demand = ctrl.Consequent(
            np.arange(0, 101, 1),
            "irrigation_demand",
            defuzzify_method="centroid",
        )

        soil_moisture["very_dry"] = fuzz.trapmf(
            soil_moisture.universe, [0, 0, 15, 30]
        )
        soil_moisture["dry"] = fuzz.trapmf(
            soil_moisture.universe, [15, 30, 40, 55]
        )
        soil_moisture["adequate"] = fuzz.trapmf(
            soil_moisture.universe, [40, 55, 65, 80]
        )
        soil_moisture["wet"] = fuzz.trapmf(
            soil_moisture.universe, [65, 80, 100, 100]
        )

        temperature["cool"] = fuzz.trapmf(
            temperature.universe, [0, 0, 12, 22]
        )
        temperature["mild"] = fuzz.trapmf(
            temperature.universe, [15, 22, 28, 35]
        )
        temperature["hot"] = fuzz.trapmf(
            temperature.universe, [27, 35, 50, 50]
        )

        humidity["low"] = fuzz.trapmf(humidity.universe, [0, 0, 25, 45])
        humidity["moderate"] = fuzz.trapmf(
            humidity.universe, [30, 45, 65, 80]
        )
        humidity["high"] = fuzz.trapmf(
            humidity.universe, [65, 80, 100, 100]
        )

        rainfall["none"] = fuzz.trapmf(rainfall.universe, [0, 0, 1, 5])
        rainfall["light"] = fuzz.trapmf(rainfall.universe, [1, 5, 15, 30])
        rainfall["moderate"] = fuzz.trapmf(
            rainfall.universe, [20, 35, 50, 70]
        )
        rainfall["heavy"] = fuzz.trapmf(
            rainfall.universe, [55, 75, 100, 100]
        )

        demand["none"] = fuzz.trapmf(demand.universe, [0, 0, 8, 18])
        demand["low"] = fuzz.trimf(demand.universe, [10, 25, 40])
        demand["medium"] = fuzz.trimf(demand.universe, [30, 50, 70])
        demand["high"] = fuzz.trimf(demand.universe, [60, 75, 90])
        demand["very_high"] = fuzz.trapmf(
            demand.universe, [82, 93, 100, 100]
        )

        rules = [
            # Soil moisture establishes the baseline irrigation demand.
            ctrl.Rule(soil_moisture["very_dry"], demand["very_high"]),
            ctrl.Rule(soil_moisture["dry"], demand["high"]),
            ctrl.Rule(soil_moisture["adequate"], demand["low"]),
            ctrl.Rule(soil_moisture["wet"], demand["none"]),
            # Rainfall lowers demand, especially when soil is not already very dry.
            ctrl.Rule(
                soil_moisture["very_dry"] & rainfall["heavy"], demand["high"]
            ),
            ctrl.Rule(
                soil_moisture["dry"] & rainfall["moderate"], demand["medium"]
            ),
            ctrl.Rule(
                soil_moisture["dry"] & rainfall["heavy"], demand["low"]
            ),
            ctrl.Rule(
                soil_moisture["adequate"] & rainfall["heavy"], demand["none"]
            ),
            # Hot, dry air increases demand when soil is dry or adequate.
            ctrl.Rule(
                soil_moisture["dry"]
                & (temperature["hot"] | humidity["low"])
                & rainfall["none"],
                demand["very_high"],
            ),
            ctrl.Rule(
                soil_moisture["adequate"]
                & temperature["hot"]
                & humidity["low"]
                & rainfall["none"],
                demand["medium"],
            ),
        ]
        self._control_system = ctrl.ControlSystem(rules)

    def predict(
        self,
        soil_moisture: float,
        temperature: float,
        humidity: float,
        rainfall: float,
    ) -> float:
        """Return irrigation demand in percent for one set of conditions.

        Inputs are percentages except temperature (°C) and rainfall (mm).
        Values outside their declared ranges are rejected rather than clipped.
        """
        values = {
            "soil_moisture": soil_moisture,
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
        }
        validated = {
            name: self._validate_input(name, value)
            for name, value in values.items()
        }

        simulation = ctrl.ControlSystemSimulation(
            self._control_system, clip_to_bounds=False
        )
        for name, value in validated.items():
            simulation.input[name] = value
        simulation.compute()

        if "irrigation_demand" not in simulation.output:
            raise RuntimeError("Fuzzy inference did not produce an irrigation demand.")
        return float(simulation.output["irrigation_demand"])

    @classmethod
    def _validate_input(cls, name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("{} must be a real number.".format(name))
        numeric_value = float(value)
        if not isfinite(numeric_value):
            raise ValueError("{} must be finite.".format(name))
        minimum, maximum = cls.INPUT_RANGES[name]
        if not minimum <= numeric_value <= maximum:
            raise ValueError(
                "{} must be between {} and {}.".format(name, minimum, maximum)
            )
        return numeric_value
