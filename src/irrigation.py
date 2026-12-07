"""Crop-aware irrigation decisions and configurable water-volume estimates."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Mapping, Optional

from src.fuzzy_logic import FuzzyIrrigationEngine


SUPPORTED_CROPS = ("Wheat", "Rice", "Tomato", "Potato", "Maize")

_CROP_GUIDANCE = {
    "Wheat": "Check the current growth stage and local field guidance.",
    "Rice": "Check the field water-management method and local guidance.",
    "Tomato": "Check the current growth stage and local field guidance.",
    "Potato": "Check the current growth stage and local field guidance.",
    "Maize": "Check the current growth stage and local field guidance.",
}


@dataclass(frozen=True)
class IrrigationRecommendation:
    """Decision result, including the assumptions used for its volume estimate."""

    crop_type: str
    demand_percent: float
    status: str
    estimated_water_liters: float
    area_m2: float
    maximum_water_depth_mm: float
    crop_adjustment_factor: float
    recommendation: str


class IrrigationDecisionEngine:
    """Convert fuzzy demand into a crop-aware status and estimated water volume.

    Volume is an estimate based on configurable assumptions, not a validated
    crop water requirement. The default basis is 1 m² and a maximum base depth
    of 10 mm per decision. Since 1 mm over 1 m² equals 1 litre, the calculation
    is:

        litres = demand_percent / 100 * depth_mm * area_m2 * crop_factor

    Crop factors default to 1.0 for every crop. Supply locally determined
    factors through ``crop_adjustment_factors`` if desired. They affect the
    estimated volume only; the fuzzy engine's demand percentage is unchanged.
    """

    # These are decision-support categories, not agronomic thresholds.
    STATUS_THRESHOLDS = {
        "No Irrigation": (0.0, 10.0),
        "Low": (10.0, 35.0),
        "Moderate": (35.0, 70.0),
        "High": (70.0, 100.0),
    }

    def __init__(
        self,
        area_m2: float = 1.0,
        maximum_water_depth_mm: float = 10.0,
        crop_adjustment_factors: Optional[Mapping[str, float]] = None,
    ) -> None:
        self.area_m2 = self._positive_number("area_m2", area_m2)
        self.maximum_water_depth_mm = self._positive_number(
            "maximum_water_depth_mm", maximum_water_depth_mm
        )
        self.crop_adjustment_factors = self._validate_crop_factors(
            crop_adjustment_factors
        )
        self._fuzzy_engine = FuzzyIrrigationEngine()

    def recommend(
        self, irrigation_demand: float, crop_type: str
    ) -> IrrigationRecommendation:
        """Create a decision from a 0–100 fuzzy demand and supported crop."""
        demand = self._validate_demand(irrigation_demand)
        crop = self._normalize_crop(crop_type)
        crop_factor = self.crop_adjustment_factors[crop]
        status = self._status_for(demand)
        water_liters = (
            demand
            / 100.0
            * self.maximum_water_depth_mm
            * self.area_m2
            * crop_factor
        )

        return IrrigationRecommendation(
            crop_type=crop,
            demand_percent=demand,
            status=status,
            estimated_water_liters=water_liters,
            area_m2=self.area_m2,
            maximum_water_depth_mm=self.maximum_water_depth_mm,
            crop_adjustment_factor=crop_factor,
            recommendation=self._recommendation_for(crop, status),
        )

    def recommend_from_conditions(
        self,
        soil_moisture: float,
        temperature: float,
        humidity: float,
        rainfall: float,
        crop_type: str,
    ) -> IrrigationRecommendation:
        """Run fuzzy inference, then apply crop-aware decision assumptions."""
        demand = self._fuzzy_engine.predict(
            soil_moisture=soil_moisture,
            temperature=temperature,
            humidity=humidity,
            rainfall=rainfall,
        )
        return self.recommend(demand, crop_type)

    @classmethod
    def _status_for(cls, demand: float) -> str:
        for status, (minimum, maximum) in cls.STATUS_THRESHOLDS.items():
            if minimum <= demand <= maximum:
                # The shared endpoints belong to the lower category.
                if demand == minimum and minimum > 0:
                    continue
                return status
        raise RuntimeError("Validated irrigation demand has no status category.")

    @staticmethod
    def _recommendation_for(crop: str, status: str) -> str:
        actions = {
            "No Irrigation": "No irrigation is indicated by the current inputs.",
            "Low": "Consider a small application if local conditions support it.",
            "Moderate": "Plan an application and reassess soil moisture afterward.",
            "High": "Prioritize a field check and irrigate if local conditions confirm.",
        }
        return "{} {} {}".format(crop, actions[status], _CROP_GUIDANCE[crop])

    @staticmethod
    def _validate_demand(value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("irrigation_demand must be a real number.")
        demand = float(value)
        if not isfinite(demand):
            raise ValueError("irrigation_demand must be finite.")
        if not 0.0 <= demand <= 100.0:
            raise ValueError("irrigation_demand must be between 0 and 100.")
        return demand

    @staticmethod
    def _positive_number(name: str, value: float) -> float:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("{} must be a real number.".format(name))
        numeric_value = float(value)
        if not isfinite(numeric_value) or numeric_value <= 0.0:
            raise ValueError("{} must be finite and greater than 0.".format(name))
        return numeric_value

    @staticmethod
    def _normalize_crop(crop_type: str) -> str:
        if not isinstance(crop_type, str):
            raise TypeError("crop_type must be a string.")
        normalized = crop_type.strip().casefold()
        for crop in SUPPORTED_CROPS:
            if crop.casefold() == normalized:
                return crop
        raise ValueError(
            "Unsupported crop_type. Choose one of: {}.".format(
                ", ".join(SUPPORTED_CROPS)
            )
        )

    @classmethod
    def _validate_crop_factors(
        cls, factors: Optional[Mapping[str, float]]
    ) -> dict[str, float]:
        validated = {crop: 1.0 for crop in SUPPORTED_CROPS}
        if factors is None:
            return validated
        if not isinstance(factors, Mapping):
            raise TypeError("crop_adjustment_factors must be a mapping.")

        for crop_name, factor in factors.items():
            crop = cls._normalize_crop(crop_name)
            validated[crop] = cls._positive_number(
                "crop adjustment factor for {}".format(crop), factor
            )
        return validated
