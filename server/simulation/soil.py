from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np

from models import WeatherDay


@dataclass
class SoilModel:
    moisture: float = 32.0
    field_capacity: float = 36.0
    wilting_point: float = 16.0
    saturation: float = 52.0
    ph: float = 6.5
    ec_ds_m: float = 1.1
    crop_kc: float = 0.9
    n_leach_coef: float = 0.06
    mineralization_rate: Dict[str, float] = field(default_factory=lambda: {"N": 0.6, "P": 0.2, "K": 0.25})
    nutrients: Dict[str, float] = field(default_factory=lambda: {"N": 65.0, "P": 40.0, "K": 55.0})

    def step(
        self,
        weather: WeatherDay,
        irrigation_mm: float,
        fertilizer: Dict[str, float],
        crop_uptake: Dict[str, float],
        mulch_active: bool = False,
    ) -> Dict[str, float]:
        et0 = self._penman_monteith(weather)
        etc = et0 * self.crop_kc
        if mulch_active:
            etc *= 0.9

        inflow = weather.rainfall_mm + irrigation_mm
        drainage = max(0.0, self.moisture - self.field_capacity) * 0.5
        self.moisture += inflow * 0.35 - etc - drainage
        self.moisture = float(np.clip(self.moisture, self.wilting_point, self.saturation))

        for nutrient in ("N", "P", "K"):
            self.nutrients[nutrient] += self.mineralization_rate[nutrient]
            self.nutrients[nutrient] += fertilizer.get(nutrient, 0.0)
            if nutrient == "N":
                self.nutrients[nutrient] -= max(0.0, drainage) * self.n_leach_coef
            self.nutrients[nutrient] -= crop_uptake.get(nutrient, 0.0)
            self.nutrients[nutrient] = max(0.0, self.nutrients[nutrient])

        return {
            "et0": et0,
            "etc": etc,
            "drainage": drainage,
            "moisture": self.moisture,
            "N": self.nutrients["N"],
            "P": self.nutrients["P"],
            "K": self.nutrients["K"],
        }

    @staticmethod
    def _penman_monteith(weather: WeatherDay) -> float:
        t = weather.temperature_c
        rad = weather.solar_radiation_mj
        wind = weather.wind_speed_ms
        humidity = weather.humidity_pct
        et0 = 0.0023 * (t + 17.8) * np.sqrt(max(rad, 0.1)) * (1.0 + 0.1 * wind) * (1.0 - humidity / 200.0)
        return float(max(0.5, min(et0, 10.0)))
