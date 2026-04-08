from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from models import CropStatusObservation, WeatherDay
from server.simulation.soil import SoilModel


GROWTH_STAGES = ["germination", "seedling", "vegetative", "flowering", "grain_fill", "maturity"]

TT_MATURITY = {"wheat": 1450.0, "corn": 1700.0, "soybean": 1600.0}
BASE_TEMP = {"wheat": 0.0, "corn": 8.0, "soybean": 7.0}
RUE = {"wheat": 2.8, "corn": 3.3, "soybean": 2.4}
YIELD_INDEX = {"wheat": 0.48, "corn": 0.52, "soybean": 0.44}


@dataclass
class PlantModel:
    crop: str
    biomass: float = 40.0
    lai: float = 0.3
    canopy_cover_pct: float = 5.0
    thermal_time: float = 0.0
    pest_stress: float = 0.0

    def __post_init__(self) -> None:
        self.base_temp = BASE_TEMP.get(self.crop, 5.0)
        self.tt_maturity = TT_MATURITY.get(self.crop, 1600.0)
        self.rue = RUE.get(self.crop, 2.8)
        self.stage = "seedling"
        self.extinction_coef = 0.65
        self.n_optimal = 35.0

    def step(self, weather: WeatherDay, soil: SoilModel) -> CropStatusObservation:
        stress_water = self._water_stress(soil.moisture, soil.wilting_point, soil.field_capacity)
        stress_n = self._nutrient_stress(soil.nutrients["N"], self.n_optimal)
        stress_pest = float(np.clip(self.pest_stress, 0.0, 1.0))

        ks = (1.0 - stress_water) * (1.0 - stress_n) * (1.0 - stress_pest)
        intercepted_rad = weather.solar_radiation_mj * (1.0 - np.exp(-self.extinction_coef * self.lai))
        delta_biomass = self.rue * intercepted_rad * max(0.05, ks)
        self.biomass += max(0.0, float(delta_biomass))

        self.lai = float(np.clip(self.lai + 0.015 * ks - 0.005 * stress_water, 0.2, 6.0))
        self.canopy_cover_pct = float(np.clip((1 - np.exp(-0.5 * self.lai)) * 100.0, 3.0, 98.0))

        self.thermal_time += max(0.0, weather.temperature_c - self.base_temp)
        self._update_stage()

        maturity_pct = float(np.clip(self.thermal_time / self.tt_maturity, 0.0, 1.2))
        days_to_maturity = int(max(0, (self.tt_maturity - self.thermal_time) / max(1.0, weather.temperature_c - self.base_temp + 6)))

        return CropStatusObservation(
            growth_stage=self.stage,
            lai=self.lai,
            biomass_kg_ha=self.biomass,
            stress_water=stress_water,
            stress_nutrient=stress_n,
            stress_pest=stress_pest,
            canopy_cover_pct=self.canopy_cover_pct,
            days_to_maturity=days_to_maturity,
            maturity_pct=maturity_pct,
        )

    def nutrient_uptake(self) -> Dict[str, float]:
        demand_factor = float(np.clip(self.biomass / 12000.0, 0.05, 1.0))
        return {"N": 1.6 * demand_factor, "P": 0.4 * demand_factor, "K": 1.2 * demand_factor}

    def final_yield_t_ha(self) -> float:
        return max(0.0, (self.biomass / 1000.0) * YIELD_INDEX.get(self.crop, 0.45))

    @staticmethod
    def _water_stress(moisture: float, wp: float, fc: float) -> float:
        if moisture <= wp:
            return 1.0
        if moisture >= fc:
            return 0.0
        frac = (moisture - wp) / max(1e-6, (fc - wp))
        return float(np.clip(1.0 - frac, 0.0, 1.0))

    @staticmethod
    def _nutrient_stress(n_level: float, n_opt: float) -> float:
        if n_level >= n_opt:
            return 0.0
        return float(np.clip((n_opt - n_level) / max(1e-6, n_opt), 0.0, 1.0))

    def _update_stage(self) -> None:
        r = self.thermal_time / self.tt_maturity
        if r < 0.08:
            self.stage = GROWTH_STAGES[0]
        elif r < 0.20:
            self.stage = GROWTH_STAGES[1]
        elif r < 0.55:
            self.stage = GROWTH_STAGES[2]
        elif r < 0.78:
            self.stage = GROWTH_STAGES[3]
        elif r < 1.0:
            self.stage = GROWTH_STAGES[4]
        else:
            self.stage = GROWTH_STAGES[5]
