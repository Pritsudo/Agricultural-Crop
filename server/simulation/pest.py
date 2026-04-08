from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np

from models import PestObservation, WeatherDay


PRESSURE_LEVELS = ["none", "low", "moderate", "high", "severe"]


@dataclass
class PestModel:
    seed: int = 0
    infestation_pct: float = 0.0
    identified_pests: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        if not self.identified_pests:
            self.identified_pests = ["aphids"]

    def step(self, day: int, weather: WeatherDay, pesticide_rate: float = 0.0) -> PestObservation:
        weather_risk = 0.02
        if weather.humidity_pct > 75:
            weather_risk += 0.03
        if weather.temperature_c > 24:
            weather_risk += 0.02

        growth = self.rng.normal(weather_risk * 10, 2.0)
        self.infestation_pct = max(0.0, self.infestation_pct + growth)

        if pesticide_rate > 0:
            efficacy = np.clip(0.35 + 0.30 * pesticide_rate, 0.2, 0.8)
            self.infestation_pct *= float(1 - efficacy)

        if self.rng.random() < 0.01 + day / 20000:
            self.identified_pests = ["aphids", "mildew"]

        self.infestation_pct = float(np.clip(self.infestation_pct, 0.0, 100.0))
        level = self._pressure_level(self.infestation_pct)
        return PestObservation(
            pressure_level=level,
            identified_pests=self.identified_pests,
            infestation_pct=self.infestation_pct,
        )

    @staticmethod
    def _pressure_level(infestation_pct: float) -> str:
        if infestation_pct < 1:
            return PRESSURE_LEVELS[0]
        if infestation_pct < 10:
            return PRESSURE_LEVELS[1]
        if infestation_pct < 25:
            return PRESSURE_LEVELS[2]
        if infestation_pct < 45:
            return PRESSURE_LEVELS[3]
        return PRESSURE_LEVELS[4]
