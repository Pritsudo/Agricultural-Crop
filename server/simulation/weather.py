from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from models import WeatherDay


@dataclass
class ZoneMonth:
    p_rain: float
    p_dry: float
    temp_mean: float
    temp_std: float
    rain_shape: float
    rain_scale: float
    solar_a: float
    solar_b: float
    solar_max: float
    wind_mean: float


def _zone(months: List[ZoneMonth]) -> Dict[int, ZoneMonth]:
    return {i: v for i, v in enumerate(months)}


CLIMATE_ZONES: Dict[str, Dict[int, ZoneMonth]] = {
    "mediterranean": _zone(
        [ZoneMonth(0.25, 0.65, 14 + (i % 6), 2.0, 1.8, 4.5, 2.2, 2.0, 22, 2.6) for i in range(12)]
    ),
    "semi_arid": _zone(
        [ZoneMonth(0.18, 0.70, 18 + (i % 6), 3.4, 1.5, 4.0, 2.0, 2.4, 24, 3.4) for i in range(12)]
    ),
    "continental": _zone(
        [ZoneMonth(0.28, 0.60, 8 + (i % 8), 5.0, 2.2, 5.1, 2.4, 1.8, 26, 3.0) for i in range(12)]
    ),
}


class WeatherModel:
    def __init__(self, climate_zone: str, seed: int = 0):
        if climate_zone not in CLIMATE_ZONES:
            raise ValueError(f"Unknown climate zone: {climate_zone}")
        self.zone = CLIMATE_ZONES[climate_zone]
        self.rng = np.random.default_rng(seed)
        self.state = "dry"

    def step(self, day: int) -> WeatherDay:
        month = ((day - 1) // 30) % 12
        z = self.zone[month]

        if self.state == "dry":
            self.state = "wet" if self.rng.random() < z.p_rain else "dry"
        else:
            self.state = "dry" if self.rng.random() < z.p_dry else "wet"

        rainfall = float(self.rng.gamma(z.rain_shape, z.rain_scale))
        rainfall = rainfall if self.state == "wet" else 0.0

        temp = float(self.rng.normal(z.temp_mean, z.temp_std))
        solar = float(self.rng.beta(z.solar_a, z.solar_b) * z.solar_max)
        wind = float(abs(self.rng.normal(z.wind_mean, 1.0)))
        humidity = self._humidity(temp, rainfall)

        return WeatherDay(
            temperature_c=temp,
            rainfall_mm=rainfall,
            humidity_pct=humidity,
            solar_radiation_mj=solar,
            wind_speed_ms=wind,
        )

    def forecast(self, day: int, n_days: int = 5) -> List[WeatherDay]:
        saved_state = self.state
        saved_rng = self.rng.bit_generator.state
        forecast_days = []
        for i in range(1, n_days + 1):
            sample = self.step(day + i)
            # Forecast should be noisier than actual realization.
            forecast_days.append(
                WeatherDay(
                    temperature_c=float(sample.temperature_c + self.rng.normal(0, 1.2)),
                    rainfall_mm=max(0.0, float(sample.rainfall_mm + self.rng.normal(0, 2.2))),
                    humidity_pct=float(np.clip(sample.humidity_pct + self.rng.normal(0, 5.0), 20, 100)),
                    solar_radiation_mj=max(0.0, float(sample.solar_radiation_mj + self.rng.normal(0, 1.0))),
                    wind_speed_ms=max(0.1, float(sample.wind_speed_ms + self.rng.normal(0, 0.7))),
                )
            )
        self.state = saved_state
        self.rng.bit_generator.state = saved_rng
        return forecast_days

    @staticmethod
    def _humidity(temp: float, rainfall: float) -> float:
        base = 55 + rainfall * 1.1 - (temp - 20) * 1.2
        return float(np.clip(base, 20, 100))
