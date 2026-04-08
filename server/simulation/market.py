from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


CROP_BASE_PRICES: Dict[str, float] = {"wheat": 250.0, "corn": 220.0, "soybean": 460.0}


@dataclass
class MarketModel:
    crop: str
    seed: int = 0
    theta: float = 0.1
    sigma: float = 0.05

    def __post_init__(self) -> None:
        self.mu = CROP_BASE_PRICES.get(self.crop, 300.0)
        self.price = self.mu
        self.rng = np.random.default_rng(self.seed)

    def step(self, day: int) -> float:
        seasonal = self.mu * (1 + 0.15 * np.sin(2 * np.pi * day / 365.0))
        dt = 1.0
        dw = float(self.rng.normal(0, np.sqrt(dt)))
        self.price += self.theta * (seasonal - self.price) * dt + self.sigma * self.price * dw
        if self.rng.random() < 0.02:
            shock = float(self.rng.uniform(-0.15, 0.2))
            self.price *= 1 + shock
        self.price = max(self.price, self.mu * 0.5)
        return float(self.price)

    def forecast_30day(self, day: int) -> float:
        seasonal = self.mu * (1 + 0.15 * np.sin(2 * np.pi * (day + 30) / 365.0))
        return float(0.6 * self.price + 0.4 * seasonal)

