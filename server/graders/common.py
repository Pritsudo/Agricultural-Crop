from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from models import CropAction, CropObservation

MIN_TASK_SCORE = 0.1
MAX_TASK_SCORE = 0.9


@dataclass
class EpisodeHistory:
    task_name: str
    seed: int
    crop: str
    states: List[CropObservation] = field(default_factory=list)
    actions: List[CropAction] = field(default_factory=list)
    prices: List[float] = field(default_factory=list)
    total_cost: float = 0.0
    harvest_day: Optional[int] = None
    final_yield_t_ha: float = 0.0

    def price_at_day(self, day: int) -> float:
        idx = max(0, min(len(self.prices) - 1, day - 1))
        if not self.prices:
            return 0.0
        return self.prices[idx]


def strictly_bounded_score(value: float, minimum: float = MIN_TASK_SCORE, maximum: float = MAX_TASK_SCORE) -> float:
    return min(max(float(value), minimum), maximum)
