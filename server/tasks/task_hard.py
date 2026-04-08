from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FullSeasonTask:
    name: str = "full-season-optimization"
    max_steps: int = 120
    crop_choices: tuple[str, ...] = ("wheat", "corn", "soybean")
    climate_zone: str = "continental"
    available_actions: tuple[str, ...] = (
        "irrigate",
        "fertilize_N",
        "fertilize_P",
        "fertilize_K",
        "apply_pesticide",
        "apply_fungicide",
        "harvest",
        "wait",
        "mulch",
        "soil_test",
    )
    water_quota_mm: float = 400.0
    budget_cap_usd_ha: float = 500.0

