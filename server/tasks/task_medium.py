from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MultiStressTask:
    name: str = "multi-stress-management"
    max_steps: int = 60
    crop: str = "corn"
    climate_zone: str = "semi_arid"
    available_actions: tuple[str, ...] = (
        "irrigate",
        "fertilize_N",
        "fertilize_P",
        "fertilize_K",
        "apply_pesticide",
        "apply_fungicide",
        "wait",
        "mulch",
        "soil_test",
    )
    guaranteed_events: list[dict] = field(
        default_factory=lambda: [
            {"type": "drought_spell", "start_day": 20, "duration": 8},
            {"type": "aphid_outbreak", "start_day": 35},
            {"type": "nitrogen_deficiency", "trigger": "soil_N < 20"},
        ]
    )

