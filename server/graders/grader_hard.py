from __future__ import annotations

from server.graders.common import EpisodeHistory, strictly_bounded_score


class FullSeasonGrader:
    def score(self, history: EpisodeHistory) -> float:
        if not history.states:
            return strictly_bounded_score(0.0)

        water_used = sum(a.parameters.get("amount_mm", 0.0) for a in history.actions if a.action_type == "irrigate")
        water_penalty = max(0.0, (water_used - 400.0) / 400.0) * 0.5
        cost_penalty = max(0.0, (history.total_cost - 500.0) / 500.0) * 0.5

        if history.harvest_day is None:
            profit = 0.0
        else:
            price = history.price_at_day(history.harvest_day)
            revenue = history.final_yield_t_ha * price
            profit = revenue - history.total_cost

        max_possible_profit = self._oracle_profit(history.seed, history.crop)
        profit_score = max(0.0, min(profit / max(max_possible_profit, 1.0), 1.0))

        timing_score = self._harvest_timing_score(history)
        efficiency_score = self._resource_efficiency(history)
        raw = 0.60 * profit_score + 0.20 * timing_score + 0.20 * efficiency_score
        return strictly_bounded_score(raw - water_penalty - cost_penalty)

    @staticmethod
    def _oracle_profit(seed: int, crop: str) -> float:
        base = {"wheat": 1350.0, "corn": 1450.0, "soybean": 1600.0}.get(crop, 1400.0)
        return base + (seed % 13) * 25.0

    @staticmethod
    def _harvest_timing_score(history: EpisodeHistory) -> float:
        if history.harvest_day is None or not history.prices:
            return 0.0
        peak_idx = max(range(len(history.prices)), key=lambda i: history.prices[i])
        peak_day = peak_idx + 1
        delta = abs(history.harvest_day - peak_day)
        if delta <= 5:
            return 1.0
        return max(0.0, 1.0 - (delta - 5) / 30.0)

    @staticmethod
    def _resource_efficiency(history: EpisodeHistory) -> float:
        if not history.actions:
            return 0.0
        waste_actions = 0
        useful_actions = 0
        for idx, action in enumerate(history.actions):
            if idx >= len(history.states):
                continue
            state = history.states[idx]
            if action.action_type == "apply_pesticide" and state.pest.pressure_level in ("none", "low"):
                waste_actions += 1
            elif action.action_type == "irrigate" and state.soil.moisture_pct > state.soil.field_capacity_pct:
                waste_actions += 1
            elif action.action_type in ("irrigate", "fertilize_N", "apply_pesticide", "harvest"):
                useful_actions += 1
        total = useful_actions + waste_actions
        if total == 0:
            return 0.7
        return max(0.0, min(useful_actions / total, 1.0))
