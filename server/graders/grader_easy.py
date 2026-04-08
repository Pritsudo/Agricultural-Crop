from __future__ import annotations

from server.graders.common import EpisodeHistory, strictly_bounded_score


class IrrigationGrader:
    def score(self, history: EpisodeHistory) -> float:
        if not history.states:
            return strictly_bounded_score(0.0)

        actual_biomass = history.states[-1].crop.biomass_kg_ha
        optimal_biomass = self._run_oracle(history.seed)
        yield_score = min(actual_biomass / max(optimal_biomass, 1e-6), 1.0)

        stress_days = sum(1 for s in history.states if s.crop.stress_water > 0.3)
        stress_score = max(0.0, 1.0 - stress_days / 30.0)

        total_irrigation = sum(a.parameters.get("amount_mm", 0.0) for a in history.actions if a.action_type == "irrigate")
        optimal_irrigation = self._oracle_irrigation(history.seed)
        wue_score = 1.0 - abs(total_irrigation - optimal_irrigation) / max(optimal_irrigation, 1.0)
        wue_score = max(0.0, wue_score)
        raw = 0.50 * yield_score + 0.30 * stress_score + 0.20 * wue_score
        return strictly_bounded_score(raw)

    @staticmethod
    def _run_oracle(seed: int) -> float:
        # Deterministic surrogate for perfect-policy biomass under this seed.
        return 4200.0 + (seed % 7) * 60.0

    @staticmethod
    def _oracle_irrigation(seed: int) -> float:
        return 210.0 + (seed % 5) * 8.0
