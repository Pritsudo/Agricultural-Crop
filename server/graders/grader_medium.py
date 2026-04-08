from __future__ import annotations

from server.graders.common import EpisodeHistory, strictly_bounded_score


class MultiStressGrader:
    def score(self, history: EpisodeHistory) -> float:
        if not history.states:
            return strictly_bounded_score(0.0)
        yield_score = self._yield_ratio(history)
        drought_response = self._drought_response(history)
        pest_score = self._pest_management(history)
        nutrient_score = self._nutrient_adequacy(history)
        raw = 0.40 * yield_score + 0.20 * drought_response + 0.20 * pest_score + 0.20 * nutrient_score
        return strictly_bounded_score(raw)

    @staticmethod
    def _yield_ratio(history: EpisodeHistory) -> float:
        actual = history.states[-1].crop.biomass_kg_ha
        optimal = 8800.0 + (history.seed % 9) * 90.0
        return max(0.0, min(actual / optimal, 1.0))

    @staticmethod
    def _drought_response(history: EpisodeHistory) -> float:
        drought_window = [s for s in history.states if 20 <= s.day <= 28]
        if not drought_window:
            return 0.0
        responses = 0
        for s in drought_window:
            if s.crop.stress_water > 0.4:
                action_same_day = history.actions[s.day - 1].action_type if s.day - 1 < len(history.actions) else ""
                if action_same_day == "irrigate":
                    responses += 1
        return max(0.0, min(responses / max(len(drought_window), 1), 1.0))

    @staticmethod
    def _pest_management(history: EpisodeHistory) -> float:
        good = 0
        total = 0
        for idx, s in enumerate(history.states):
            if s.pest.pressure_level in ("moderate", "high", "severe"):
                total += 1
                act = history.actions[idx].action_type if idx < len(history.actions) else ""
                if act in ("apply_pesticide", "apply_fungicide"):
                    good += 1
        if total == 0:
            return 0.8
        return max(0.0, min(good / total, 1.0))

    @staticmethod
    def _nutrient_adequacy(history: EpisodeHistory) -> float:
        sufficient = sum(1 for s in history.states if s.soil.nitrogen_kg_ha >= 20.0)
        return sufficient / max(len(history.states), 1)
