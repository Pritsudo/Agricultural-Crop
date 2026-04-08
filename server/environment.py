from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
from uuid import uuid4

import numpy as np

from models import (
    CropAction,
    CropObservation,
    CropReward,
    CropStatusObservation,
    EconomicsObservation,
    PestObservation,
    RewardComponents,
    SoilObservation,
    StepResponse,
    WeatherObservation,
)
from server.graders.common import EpisodeHistory
from server.graders.grader_easy import IrrigationGrader
from server.graders.grader_hard import FullSeasonGrader
from server.graders.grader_medium import MultiStressGrader
from server.simulation.market import MarketModel
from server.simulation.pest import PestModel
from server.simulation.plant import PlantModel
from server.simulation.soil import SoilModel
from server.simulation.weather import WeatherModel
from server.tasks.task_easy import IrrigationTask
from server.tasks.task_hard import FullSeasonTask
from server.tasks.task_medium import MultiStressTask


def _clip(v: float, lo: float, hi: float) -> float:
    return float(np.clip(v, lo, hi))


@dataclass
class TaskConfig:
    name: str
    max_steps: int
    crop: str
    climate_zone: str
    available_actions: tuple[str, ...]
    water_quota_mm: float = 9999.0
    budget_cap_usd_ha: float = 9999.0


class CropAdvisoryEnv:
    def __init__(self, task_name: str = "irrigation-only", seed: Optional[int] = None, crop_choice: Optional[str] = None):
        self.seed = int(seed if seed is not None else np.random.randint(0, 10_000_000))
        self.rng = np.random.default_rng(self.seed)
        self.task_name = task_name
        self.episode_id = str(uuid4())
        self.day = 1
        self.done = False
        self.harvested = False
        self.harvest_day: Optional[int] = None
        self.last_action_result = "Episode initialized."
        self.cumulative_cost = 0.0
        self.total_irrigation_mm = 0.0
        self.mulch_days_remaining = 0
        self._task_easy = IrrigationTask()
        self._task_medium = MultiStressTask()
        self._task_hard = FullSeasonTask()
        self.task = self._resolve_task(task_name, crop_choice)

        self.weather = WeatherModel(self.task.climate_zone, self.seed + 11)
        self.soil = SoilModel()
        self.plant = PlantModel(self.task.crop)
        self.pest = PestModel(seed=self.seed + 17)
        self.market = MarketModel(self.task.crop, seed=self.seed + 23)
        self.grader = self._resolve_grader(task_name)
        self.history = EpisodeHistory(task_name=self.task.name, seed=self.seed, crop=self.task.crop)
        self._prev_biomass = self.plant.biomass
        self.current_weather = self.weather.step(self.day)
        self.current_price = self.market.step(self.day)

    def reset(self) -> StepResponse:
        self.day = 1
        self.done = False
        self.harvested = False
        self.harvest_day = None
        self.last_action_result = "Season start."
        self.cumulative_cost = 0.0
        self.total_irrigation_mm = 0.0
        self.mulch_days_remaining = 0
        self.weather = WeatherModel(self.task.climate_zone, self.seed + 11)
        self.soil = SoilModel()
        self.plant = PlantModel(self.task.crop)
        self.pest = PestModel(seed=self.seed + 17)
        self.market = MarketModel(self.task.crop, seed=self.seed + 23)
        self.history = EpisodeHistory(task_name=self.task.name, seed=self.seed, crop=self.task.crop)
        self._prev_biomass = self.plant.biomass
        self.current_weather = self.weather.step(self.day)
        self.current_price = self.market.step(self.day)
        obs = self._build_observation()
        return StepResponse(
            observation=obs,
            reward=CropReward(total=0.0, components=RewardComponents(**{k: 0.0 for k in RewardComponents.model_fields})),
            done=False,
            info={"episode_id": self.episode_id},
        )

    def step(self, action: CropAction) -> StepResponse:
        if self.done:
            obs = self._build_observation()
            return StepResponse(
                observation=obs,
                reward=CropReward(total=0.0, components=RewardComponents(**{k: 0.0 for k in RewardComponents.model_fields})),
                done=True,
                info={"message": "Episode already complete."},
            )

        action = self._sanitize_action(action)
        irrigation_mm, fertilizer, pesticide_rate = self._parse_action_effects(action)
        soil_test_boost = 0.0
        if action.action_type == "soil_test":
            soil_test_boost = 0.02
            self.last_action_result = "Soil test requested."
        elif action.action_type == "mulch":
            self.mulch_days_remaining = 10
            self.last_action_result = "Mulch applied, evaporation reduced."
        elif action.action_type == "harvest":
            if self.day < 90 and self.task.name == "full-season-optimization":
                self.last_action_result = "Early harvest triggered."
            self.harvested = True
            self.harvest_day = self.day
            self.last_action_result = "Harvest completed."
        elif action.action_type == "wait":
            self.last_action_result = "No intervention applied."
        else:
            self.last_action_result = f"Action '{action.action_type}' applied."

        weather_today = self._apply_task_events(self.current_weather.model_copy(deep=True))
        uptake = self.plant.nutrient_uptake()
        soil_res = self.soil.step(
            weather=weather_today,
            irrigation_mm=irrigation_mm,
            fertilizer=fertilizer,
            crop_uptake=uptake,
            mulch_active=self.mulch_days_remaining > 0,
        )
        pest_state = self.pest.step(day=self.day, weather=weather_today, pesticide_rate=pesticide_rate)
        self.plant.pest_stress = pest_state.infestation_pct / 100.0
        crop_state = self.plant.step(weather_today, self.soil)

        price_today = self.current_price
        self._apply_costs(irrigation_mm, fertilizer, pesticide_rate)

        reward = self._compute_reward(action, crop_state, soil_res, pest_state, soil_test_boost)
        self.history.actions.append(action)
        self.history.prices.append(price_today)

        obs = self._build_observation(crop_override=crop_state, pest_override=pest_state)
        self.history.states.append(obs)
        self.history.total_cost = self.cumulative_cost
        self.total_irrigation_mm += irrigation_mm

        if self.mulch_days_remaining > 0:
            self.mulch_days_remaining -= 1

        if self.harvested:
            self.done = True
            self.history.harvest_day = self.harvest_day
            self.history.final_yield_t_ha = self._final_yield_t_ha()
        elif self.day >= self.task.max_steps:
            self.done = True
            self.history.final_yield_t_ha = self._final_yield_t_ha()

        info: Dict[str, Any] = {"episode_id": self.episode_id}
        if self.done:
            info["final_score"] = self.grader.score(self.history)
            info["final_yield_t_ha"] = self.history.final_yield_t_ha
            info["total_cost_usd"] = self.cumulative_cost

        self._prev_biomass = crop_state.biomass_kg_ha
        self.day += 1
        if not self.done:
            self.current_weather = self.weather.step(self.day)
            self.current_price = self.market.step(self.day)

        next_obs = self._build_observation()
        return StepResponse(observation=next_obs, reward=reward, done=self.done, info=info)

    def _resolve_task(self, task_name: str, crop_choice: Optional[str]) -> TaskConfig:
        if task_name == self._task_easy.name:
            t = self._task_easy
            return TaskConfig(name=t.name, max_steps=t.max_steps, crop=t.crop, climate_zone=t.climate_zone, available_actions=t.available_actions)
        if task_name == self._task_medium.name:
            t = self._task_medium
            return TaskConfig(name=t.name, max_steps=t.max_steps, crop=t.crop, climate_zone=t.climate_zone, available_actions=t.available_actions)
        if task_name == self._task_hard.name:
            t = self._task_hard
            crop = crop_choice if crop_choice in t.crop_choices else "corn"
            return TaskConfig(
                name=t.name,
                max_steps=t.max_steps,
                crop=crop,
                climate_zone=t.climate_zone,
                available_actions=t.available_actions,
                water_quota_mm=t.water_quota_mm,
                budget_cap_usd_ha=t.budget_cap_usd_ha,
            )
        raise ValueError(f"Unknown task name: {task_name}")

    def _resolve_grader(self, task_name: str):
        if task_name == self._task_easy.name:
            return IrrigationGrader()
        if task_name == self._task_medium.name:
            return MultiStressGrader()
        return FullSeasonGrader()

    def _sanitize_action(self, action: CropAction) -> CropAction:
        if action.action_type not in self.task.available_actions:
            return CropAction(action_type="wait", parameters={}, reasoning=f"Invalid action '{action.action_type}' for task.")
        if self.task.name == "full-season-optimization" and action.action_type == "harvest" and self.day < 90:
            return CropAction(action_type="wait", parameters={}, reasoning="Harvest is only available on or after day 90.")
        return action

    def _parse_action_effects(self, action: CropAction) -> tuple[float, Dict[str, float], float]:
        irrigation_mm = 0.0
        fertilizer = {"N": 0.0, "P": 0.0, "K": 0.0}
        pesticide_rate = 0.0

        if action.action_type == "irrigate":
            irrigation_mm = _clip(float(action.parameters.get("amount_mm", 20.0)), 5.0, 50.0)
        elif action.action_type == "fertilize_N":
            fertilizer["N"] = _clip(float(action.parameters.get("amount_kg_ha", 30.0)), 10.0, 100.0)
        elif action.action_type == "fertilize_P":
            fertilizer["P"] = _clip(float(action.parameters.get("amount_kg_ha", 15.0)), 5.0, 50.0)
        elif action.action_type == "fertilize_K":
            fertilizer["K"] = _clip(float(action.parameters.get("amount_kg_ha", 15.0)), 5.0, 50.0)
        elif action.action_type in ("apply_pesticide", "apply_fungicide"):
            pesticide_rate = _clip(float(action.parameters.get("rate", 1.0)), 0.2, 2.0)
        return irrigation_mm, fertilizer, pesticide_rate

    def _apply_task_events(self, weather_today):
        if self.task.name == "multi-stress-management":
            if 20 <= self.day <= 27:
                weather_today.rainfall_mm = 0.0
            if self.day >= 35:
                self.pest.infestation_pct = max(18.0, self.pest.infestation_pct)
            if self.day >= 25 and self.soil.nutrients["N"] < 20:
                self.soil.nutrients["N"] = max(8.0, self.soil.nutrients["N"] - 1.0)
        return weather_today

    def _apply_costs(self, irrigation_mm: float, fertilizer: Dict[str, float], pesticide_rate: float) -> None:
        water_cost = irrigation_mm * 0.55
        fert_cost = (fertilizer["N"] + fertilizer["P"] + fertilizer["K"]) * 1.1
        pest_cost = pesticide_rate * 12.0 if pesticide_rate > 0 else 0.0
        self.cumulative_cost += water_cost + fert_cost + pest_cost

    def _compute_reward(
        self,
        action: CropAction,
        crop_state: CropStatusObservation,
        soil_res: Dict[str, float],
        pest_state: PestObservation,
        soil_test_boost: float,
    ) -> CropReward:
        delta_biomass = max(0.0, crop_state.biomass_kg_ha - self._prev_biomass)
        yield_progress = _clip(delta_biomass / 120.0, 0.0, 1.0)

        etc = max(1.0, soil_res.get("etc", 1.0))
        water_use = action.parameters.get("amount_mm", 0.0) if action.action_type == "irrigate" else 0.0
        water_efficiency = _clip(1.0 - abs(float(water_use) - etc) / 45.0, 0.0, 1.0)

        budget_cap = self.task.budget_cap_usd_ha if self.task.name == "full-season-optimization" else 500.0
        cost_efficiency = _clip(1.0 - self.cumulative_cost / max(1.0, budget_cap), 0.0, 1.0)

        stress_mean = (crop_state.stress_water + crop_state.stress_nutrient + crop_state.stress_pest) / 3.0
        stress_avoidance = _clip(1.0 - stress_mean + soil_test_boost, 0.0, 1.0)

        timing_bonus = 0.0
        if action.action_type == "irrigate" and crop_state.stress_water > 0.35:
            timing_bonus = 0.8
        if action.action_type in ("apply_pesticide", "apply_fungicide") and pest_state.pressure_level in ("moderate", "high", "severe"):
            timing_bonus = max(timing_bonus, 0.9)
        if action.action_type == "fertilize_N" and crop_state.growth_stage in ("vegetative", "flowering") and self.soil.nutrients["N"] < 30:
            timing_bonus = max(timing_bonus, 0.85)

        market_timing = 0.0
        if action.action_type == "harvest":
            ref = np.mean(self.history.prices) if self.history.prices else self.current_price
            market_timing = _clip(self.current_price / max(ref, 1.0), 0.0, 1.0)

        total = (
            0.35 * yield_progress
            + 0.20 * water_efficiency
            + 0.15 * cost_efficiency
            + 0.20 * stress_avoidance
            + 0.05 * timing_bonus
            + 0.05 * market_timing
        )

        if crop_state.stress_water > 0.8:
            total -= 0.10
        if crop_state.stress_nutrient > 0.8:
            total -= 0.05
        if action.action_type in ("apply_pesticide", "apply_fungicide") and pest_state.pressure_level == "none":
            total -= 0.15
        if action.action_type == "harvest" and crop_state.maturity_pct < 0.85:
            total -= 0.20
        if action.action_type == "irrigate" and self.total_irrigation_mm > self.task.water_quota_mm:
            total -= 0.10
        components = RewardComponents(
            yield_progress=yield_progress,
            water_efficiency=water_efficiency,
            cost_efficiency=cost_efficiency,
            stress_avoidance=stress_avoidance,
            timing_bonus=timing_bonus,
            market_timing=market_timing,
        )
        return CropReward(total=_clip(total, 0.0, 1.0), components=components)

    def _build_observation(
        self,
        crop_override: Optional[CropStatusObservation] = None,
        pest_override: Optional[PestObservation] = None,
    ) -> CropObservation:
        forecast = self.weather.forecast(self.day, n_days=5)
        weather = WeatherObservation(**self.current_weather.model_dump(), forecast_5day=forecast)
        crop = crop_override if crop_override else self._snapshot_crop()
        pest = pest_override if pest_override else self._snapshot_pest()
        economics = EconomicsObservation(
            commodity_price_usd_t=self.current_price,
            price_forecast_30day=self.market.forecast_30day(self.day),
            water_cost_usd_mm=0.55,
            fertilizer_cost_usd_kg=1.1,
            pesticide_cost_usd_ha=12.0,
            cumulative_cost_usd=self.cumulative_cost,
            budget_remaining=max(0.0, self.task.budget_cap_usd_ha - self.cumulative_cost),
        )
        soil = SoilObservation(
            moisture_pct=self.soil.moisture,
            field_capacity_pct=self.soil.field_capacity,
            wilting_point_pct=self.soil.wilting_point,
            nitrogen_kg_ha=self.soil.nutrients["N"],
            phosphorus_kg_ha=self.soil.nutrients["P"],
            potassium_kg_ha=self.soil.nutrients["K"],
            ph=self.soil.ph,
            ec_ds_m=self.soil.ec_ds_m,
        )
        full_obs = CropObservation(
            day=self.day,
            task_name=self.task.name,
            episode_id=self.episode_id,
            weather=weather,
            soil=soil,
            crop=crop,
            pest=pest,
            economics=economics,
            last_action_result=self.last_action_result,
            available_actions=list(self.task.available_actions),
        )
        if self.task.name == "irrigation-only":
            return self._task_easy.apply_observation_mask(full_obs)
        if self.task.name == "multi-stress-management":
            full_obs.economics.commodity_price_usd_t = 0.0
            full_obs.economics.price_forecast_30day = 0.0
        return full_obs

    def _snapshot_crop(self) -> CropStatusObservation:
        stress_water = self.plant._water_stress(self.soil.moisture, self.soil.wilting_point, self.soil.field_capacity)
        stress_n = self.plant._nutrient_stress(self.soil.nutrients["N"], self.plant.n_optimal)
        stress_p = _clip(self.pest.infestation_pct / 100.0, 0.0, 1.0)
        maturity_pct = _clip(self.plant.thermal_time / self.plant.tt_maturity, 0.0, 1.2)
        days_to_maturity = int(max(0.0, (self.plant.tt_maturity - self.plant.thermal_time) / 12.0))
        return CropStatusObservation(
            growth_stage=self.plant.stage,
            lai=self.plant.lai,
            biomass_kg_ha=self.plant.biomass,
            stress_water=stress_water,
            stress_nutrient=stress_n,
            stress_pest=stress_p,
            canopy_cover_pct=self.plant.canopy_cover_pct,
            days_to_maturity=days_to_maturity,
            maturity_pct=maturity_pct,
        )

    def _snapshot_pest(self) -> PestObservation:
        return PestObservation(
            pressure_level=self.pest._pressure_level(self.pest.infestation_pct),
            identified_pests=self.pest.identified_pests,
            infestation_pct=self.pest.infestation_pct,
        )

    def _final_yield_t_ha(self) -> float:
        y = self.plant.final_yield_t_ha()
        if self.harvest_day and self.harvest_day < 90:
            y *= 0.85
        return float(max(0.0, y))

    def state(self) -> Dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task": self.task.name,
            "seed": self.seed,
            "day": self.day,
            "done": self.done,
            "cumulative_cost_usd": self.cumulative_cost,
            "water_used_mm": self.total_irrigation_mm,
            "harvest_day": self.harvest_day,
        }
