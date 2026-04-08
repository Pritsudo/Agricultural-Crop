from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class WeatherDay(BaseModel):
    temperature_c: float
    rainfall_mm: float
    humidity_pct: float
    solar_radiation_mj: float
    wind_speed_ms: float


class WeatherObservation(WeatherDay):
    forecast_5day: List[WeatherDay] = Field(default_factory=list)


class SoilObservation(BaseModel):
    moisture_pct: float
    field_capacity_pct: float
    wilting_point_pct: float
    nitrogen_kg_ha: float = 0.0
    phosphorus_kg_ha: float = 0.0
    potassium_kg_ha: float = 0.0
    ph: float = 6.5
    ec_ds_m: float = 1.1


class CropStatusObservation(BaseModel):
    growth_stage: str = "seedling"
    lai: float = 0.2
    biomass_kg_ha: float = 0.0
    stress_water: float = 0.0
    stress_nutrient: float = 0.0
    stress_pest: float = 0.0
    canopy_cover_pct: float = 5.0
    days_to_maturity: int = 120
    maturity_pct: float = 0.0


class PestObservation(BaseModel):
    pressure_level: Literal["none", "low", "moderate", "high", "severe"] = "none"
    identified_pests: List[str] = Field(default_factory=list)
    infestation_pct: float = 0.0


class EconomicsObservation(BaseModel):
    commodity_price_usd_t: float
    price_forecast_30day: float
    water_cost_usd_mm: float
    fertilizer_cost_usd_kg: float
    pesticide_cost_usd_ha: float
    cumulative_cost_usd: float
    budget_remaining: float = 0.0


class CropObservation(BaseModel):
    day: int
    task_name: str
    episode_id: str
    weather: WeatherObservation
    soil: SoilObservation
    crop: CropStatusObservation
    pest: PestObservation
    economics: EconomicsObservation
    last_action_result: str = ""
    available_actions: List[str] = Field(default_factory=list)


class CropAction(BaseModel):
    action_type: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    reasoning: Optional[str] = None


class RewardComponents(BaseModel):
    yield_progress: float
    water_efficiency: float
    cost_efficiency: float
    stress_avoidance: float
    timing_bonus: float
    market_timing: float


class CropReward(BaseModel):
    total: float
    components: RewardComponents


class StepResponse(BaseModel):
    observation: CropObservation
    reward: CropReward
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
