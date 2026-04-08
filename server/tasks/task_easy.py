from __future__ import annotations

from dataclasses import dataclass

from models import (
    CropObservation,
    CropStatusObservation,
    EconomicsObservation,
    PestObservation,
    SoilObservation,
)


@dataclass
class IrrigationTask:
    name: str = "irrigation-only"
    max_steps: int = 30
    crop: str = "wheat"
    climate_zone: str = "mediterranean"
    available_actions: tuple[str, ...] = ("irrigate", "wait")

    def apply_observation_mask(self, full_obs: CropObservation) -> CropObservation:
        return CropObservation(
            day=full_obs.day,
            task_name=self.name,
            episode_id=full_obs.episode_id,
            weather=full_obs.weather,
            soil=SoilObservation(
                moisture_pct=full_obs.soil.moisture_pct,
                field_capacity_pct=full_obs.soil.field_capacity_pct,
                wilting_point_pct=full_obs.soil.wilting_point_pct,
                ph=full_obs.soil.ph,
                ec_ds_m=full_obs.soil.ec_ds_m,
            ),
            crop=CropStatusObservation(
                growth_stage=full_obs.crop.growth_stage,
                stress_water=full_obs.crop.stress_water,
                lai=full_obs.crop.lai,
                biomass_kg_ha=full_obs.crop.biomass_kg_ha,
                canopy_cover_pct=full_obs.crop.canopy_cover_pct,
                days_to_maturity=full_obs.crop.days_to_maturity,
                maturity_pct=full_obs.crop.maturity_pct,
            ),
            pest=PestObservation(),
            economics=EconomicsObservation(
                commodity_price_usd_t=0.0,
                price_forecast_30day=0.0,
                water_cost_usd_mm=full_obs.economics.water_cost_usd_mm,
                fertilizer_cost_usd_kg=0.0,
                pesticide_cost_usd_ha=0.0,
                cumulative_cost_usd=full_obs.economics.cumulative_cost_usd,
                budget_remaining=full_obs.economics.budget_remaining,
            ),
            last_action_result=full_obs.last_action_result,
            available_actions=list(self.available_actions),
        )
