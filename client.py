from __future__ import annotations

from typing import Optional

import httpx

from models import CropAction, StepResponse

try:
    from openenv import EnvClient as OpenEnvClient  # type: ignore
except Exception:
    OpenEnvClient = None


class CropAdvisoryEnvClient:
    def __init__(
        self,
        base_url: str = "http://localhost:7860",
        task: str = "irrigation-only",
        seed: Optional[int] = None,
        openenv_env: Optional[object] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.task = task
        self.seed = seed
        self.env_id: Optional[str] = None
        self._client = httpx.AsyncClient(timeout=30.0) if openenv_env is None else None
        self._openenv_env = openenv_env

    @classmethod
    async def from_docker_image(
        cls,
        image_name: str,
        task: str = "irrigation-only",
        base_url: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> "CropAdvisoryEnvClient":
        if OpenEnvClient is not None:
            try:
                openenv_env = await OpenEnvClient.from_docker_image(image_name=image_name, task=task)  # type: ignore[attr-defined]
                return cls(base_url=base_url or "http://localhost:7860", task=task, seed=seed, openenv_env=openenv_env)
            except Exception:
                pass
        _ = image_name
        return cls(base_url=base_url or "http://localhost:7860", task=task, seed=seed)

    async def reset(self) -> StepResponse:
        if self._openenv_env is not None:
            result = await self._openenv_env.reset()
            return StepResponse.model_validate(result.model_dump() if hasattr(result, "model_dump") else result)

        payload = {"task": self.task, "seed": self.seed}
        resp = await self._client.post(f"{self.base_url}/reset", json=payload)  # type: ignore[union-attr]
        resp.raise_for_status()
        data = resp.json()
        self.env_id = data["env_id"]
        return StepResponse.model_validate(data["result"])

    async def step(self, action: CropAction) -> StepResponse:
        if self._openenv_env is not None:
            result = await self._openenv_env.step(action.model_dump())
            return StepResponse.model_validate(result.model_dump() if hasattr(result, "model_dump") else result)

        if not self.env_id:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        payload = {"env_id": self.env_id, "action": action.model_dump()}
        resp = await self._client.post(f"{self.base_url}/step", json=payload)  # type: ignore[union-attr]
        resp.raise_for_status()
        return StepResponse.model_validate(resp.json())

    async def state(self) -> dict:
        if self._openenv_env is not None:
            if hasattr(self._openenv_env, "state"):
                result = await self._openenv_env.state()
                return result.model_dump() if hasattr(result, "model_dump") else result
            return {}

        if not self.env_id:
            raise RuntimeError("Environment not initialized. Call reset() first.")
        resp = await self._client.post(f"{self.base_url}/state", json={"env_id": self.env_id})  # type: ignore[union-attr]
        resp.raise_for_status()
        return resp.json()

    async def close(self) -> None:
        if self._openenv_env is not None:
            if hasattr(self._openenv_env, "close"):
                await self._openenv_env.close()
            return
        await self._client.aclose()  # type: ignore[union-attr]

    async def __aenter__(self) -> "CropAdvisoryEnvClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.close()
