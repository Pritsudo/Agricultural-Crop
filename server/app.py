from __future__ import annotations

import os
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from models import CropAction, CropObservation, StepResponse
from server.environment import CropAdvisoryEnv

try:
    from openenv import create_app as openenv_create_app  # type: ignore
except Exception:
    openenv_create_app = None


class ResetRequest(BaseModel):
    task: str = "irrigation-only"
    seed: Optional[int] = None
    crop_choice: Optional[str] = None


class ResetResponse(BaseModel):
    env_id: str
    result: StepResponse


class StepRequest(BaseModel):
    env_id: str
    action: CropAction


class StateRequest(BaseModel):
    env_id: str


MAX_CONCURRENT_ENVS = int(os.getenv("MAX_CONCURRENT_ENVS", "32"))
ACTIVE_ENVS: Dict[str, CropAdvisoryEnv] = {}


if openenv_create_app is not None:
    def _openenv_env_factory(task: str = "irrigation-only", seed: Optional[int] = None, crop_choice: Optional[str] = None, **_: object):
        return CropAdvisoryEnv(task_name=task, seed=seed, crop_choice=crop_choice)

    app = openenv_create_app(
        create_env=_openenv_env_factory,
        action_model=CropAction,
        observation_model=CropObservation,
        max_concurrent_envs=MAX_CONCURRENT_ENVS,
    )
else:
    app = FastAPI(title="Crop Advisory OpenEnv Server", version="1.0.0")


def _create_env(task: str, seed: Optional[int], crop_choice: Optional[str]) -> CropAdvisoryEnv:
    if len(ACTIVE_ENVS) >= MAX_CONCURRENT_ENVS:
        raise HTTPException(status_code=429, detail="Maximum concurrent environments reached")
    env = CropAdvisoryEnv(task_name=task, seed=seed, crop_choice=crop_choice)
    ACTIVE_ENVS[env.episode_id] = env
    return env


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "framework": "openenv" if openenv_create_app is not None else "fastapi-fallback",
        "active_envs": len(ACTIVE_ENVS),
    }


@app.get("/tasks")
async def tasks() -> dict:
    return {
        "tasks": [
            {"name": "irrigation-only", "difficulty": "easy", "max_steps": 30},
            {"name": "multi-stress-management", "difficulty": "medium", "max_steps": 60},
            {"name": "full-season-optimization", "difficulty": "hard", "max_steps": 120},
        ]
    }


@app.post("/reset", response_model=ResetResponse)
async def reset(req: ResetRequest) -> ResetResponse:
    env = _create_env(task=req.task, seed=req.seed, crop_choice=req.crop_choice)
    return ResetResponse(env_id=env.episode_id, result=env.reset())


@app.post("/step", response_model=StepResponse)
async def step(req: StepRequest) -> StepResponse:
    env = ACTIVE_ENVS.get(req.env_id)
    if env is None:
        raise HTTPException(status_code=404, detail=f"Environment '{req.env_id}' not found")
    result = env.step(req.action)
    if result.done:
        ACTIVE_ENVS.pop(req.env_id, None)
    return result


@app.post("/state")
async def state(req: StateRequest) -> dict:
    env = ACTIVE_ENVS.get(req.env_id)
    if env is None:
        raise HTTPException(status_code=404, detail=f"Environment '{req.env_id}' not found")
    return env.state()


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    env: Optional[CropAdvisoryEnv] = None
    try:
        while True:
            payload = await websocket.receive_json()
            op = payload.get("op")
            if op == "reset":
                task = payload.get("task", "irrigation-only")
                seed = payload.get("seed")
                crop_choice = payload.get("crop_choice")
                env = _create_env(task=task, seed=seed, crop_choice=crop_choice)
                result = env.reset().model_dump()
                await websocket.send_json({"env_id": env.episode_id, "result": result})
            elif op == "step":
                if env is None:
                    await websocket.send_json({"error": "Call reset first."})
                    continue
                action = CropAction(**payload.get("action", {"action_type": "wait"}))
                result = env.step(action)
                await websocket.send_json(result.model_dump())
                if result.done:
                    ACTIVE_ENVS.pop(env.episode_id, None)
                    env = None
            elif op == "state":
                if env is None:
                    await websocket.send_json({"error": "No active environment"})
                    continue
                await websocket.send_json(env.state())
            else:
                await websocket.send_json({"error": f"Unknown op '{op}'"})
    except WebSocketDisconnect:
        if env is not None:
            ACTIVE_ENVS.pop(env.episode_id, None)


def main() -> None:
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server.app:app", host=host, port=port)


if __name__ == "__main__":
    main()
