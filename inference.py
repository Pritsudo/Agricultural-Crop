from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import subprocess
import sys
import time
from contextlib import suppress
from typing import Optional

import httpx
from openai import OpenAI
from dotenv import load_dotenv

from client import CropAdvisoryEnvClient
from models import CropAction
from server.graders.common import strictly_bounded_score

load_dotenv()


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
HF_TOKEN = os.getenv("API_KEY", "") or os.getenv("HF_TOKEN", "")
SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:7860")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME", "crop-advisory-env:latest")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
INFERENCE_DEBUG = os.getenv("INFERENCE_DEBUG", "").lower() in {"1", "true", "yes", "on"}
TASKS = ["irrigation-only", "multi-stress-management", "full-season-optimization"]
MAX_STEPS = {"irrigation-only": 30, "multi-stress-management": 60, "full-season-optimization": 120}

SYSTEM_PROMPT = """You are an expert agronomist advising a farmer for maximum crop yield and profit.
At each day step you receive:
- Current weather and 5-day forecast
- Soil moisture and nutrient levels
- Crop growth stage and stress indicators
- Pest pressure readings
- Market prices and cost budget
You must output a single JSON action:
{"action_type":"<one of the available actions>","parameters":{},"reasoning":"<brief agronomic justification>"}
Rules:
- Irrigate when soil moisture < 50% of field capacity
- Apply N in vegetative/flowering when N < 30 kg/ha
- Spray pesticide only when pest pressure is moderate or higher
- Harvest near maturity and favorable market timing
- Never exceed daily irrigation of 40mm
Output constraints:
- Return ONLY valid JSON (no markdown, no prose).
- action_type must be in available_actions.
"""


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error={err}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: list[float]) -> None:
    r = ",".join(f"{v:.2f}" for v in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.6f} rewards={r}", flush=True)


def debug_log(message: str) -> None:
    if INFERENCE_DEBUG:
        print(f"[DEBUG] {message}", file=sys.stderr, flush=True)


def build_prompt(obs) -> str:
    return f"""
Day {obs.day} | Stage: {obs.crop.growth_stage} | Maturity: {obs.crop.maturity_pct:.0%}
Weather: {obs.weather.temperature_c:.1f}C, Rain: {obs.weather.rainfall_mm:.1f}mm
Soil moisture: {obs.soil.moisture_pct:.1f}% (FC={obs.soil.field_capacity_pct:.1f}%)
Water stress: {obs.crop.stress_water:.2f} | Pest: {obs.pest.pressure_level}
N={obs.soil.nitrogen_kg_ha:.0f} kg/ha | Market: ${obs.economics.commodity_price_usd_t:.0f}/t
Budget remaining: ${obs.economics.budget_remaining:.0f}/ha
Available actions: {obs.available_actions}
Output JSON only: {{action_type, parameters, reasoning}}
""".strip()


def heuristic_action(obs) -> CropAction:
    if "harvest" in obs.available_actions and obs.crop.maturity_pct >= 0.95:
        return CropAction(action_type="harvest")
    if "irrigate" in obs.available_actions and obs.soil.moisture_pct < 0.5 * obs.soil.field_capacity_pct:
        return CropAction(action_type="irrigate", parameters={"amount_mm": 25.0})
    if "fertilize_N" in obs.available_actions and obs.soil.nitrogen_kg_ha < 28 and obs.crop.growth_stage in ("vegetative", "flowering"):
        return CropAction(action_type="fertilize_N", parameters={"amount_kg_ha": 40.0})
    if "apply_pesticide" in obs.available_actions and obs.pest.pressure_level in ("moderate", "high", "severe"):
        return CropAction(action_type="apply_pesticide", parameters={"product": "pyrethroid", "rate": 1.0})
    return CropAction(action_type="wait")


def parse_action_json(raw: str) -> CropAction:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        txt = txt.replace("json", "", 1).strip()
    try:
        return CropAction(**json.loads(txt))
    except Exception:
        match = re.search(r"\{.*\}", txt, re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in model output")
        return CropAction(**json.loads(match.group(0)))


def normalize_action(obs, action: CropAction) -> CropAction:
    if action.action_type not in obs.available_actions:
        return CropAction(action_type="wait", reasoning="Invalid action for this task.")

    if action.action_type == "irrigate":
        amount = float(action.parameters.get("amount_mm", 25.0))
        amount = max(5.0, min(40.0, amount))
        return CropAction(action_type="irrigate", parameters={"amount_mm": amount}, reasoning=action.reasoning)

    if action.action_type == "fertilize_N":
        amount = float(action.parameters.get("amount_kg_ha", 35.0))
        amount = max(10.0, min(100.0, amount))
        return CropAction(action_type="fertilize_N", parameters={"amount_kg_ha": amount}, reasoning=action.reasoning)

    if action.action_type == "fertilize_P":
        amount = float(action.parameters.get("amount_kg_ha", 15.0))
        amount = max(5.0, min(50.0, amount))
        return CropAction(action_type="fertilize_P", parameters={"amount_kg_ha": amount}, reasoning=action.reasoning)

    if action.action_type == "fertilize_K":
        amount = float(action.parameters.get("amount_kg_ha", 15.0))
        amount = max(5.0, min(50.0, amount))
        return CropAction(action_type="fertilize_K", parameters={"amount_kg_ha": amount}, reasoning=action.reasoning)

    if action.action_type in ("apply_pesticide", "apply_fungicide"):
        if obs.pest.pressure_level in ("none", "low"):
            return CropAction(action_type="wait", reasoning="Low pressure; avoid unnecessary spray.")
        rate = float(action.parameters.get("rate", 1.0))
        rate = max(0.2, min(2.0, rate))
        return CropAction(
            action_type=action.action_type,
            parameters={"product": action.parameters.get("product", "default"), "rate": rate},
            reasoning=action.reasoning,
        )

    if action.action_type == "harvest":
        if obs.crop.maturity_pct < 0.85:
            return CropAction(action_type="wait", reasoning="Too early to harvest.")
        return CropAction(action_type="harvest", parameters={}, reasoning=action.reasoning)

    return CropAction(action_type=action.action_type, parameters={}, reasoning=action.reasoning)


def _healthcheck_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        response = httpx.get(f"{url.rstrip('/')}/health", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def _start_local_server_if_needed() -> Optional[subprocess.Popen]:
    if _healthcheck_ok(SERVER_URL):
        return None

    host = "127.0.0.1"
    port = 7860
    if _port_open(host, port):
        raise RuntimeError(
            f"Port {port} is already in use, but {SERVER_URL}/health is not responding correctly."
        )

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server.app:app",
            "--host",
            host,
            "--port",
            str(port),
            "--workers",
            "1",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    deadline = time.time() + 25.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("Local environment server exited before becoming ready.")
        if _healthcheck_ok(SERVER_URL):
            return proc
        time.sleep(0.5)

    with suppress(Exception):
        proc.terminate()
    raise RuntimeError(f"Timed out waiting for local environment server at {SERVER_URL}.")


def _stop_local_server(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    if proc.poll() is not None:
        return
    with suppress(Exception):
        proc.terminate()
        proc.wait(timeout=10)
    if proc.poll() is None:
        with suppress(Exception):
            proc.kill()


async def run_task(task_name: str, client: Optional[OpenAI]) -> float:
    log_start(task_name, "crop-advisory-env", MODEL_NAME if client else "heuristic-baseline")
    env = await CropAdvisoryEnvClient.from_docker_image(LOCAL_IMAGE_NAME, task=task_name, base_url=SERVER_URL)
    rewards = []
    steps = 0
    final_score = strictly_bounded_score(0.0)
    final_result = None
    try:
        result = await env.reset()
        for step in range(1, MAX_STEPS[task_name] + 1):
            if result.done:
                break
            obs = result.observation
            if client:
                prompt = build_prompt(obs)
                try:
                    debug_log(f"task={task_name} step={step} source=llm.request model={MODEL_NAME}")
                    response = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.0,
                        max_tokens=200,
                    )
                    raw = (response.choices[0].message.content or "").strip()
                    debug_log(f"task={task_name} step={step} source=llm.response content={raw[:300]!r}")
                    action = normalize_action(obs, parse_action_json(raw))
                    debug_log(f"task={task_name} step={step} source=llm.parsed action={action.action_type}")
                except Exception as exc:
                    debug_log(f"task={task_name} step={step} source=fallback reason={type(exc).__name__}: {exc}")
                    action = heuristic_action(obs)
                    debug_log(f"task={task_name} step={step} source=heuristic action={action.action_type}")
            else:
                action = heuristic_action(obs)
                debug_log(f"task={task_name} step={step} source=heuristic-only action={action.action_type}")

            result = await env.step(action)
            rewards.append(result.reward.total)
            steps = step
            final_result = result
            log_step(step, action.action_type, result.reward.total, result.done, None)

            if result.done:
                raw_score = result.info.get("final_score", 0.0)
                try:
                    final_score = strictly_bounded_score(float(raw_score))
                except (TypeError, ValueError):
                    final_score = strictly_bounded_score(0.0)
                break

        if final_result is None and result.done:
            final_result = result
            raw_score = result.info.get("final_score", 0.0)
            try:
                final_score = strictly_bounded_score(float(raw_score))
            except (TypeError, ValueError):
                final_score = strictly_bounded_score(0.0)

        success = final_score > 0.0
        log_end(success, steps, final_score, rewards)
        return final_score
    finally:
        await env.close()


async def main() -> None:
    use_llm = LLM_PROVIDER != "none"
    if use_llm and not HF_TOKEN:
        raise RuntimeError("HF_TOKEN must be set for model-backed inference.")
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN) if use_llm else None
    server_proc = None
    try:
        server_proc = _start_local_server_if_needed()
        for task in TASKS:
            await run_task(task, client)
    finally:
        _stop_local_server(server_proc)


if __name__ == "__main__":
    asyncio.run(main())
