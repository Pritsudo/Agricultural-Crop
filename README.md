---
title: Agricultural Crop
emoji: ⚡
colorFrom: indigo
colorTo: green
sdk: docker
pinned: false
license: gpl-3.0
short_description: An agent manages a crop season
---

# Agricultural Crop Advisory Agent

Agricultural Crop Advisory Agent is an OpenEnv-style decision-making environment for precision agriculture. An agent manages a crop season day by day by choosing irrigation, fertilization, crop protection, and harvest actions while facing uncertain weather, pest pressure, nutrient depletion, and market price movement.

## Environment Description And Motivation

The environment is designed to model a realistic farm-management loop rather than a toy control problem. In real crop production, good decisions depend on balancing biological growth, input costs, water limits, pest outbreaks, and harvest timing. That makes agriculture a strong fit for long-horizon sequential decision making and a useful benchmark for LLM agents or RL policies that need to reason under uncertainty.

This environment focuses on:

- agronomic decision quality over a growing season
- stochastic weather and pest dynamics
- resource efficiency under budget and water constraints
- structured observations and actions that map to plausible farm interventions

## Repository Layout

```text
agricultural_crop/
|-- .dockerignore
|-- __init__.py
|-- client.py
|-- models.py
|-- inference.py
|-- openenv.yaml
|-- pyproject.toml
|-- README.md
|-- requirements.txt
|-- Dockerfile
|-- server/
    |-- app.py
    |-- environment.py
    |-- graders/
    |-- simulation/
    `-- tasks/
```

## Action Space

The environment uses a structured action object defined in `models.py`:

```json
{
  "action_type": "irrigate",
  "parameters": {
    "amount_mm": 25.0
  },
  "reasoning": "Soil moisture is below target."
}
```

Available action types across tasks:

- `wait`
- `irrigate`
- `fertilize_N`
- `fertilize_P`
- `fertilize_K`
- `apply_pesticide`
- `apply_fungicide`
- `mulch`
- `soil_test`
- `harvest`

Notes:

- not every task exposes every action
- some actions use bounded numeric parameters such as irrigation amount or fertilizer rate
- invalid actions are sanitized to `wait`

## Observation Space

The environment returns a structured observation object defined in `models.py`. Each step includes:

- episode metadata
  - `day`
  - `task_name`
  - `episode_id`
- weather
  - current temperature, rainfall, humidity, solar radiation, wind speed
  - 5-day forecast
- soil
  - moisture
  - field capacity
  - wilting point
  - N, P, K
  - pH and EC
- crop state
  - growth stage
  - LAI
  - biomass
  - water, nutrient, and pest stress
  - canopy cover
  - days to maturity
  - maturity percent
- pest state
  - pressure level
  - identified pests
  - infestation percent
- economics
  - commodity price
  - price forecast
  - cumulative cost
  - remaining budget
- valid actions for the current task

## Reward Structure

The reward is a weighted combination of:

- `yield_progress`
- `water_efficiency`
- `cost_efficiency`
- `stress_avoidance`
- `timing_bonus`
- `market_timing`

The final daily reward is clipped to `[0.0, 1.0]`. Extra penalties apply for severe crop stress, unnecessary spraying, premature harvest, and exceeding water quota.

## Tasks

### `irrigation-only`

- difficulty: easy
- horizon: 30 days
- goal: manage water only for a single crop
- actions exposed: `irrigate`, `wait`

### `multi-stress-management`

- difficulty: medium
- horizon: 60 days
- goal: handle drought, nutrient deficiency, and pest pressure together
- actions exposed: irrigation, fertilization, pest control, mulch, soil test, wait

### `full-season-optimization`

- difficulty: hard
- horizon: 120 days
- goal: optimize the full season under market timing, budget, and water-quota constraints
- actions exposed: full action set including `harvest`

## Setup

Install Python dependencies:

```bash
pip install -r requirements.txt
pip install openenv-core
```

## Usage

Run the environment server locally:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

Check that it is up:

```bash
curl http://localhost:7860/health
```

Run the baseline inference client:

```bash
python inference.py
```

Build the container image from the server directory:

```bash
docker build -t crop-advisory-env:latest .
```

## Hugging Face Spaces Deployment

Deploy this project as a Hugging Face Docker Space.

1. Create a new Hugging Face Space.
2. Select `Docker` as the Space SDK.
3. Push this repository to the Space.
4. In the Space settings, add the `openenv` tag.
5. Set the app port to `7860`.
6. Add the required secrets and variables listed below.
7. Wait for the image build to finish, then verify `/health` and `/reset`.

Recommended Space settings:

- SDK: `Docker`
- App Port: `7860`
- Hardware: CPU basic is sufficient for validation

After deploy, confirm the Space is live:

```bash
curl https://<your-space-subdomain>.hf.space/health
curl -X POST https://<your-space-subdomain>.hf.space/reset -H "Content-Type: application/json" -d "{}"
```

## API

Primary endpoints exposed by `server/app.py`:

- `GET /health`
- `GET /tasks`
- `POST /reset`
- `POST /step`
- `POST /state`
- `WS /ws`

Example reset request:

```json
{
  "task": "irrigation-only",
  "seed": 123
}
```

Example reset response shape:

```json
{
  "env_id": "episode-id",
  "result": {
    "observation": {
      "day": 1,
      "task_name": "irrigation-only",
      "available_actions": ["irrigate", "wait"]
    },
    "reward": {
      "total": 0.0
    },
    "done": false,
    "info": {
      "episode_id": "episode-id"
    }
  }
}
```

Example step request:

```json
{
  "env_id": "episode-id",
  "action": {
    "action_type": "irrigate",
    "parameters": {
      "amount_mm": 25.0
    },
    "reasoning": "Soil moisture is low."
  }
}
```

Example step response shape:

```json
{
  "observation": {
    "day": 2,
    "task_name": "irrigation-only"
  },
  "reward": {
    "total": 0.58
  },
  "done": false,
  "info": {
    "episode_id": "episode-id"
  }
}
```

## Inference Configuration

`inference.py` supports an OpenAI-compatible endpoint and can also fall back to a heuristic baseline.

Required environment variables for hackathon submission:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`
- `LOCAL_IMAGE_NAME`

Optional local/runtime variables:

- `SERVER_URL`
- `LLM_PROVIDER`

Example configuration:

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="<your_hf_token>"
export LOCAL_IMAGE_NAME="crop-advisory-env:latest"
```

To run heuristic-only mode:

```bash
export LLM_PROVIDER=none
python inference.py
```

## Baseline Scores

Observed baseline results from the included inference loop. These values should be interpreted as final task grader scores returned in `result.info["final_score"]` and emitted in the `[END] score=...` line, not as average dense reward.

| Task | Difficulty | Score |
|---|---|---:|
| `irrigation-only` | easy | `0.4147` |
| `multi-stress-management` | medium | `0.2333` |
| `full-season-optimization` | hard | `0.1000` |

These scores came from the project's sample run output and represent normalized final scores in the `[0.0, 1.0]` range.

## Validation

Run the local OpenEnv validation before submitting:

```bash
openenv validate
```

Example pre-submission validator command against a deployed HF Space:

```bash
curl -fsSL https://raw.githubusercontent.com/<owner>/<repo>/main/scripts/validate-submission.sh | bash -s -- https://<your-space-subdomain>.hf.space .
```

Local validation flow:

```bash
docker build -t crop-advisory-env:latest .
docker run -p 7860:7860 crop-advisory-env:latest
python inference.py
```

## Key Files

- `models.py`: action, observation, reward, and response schemas
- `client.py`: OpenEnv-compatible client wrapper
- `server/environment.py`: core crop simulator
- `server/app.py`: API and OpenEnv app entrypoint
- `server/tasks/`: task definitions
- `server/simulation/`: weather, soil, crop, pest, and market models
- `server/graders/`: end-of-episode scoring logic
