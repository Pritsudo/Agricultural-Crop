FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY __init__.py ./
COPY models.py ./
COPY client.py ./
COPY .env ./
COPY inference.py ./
COPY openenv.yaml ./
COPY README.md ./
COPY pyproject.toml ./
COPY uv.lock ./
COPY server/ ./server/

EXPOSE 7860
ENV PYTHONPATH=/app
ENV MAX_CONCURRENT_ENVS=32

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
