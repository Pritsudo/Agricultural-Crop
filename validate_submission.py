from __future__ import annotations

import os
import shutil
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"PASS: {message}")


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compile_file(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    compile(source, str(path), "exec")


def validate_files() -> None:
    required = [
        ROOT / "inference.py",
        ROOT / "openenv.yaml",
        ROOT / "README.md",
        ROOT / "Dockerfile",
        ROOT / "requirements.txt",
        ROOT / "models.py",
        ROOT / "client.py",
        ROOT / "__init__.py",
        ROOT / "server" / "app.py",
        ROOT / "server" / "environment.py",
    ]
    for path in required:
        check(path.exists(), f"{path.relative_to(ROOT)} exists")


def validate_manifest() -> None:
    manifest = load_yaml(ROOT / "openenv.yaml")
    for key in ["name", "version", "description", "entrypoint", "type", "spec_version", "tasks"]:
        check(key in manifest, f"openenv.yaml has '{key}'")
    check(manifest["entrypoint"] == "server.app:app", "entrypoint is server.app:app")
    check(manifest["type"] == "http", "type is http")
    check(str(manifest["spec_version"]) == "1.0", "spec_version is 1.0")
    check(isinstance(manifest["tasks"], list) and len(manifest["tasks"]) >= 3, "at least 3 tasks are defined")
    for task in manifest["tasks"]:
        for key in ["id", "name", "description"]:
            check(key in task, f"task '{task.get('name', task.get('id', 'unknown'))}' has '{key}'")


def validate_inference() -> None:
    text = (ROOT / "inference.py").read_text(encoding="utf-8")
    check("from openai import OpenAI" in text, "inference.py uses OpenAI client")
    check("API_BASE_URL" in text, "inference.py references API_BASE_URL")
    check("MODEL_NAME" in text, "inference.py references MODEL_NAME")
    check("HF_TOKEN" in text, "inference.py references HF_TOKEN")
    check("[START]" in text and "[STEP]" in text and "[END]" in text, "inference.py emits required log markers")


def validate_python_syntax() -> None:
    files = [
        "__init__.py",
        "client.py",
        "models.py",
        "inference.py",
        "validate_submission.py",
        "server/app.py",
        "server/environment.py",
        "server/graders/common.py",
        "server/graders/grader_easy.py",
        "server/graders/grader_medium.py",
        "server/graders/grader_hard.py",
        "server/simulation/weather.py",
        "server/simulation/soil.py",
        "server/simulation/plant.py",
        "server/simulation/pest.py",
        "server/simulation/market.py",
        "server/tasks/task_easy.py",
        "server/tasks/task_medium.py",
        "server/tasks/task_hard.py",
    ]
    for rel in files:
        compile_file(ROOT / rel)
    print("PASS: python syntax check")


def validate_endpoints_static() -> None:
    text = (ROOT / "server" / "app.py").read_text(encoding="utf-8")
    for endpoint in ["/health", "/tasks", "/reset", "/step", "/state", "/ws"]:
        check(endpoint in text, f"server/app.py defines {endpoint}")


def validate_runtime_config() -> None:
    required_vars = ["API_BASE_URL", "MODEL_NAME", "HF_TOKEN"]
    missing = [name for name in required_vars if not os.getenv(name)]
    if missing:
        print(f"WARN: missing env vars for live LLM run: {', '.join(missing)}")
    else:
        print("PASS: required LLM env vars are set")


def validate_docker_available() -> None:
    if shutil.which("docker") is None:
        print("WARN: docker not installed, skipping docker build check")
        return
    print("INFO: docker detected; run `docker build -t crop-advisory-env .` before submission")


def main() -> None:
    validate_files()
    validate_manifest()
    validate_inference()
    validate_python_syntax()
    validate_endpoints_static()
    validate_runtime_config()
    validate_docker_available()
    print("PASS: static pre-submission validation completed")


if __name__ == "__main__":
    main()
