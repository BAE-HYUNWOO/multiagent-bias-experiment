from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML must contain a mapping: {path}")
    return data


def _resolve_path(root: Path, value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return (root / p).resolve()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model_id: str


@dataclass(frozen=True)
class ExperimentConfig:
    root: Path
    split_dir: Path
    output_dir: Path
    prompt_version: str
    system_prompt: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    max_retries: int
    retry_sleep_seconds: float
    response_format_json: bool
    disable_reasoning: bool
    qwen_no_think: bool
    stages: list[str]
    api_key: str


def load_models(config_path: str | Path | None = None) -> dict[str, ModelSpec]:
    root = project_root()
    path = Path(config_path) if config_path else root / "configs" / "models.yaml"
    data = _load_yaml(path)
    raw_models = data.get("models", {})
    if not isinstance(raw_models, dict) or not raw_models:
        raise ValueError("models.yaml must define a non-empty 'models' mapping.")

    models: dict[str, ModelSpec] = {}
    for name, spec in raw_models.items():
        if not isinstance(spec, dict):
            raise ValueError(f"Invalid model spec for {name}")
        models[str(name)] = ModelSpec(
            name=str(name),
            provider=str(spec.get("provider", "openrouter")),
            model_id=str(spec["model_id"]),
        )
    return models


def load_experiment_config(config_path: str | Path | None = None) -> ExperimentConfig:
    root = project_root()
    load_dotenv(root / ".env")

    path = Path(config_path) if config_path else root / "configs" / "experiment.yaml"
    data = _load_yaml(path)

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. Copy .env.example to .env and paste your key."
        )

    return ExperimentConfig(
        root=root,
        split_dir=_resolve_path(root, data.get("split_dir", "data/splits")),
        output_dir=_resolve_path(root, data.get("output_dir", "outputs/runs")),
        prompt_version=str(data.get("prompt_version", "compact_v4_single_question_no_changed")),
        system_prompt=str(data.get("system_prompt", "JSON only. Pick A/B/C.")),
        temperature=float(data.get("temperature", 0)),
        max_tokens=int(data.get("max_tokens", 512)),
        timeout_seconds=int(data.get("timeout_seconds", 120)),
        max_retries=int(data.get("max_retries", 3)),
        retry_sleep_seconds=float(data.get("retry_sleep_seconds", 2)),
        response_format_json=bool(data.get("response_format_json", True)),
        disable_reasoning=bool(data.get("disable_reasoning", True)),
        qwen_no_think=bool(data.get("qwen_no_think", True)),
        stages=list(data.get("stages", [])),
        api_key=api_key,
    )


def select_models(models: dict[str, ModelSpec], selection: str) -> list[ModelSpec]:
    selection = selection.strip()
    if selection.lower() == "all":
        return list(models.values())

    names = [x.strip() for x in selection.split(",") if x.strip()]
    missing = [x for x in names if x not in models]
    if missing:
        valid = ", ".join(models.keys())
        raise KeyError(f"Unknown model(s): {missing}. Valid models: {valid}")
    return [models[x] for x in names]
