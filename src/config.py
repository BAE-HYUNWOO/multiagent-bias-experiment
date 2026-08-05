from __future__ import annotations

import os
from dataclasses import dataclass, field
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
    return p if p.is_absolute() else (root / p).resolve()


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model_id: str
    model_version: str | None = None
    model_snapshot_date: str | None = None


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
    api_keys: dict[str, str] = field(default_factory=dict)
    provider_workers: dict[str, int] = field(default_factory=dict)
    random_seed: int | None = None
    experiment_type: str = "main"
    run_number: int | None = None

    @property
    def api_key(self) -> str:
        # Backward compatibility with older code.
        return self.api_keys.get("openrouter", "")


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
            provider=str(spec.get("provider", "openrouter")).strip().lower(),
            model_id=str(spec["model_id"]),
            model_version=(str(spec["model_version"]) if spec.get("model_version") is not None else None),
            model_snapshot_date=(str(spec["model_snapshot_date"]) if spec.get("model_snapshot_date") is not None else None),
        )
    return models


def load_experiment_config(config_path: str | Path | None = None) -> ExperimentConfig:
    root = project_root()
    load_dotenv(root / ".env")

    env_config_path = os.getenv("MULTIAGENT_EXPERIMENT_CONFIG", "").strip()
    path = (
        Path(config_path)
        if config_path
        else Path(env_config_path)
        if env_config_path
        else root / "configs" / "experiment.yaml"
    )
    data = _load_yaml(path)

    api_keys = {
        "openrouter": os.getenv("OPENROUTER_API_KEY", "").strip(),
        "openai": os.getenv("OPENAI_API_KEY", "").strip(),
        "gemini": (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        ),
    }

    provider_workers_raw = data.get("provider_workers", {}) or {}
    provider_workers = {
        "openrouter": int(provider_workers_raw.get("openrouter", 36)),
        "openai": int(provider_workers_raw.get("openai", 10)),
        "gemini": int(provider_workers_raw.get("gemini", 16)),
    }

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
        api_keys=api_keys,
        provider_workers=provider_workers,
        random_seed=(int(data["random_seed"]) if data.get("random_seed") is not None else None),
        experiment_type=str(data.get("experiment_type", "main")),
        run_number=(int(data["run_number"]) if data.get("run_number") is not None else None),
    )


def validate_keys_for_models(cfg: ExperimentConfig, models: list[ModelSpec]) -> None:
    missing = sorted({
        m.provider for m in models
        if not cfg.api_keys.get(m.provider, "")
    })
    if missing:
        env_names = {
            "openrouter": "OPENROUTER_API_KEY",
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY or GOOGLE_API_KEY",
        }
        detail = ", ".join(f"{p} ({env_names.get(p, 'API key')})" for p in missing)
        raise RuntimeError(f"Missing API key(s) for selected providers: {detail}")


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

def validate_provider_keys(
    cfg: ExperimentConfig,
    models: list[ModelSpec],
) -> None:
    """Backward-compatible name expected by scripts/01_run_experiment.py."""
    validate_keys_for_models(cfg, models)

