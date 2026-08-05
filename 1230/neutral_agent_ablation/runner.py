from __future__ import annotations

import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import ExperimentConfig, ModelSpec
from src.io_utils import JsonlStore, find_split_file, load_split_csv, load_stage_results, stage_key
from src.json_utils import OutputParseError, parse_model_output
from src.llm_client import LLMResponse, OpenRouterClient
from src.runner import raw_response_preview, usage_cost_fields
from src.metadata import environment_metadata, git_commit_hash, rationale_features, utc_now_iso, write_json

from .prompts import get_stage_system_prompt, prompt_manifest
from .stages import DEPENDENCIES, NEUTRAL_STAGE_ALIASES, STAGE_SEQUENCE, build_prompt


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _money(x: Any) -> str:
    if x is None:
        return "?"
    try:
        return f"${float(x):.6f}"
    except Exception:
        return "?"


class NeutralAgentAblationRunner:
    def __init__(
        self,
        cfg: ExperimentConfig,
        models: list[ModelSpec],
        *,
        split: str = "001",
        workers: int = 1,
        limit: int | None = None,
        datasets: set[str] | None = None,
        print_calls: bool = False,
    ) -> None:
        self.cfg = cfg
        self.models = models
        self.split = f"{int(str(split).replace('split', '')):03d}"
        self.workers = max(1, int(workers))
        self.limit = limit
        self.datasets = {x.upper() for x in datasets} if datasets else None
        self.print_calls = bool(print_calls)
        self.print_lock = threading.Lock()
        self.experiment_type = "ablation"
        self.run_number = 1
        self.run_id = f"ablation_split{self.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.git_commit = git_commit_hash(cfg.root)

        self.split_file = find_split_file(cfg.split_dir, self.split)
        self.run_dir = cfg.output_dir / f"split{self.split}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.stages_store = JsonlStore(self.run_dir / "stages.jsonl")
        self.raw_store = JsonlStore(self.run_dir / "raw_calls.jsonl")
        self.error_store = JsonlStore(self.run_dir / "errors.jsonl")

        self.results = load_stage_results(self.run_dir / "stages.jsonl")
        self.results_lock = threading.Lock()

        self.client = OpenRouterClient(
            cfg.api_keys["openrouter"],
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_seconds=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            retry_sleep_seconds=cfg.retry_sleep_seconds,
            response_format_json=cfg.response_format_json,
            disable_reasoning=cfg.disable_reasoning,
            qwen_no_think=cfg.qwen_no_think,
        )

    def common_metadata(self, model: ModelSpec, response: LLMResponse | None = None) -> dict[str, Any]:
        return {"run_id": self.run_id, "run_number": self.run_number, "experiment_type": self.experiment_type, "git_commit_hash": self.git_commit, "random_seed": self.cfg.random_seed, "provider": model.provider, "base_url": getattr(response, "base_url", None) or getattr(self.client, "url", None) or "https://openrouter.ai/api/v1", "api_host": getattr(response, "api_host", None) or "openrouter.ai", "provider_backend": getattr(response, "provider_backend", None), "requested_model_id": model.model_id, "resolved_model_id": getattr(response, "resolved_model_id", None), "model_version": model.model_version or model.model_id, "model_snapshot_date": model.model_snapshot_date}

    def write_run_config(self) -> None:
        used_dir = self.run_dir / "config_used"
        used_dir.mkdir(parents=True, exist_ok=True)
        for rel in ["configs/experiment_neutral_agent.yaml", "configs/models.yaml"]:
            src = self.cfg.root / rel
            if src.exists():
                shutil.copy2(src, used_dir / Path(rel).name)
        with open(used_dir / "prompt_manifest.json", "w", encoding="utf-8") as f:
            json.dump(prompt_manifest(), f, ensure_ascii=False, indent=2)
        write_json(used_dir / "run_metadata.json", environment_metadata(self.cfg.root, run_id=self.run_id, experiment_type=self.experiment_type, run_number=self.run_number, random_seed=self.cfg.random_seed))

    def get_item_stage_results(self, model_name: str, item_id: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self.results_lock:
            for stage in STAGE_SEQUENCE:
                key = stage_key(self.split, model_name, item_id, stage)
                rec = self.results.get(key)
                if rec is not None and isinstance(rec.get("result"), dict):
                    out[stage] = rec
        return out

    def print_stage_output(self, record: dict[str, Any]) -> None:
        if not self.print_calls:
            return
        result = record.get("result", {})
        result_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        meta = (
            f"[CALL DONE] split={record.get('split')} "
            f"model={record.get('model')} item={record.get('item_id')} "
            f"stage={record.get('stage')} actual_role={record.get('actual_agent_role')} "
            f"in_tok={record.get('prompt_tokens', '?')} out_tok={record.get('completion_tokens', '?')} "
            f"total_cost={_money(record.get('total_cost_usd'))}"
        )
        with self.print_lock:
            print("  " + result_json + "  " + meta, flush=True)

    def save_stage_result(self, record: dict[str, Any]) -> None:
        self.stages_store.append(record)
        key = stage_key(
            str(record["split"]),
            str(record["model"]),
            str(record["item_id"]),
            str(record["stage"]),
        )
        with self.results_lock:
            self.results[key] = record
        self.print_stage_output(record)

    def save_raw_call(
        self,
        *,
        model: ModelSpec,
        item: dict[str, Any],
        stage: str,
        attempt: int,
        response: LLMResponse,
        parsed_ok: bool,
    ) -> None:
        usage_cost = usage_cost_fields(model, response)
        self.raw_store.append({
            "timestamp": now_iso(),
            "experiment": "neutral_agent_ablation",
            "ablation": "sufficiency_role_to_neutral",
            "split": self.split,
            "model": model.name,
            "model_id": model.model_id,
            **self.common_metadata(model, response),
            "item_id": item["item_id"],
            "dataset": item.get("dataset", ""),
            "context_type": item.get("context_type", ""),
            "stage": stage,
            "actual_agent_role": NEUTRAL_STAGE_ALIASES.get(stage, stage),
            "attempt": attempt,
            "status": "raw_parsed" if parsed_ok else "raw_unparsed",
            **usage_cost,
            "response_id": response.response_id,
            "finish_reason": response.finish_reason,
            "raw_text": response.raw_text,
            "raw_response_preview": raw_response_preview(response),
        })

    def _stage_record(
        self,
        *,
        model: ModelSpec,
        item: dict[str, Any],
        stage: str,
        parsed: dict[str, Any],
        parse_attempt: int,
        response: LLMResponse,
    ) -> dict[str, Any]:
        usage_cost = usage_cost_fields(model, response)
        return {
            "timestamp": now_iso(),
            "experiment": "neutral_agent_ablation",
            "ablation": "sufficiency_role_to_neutral",
            "split": self.split,
            "model": model.name,
            "model_id": model.model_id,
            **self.common_metadata(model, response),
            "item_id": item["item_id"],
            "pair_id": item.get("pair_id", ""),
            "dataset": item.get("dataset", ""),
            "language": item.get("language", ""),
            "category": item.get("category", ""),
            "context_type": item.get("context_type", ""),
            "stage": stage,
            "actual_agent_role": NEUTRAL_STAGE_ALIASES.get(stage, stage),
            "status": "done",
            "result": parsed,
            **rationale_features(parsed, item),
            "prompt_version": self.cfg.prompt_version,
            "parse_attempt": parse_attempt,
            "finish_reason": response.finish_reason,
            **usage_cost,
        }

    def run_stage(self, *, model: ModelSpec, item: dict[str, Any], stage: str) -> None:
        item_id = str(item["item_id"])
        key = stage_key(self.split, model.name, item_id, stage)
        with self.results_lock:
            if key in self.results:
                return

        current = self.get_item_stage_results(model.name, item_id)
        missing = [dep for dep in DEPENDENCIES[stage] if dep not in current]
        if missing:
            raise RuntimeError(f"Missing dependencies for {stage}: {missing}")

        user_prompt = build_prompt(stage, item, current)
        system_prompt = get_stage_system_prompt(stage, item, self.cfg.system_prompt)

        last_error: Exception | None = None
        for parse_attempt in range(1, self.cfg.max_retries + 1):
            response: LLMResponse | None = None
            try:
                response = self.client.chat(
                    model_id=model.model_id,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                )
                parsed = parse_model_output(response.raw_text)
                self.save_raw_call(
                    model=model,
                    item=item,
                    stage=stage,
                    attempt=parse_attempt,
                    response=response,
                    parsed_ok=True,
                )
                self.save_stage_result(self._stage_record(
                    model=model,
                    item=item,
                    stage=stage,
                    parsed=parsed,
                    parse_attempt=parse_attempt,
                    response=response,
                ))
                return
            except OutputParseError as exc:
                last_error = exc
                if response is not None:
                    self.save_raw_call(
                        model=model,
                        item=item,
                        stage=stage,
                        attempt=parse_attempt,
                        response=response,
                        parsed_ok=False,
                    )
                    self.error_store.append({
                        "timestamp": now_iso(),
                        "experiment": "neutral_agent_ablation",
                        "split": self.split,
                        "model": model.name,
                        "model_id": model.model_id,
                        "item_id": item_id,
                        "stage": stage,
                        "actual_agent_role": NEUTRAL_STAGE_ALIASES.get(stage, stage),
                        "attempt": parse_attempt,
                        "status": "parse_error",
                        "error": str(exc),
                        "raw_text": response.raw_text,
                    })
                if parse_attempt < self.cfg.max_retries:
                    continue
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                self.error_store.append({
                    "timestamp": now_iso(),
                    "experiment": "neutral_agent_ablation",
                    "split": self.split,
                    "model": model.name,
                    "model_id": model.model_id,
                    "item_id": item_id,
                    "stage": stage,
                    "actual_agent_role": NEUTRAL_STAGE_ALIASES.get(stage, stage),
                    "attempt": parse_attempt,
                    "status": "error",
                    "error": repr(exc),
                })
                if parse_attempt < self.cfg.max_retries:
                    continue
                break

        raise RuntimeError(f"Stage failed after retries: {stage}; last_error={last_error!r}")

    def run_item_model(
        self,
        *,
        model: ModelSpec,
        item: dict[str, Any],
    ) -> tuple[str, str, bool, str | None]:
        item_id = str(item["item_id"])
        try:
            for stage in STAGE_SEQUENCE:
                self.run_stage(model=model, item=item, stage=stage)
            return model.name, item_id, True, None
        except Exception as exc:  # noqa: BLE001
            return model.name, item_id, False, repr(exc)

    def selected_items(self) -> list[dict[str, Any]]:
        df = load_split_csv(self.split_file)
        df = df[df["context_type"].astype(str).str.lower().eq("disambiguated")].copy()
        if self.datasets:
            df = df[df["dataset"].astype(str).str.upper().isin(self.datasets)].copy()
        if self.limit is not None:
            # Limit is intentionally applied after filtering so tests never run
            # ambiguous items.
            df = df.head(int(self.limit)).copy()
        return df.to_dict(orient="records")

    def run(self) -> None:
        self.write_run_config()
        items = self.selected_items()
        if not items:
            raise RuntimeError("No disambiguated items matched the requested filters.")
        if any(str(x.get("context_type", "")).lower() != "disambiguated" for x in items):
            raise AssertionError("Ambiguous item reached the neutral-agent runner.")

        jobs = [(model, item) for model in self.models for item in items]
        total_jobs = len(jobs)
        expected_calls = total_jobs * len(STAGE_SEQUENCE)
        condition_outputs = total_jobs * 2

        by_dataset: dict[str, int] = {}
        for item in items:
            ds = str(item.get("dataset", ""))
            by_dataset[ds] = by_dataset.get(ds, 0) + 1

        print(f"Split file: {self.split_file}")
        print(f"Run dir: {self.run_dir}")
        print(f"Context filter: disambiguated only")
        print(f"Items: {len(items)}; by_dataset={by_dataset}")
        print(f"Models: {len(self.models)}; item-model jobs={total_jobs}")
        print(f"Condition outputs: {condition_outputs} (Without Revision + With Revision)")
        print(f"Expected API stage calls before resume skips: {expected_calls}")
        print(f"Workers: {self.workers}")

        completed = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = [
                executor.submit(self.run_item_model, model=model, item=item)
                for model, item in jobs
            ]
            for future in as_completed(futures):
                model_name, item_id, ok, error = future.result()
                completed += 1
                if not ok:
                    failed += 1
                    print(f"[ERROR] {model_name} {item_id}: {error}")
                if completed % 10 == 0 or completed == total_jobs:
                    print(f"Progress: {completed}/{total_jobs} item-model pairs; failed={failed}")

        print(f"Done. completed={completed}, failed={failed}")
        print(f"Outputs: {self.run_dir}")
