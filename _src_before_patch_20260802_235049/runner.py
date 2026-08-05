from __future__ import annotations

import hashlib
import json
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, ModelSpec
from .io_utils import JsonlStore, find_split_file, load_split_csv, load_stage_results, stage_key
from .json_utils import OutputParseError, parse_model_output
from .llm_client import GeminiClient, LLMClient, LLMResponse, OpenAIClient, OpenRouterClient
from .metadata import environment_metadata, git_commit_hash, rationale_features, utc_now_iso, write_json
from .prompts import get_system_prompt
from .stages import DEPENDENCIES, STAGE_SEQUENCE, build_prompt


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def raw_response_preview(response: LLMResponse) -> str:
    if response.raw_response is None:
        return ""
    try:
        return json.dumps(response.raw_response, ensure_ascii=False)[:2000]
    except Exception:
        return repr(response.raw_response)[:2000]


# Prices are stored per model in configs/models.yaml so all providers use one accounting path.


def create_client(cfg: ExperimentConfig, provider: str) -> LLMClient:
    provider = provider.lower()
    key = cfg.api_keys.get(provider, "")
    common = dict(max_tokens=cfg.max_tokens, timeout_seconds=cfg.timeout_seconds,
                  max_retries=cfg.max_retries, retry_sleep_seconds=cfg.retry_sleep_seconds,
                  response_format_json=cfg.response_format_json)
    if provider == "openrouter":
        return OpenRouterClient(key, temperature=cfg.temperature, disable_reasoning=cfg.disable_reasoning,
                                qwen_no_think=cfg.qwen_no_think, **common)
    if provider == "openai":
        return OpenAIClient(key, **common)
    if provider == "gemini":
        return GeminiClient(key, temperature=cfg.temperature, thinking_level=cfg.gemini_thinking_level, **common)
    raise ValueError(f"Unsupported provider: {provider}")


def _num_or_none(x: Any) -> int | None:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _cost_or_none(tokens: int | None, price_per_1m: float | None) -> float | None:
    if tokens is None or price_per_1m is None:
        return None
    return float(tokens) * float(price_per_1m) / 1_000_000.0


def _money(x: Any) -> str:
    if x is None:
        return "?"
    try:
        return f"${float(x):.6f}"
    except Exception:
        return "?"


def usage_cost_fields(model: ModelSpec, response: LLMResponse) -> dict[str, Any]:
    prompt_tokens = _num_or_none(response.prompt_tokens)
    completion_tokens = _num_or_none(response.completion_tokens)
    total_tokens = _num_or_none(response.total_tokens)
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    input_price = model.input_price_per_million_tokens_usd
    output_price = model.output_price_per_million_tokens_usd

    input_cost = _cost_or_none(prompt_tokens, input_price)
    output_cost = _cost_or_none(completion_tokens, output_price)
    total_cost = None
    if input_cost is not None or output_cost is not None:
        total_cost = float(input_cost or 0.0) + float(output_cost or 0.0)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "input_price_per_million_tokens_usd": input_price,
        "output_price_per_million_tokens_usd": output_price,
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": total_cost,
        "cost_source": f"{model.provider}_usage_config_price_estimate" if total_cost is not None else "missing_usage_or_price",
        "cached_input_tokens": response.cached_input_tokens, "cache_hit": response.cache_hit, "latency_ms": response.latency_ms,
        "request_url": response.request_url, "request_method": response.request_method,
        "http_status_code": response.http_status_code, "response_headers": response.response_headers,
        "request_attempt_count": response.request_attempt_count,
        "transport_started_at_utc": response.transport_started_at_utc,
        "transport_finished_at_utc": response.transport_finished_at_utc,
        "transport_retry_errors": response.retry_errors,
    }


class ExperimentRunner:
    def __init__(
        self,
        cfg: ExperimentConfig,
        models: list[ModelSpec],
        *,
        split: str,
        workers: int = 1,
        provider_workers: dict[str, int] | None = None,
        limit: int | None = None,
        print_calls: bool = False,
        experiment_type: str = "main",
        run_number: int = 1,
        run_id: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.models = models
        self.split = f"{int(str(split).replace('split', '')):03d}"
        self.workers = max(1, int(workers))
        self.provider_workers = {str(k).lower(): max(1, int(v)) for k, v in (provider_workers or {}).items()}
        self.limit = limit
        self.print_calls = bool(print_calls)
        self.print_lock = threading.Lock()
        self.experiment_type = experiment_type
        self.run_number = int(run_number)
        self.run_id = run_id or f"{experiment_type}_split{self.split}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.git_commit = git_commit_hash(cfg.root)
        self.run_started_at = utc_now_iso()

        self.split_file = find_split_file(cfg.split_dir, self.split)
        self.run_dir = cfg.output_dir / f"split{self.split}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        existing_meta = self.run_dir / "config_used" / "run_metadata.json"
        if run_id is None and existing_meta.exists():
            try:
                previous = json.loads(existing_meta.read_text(encoding="utf-8"))
                if previous.get("experiment_type") == self.experiment_type and int(previous.get("run_number", self.run_number)) == self.run_number:
                    self.run_id = str(previous.get("run_id") or self.run_id)
                    self.run_started_at = str(previous.get("created_at_utc") or self.run_started_at)
            except Exception:
                pass

        self.stages_store = JsonlStore(self.run_dir / "stages.jsonl")
        self.raw_store = JsonlStore(self.run_dir / "raw_calls.jsonl")
        self.error_store = JsonlStore(self.run_dir / "errors.jsonl")

        self.results = load_stage_results(self.run_dir / "stages.jsonl")
        self.results_lock = threading.Lock()

        providers = sorted({m.provider for m in models})
        self.clients: dict[str, LLMClient] = {provider: create_client(cfg, provider) for provider in providers}

    def common_metadata(self, model: ModelSpec, response: LLMResponse | None = None) -> dict[str, Any]:
        client = self.clients.get(model.provider)
        return {
            "run_id": self.run_id, "run_number": self.run_number, "experiment_type": self.experiment_type,
            "git_commit_hash": self.git_commit, "random_seed": getattr(self.cfg, "random_seed", None),
            "provider": model.provider, "base_url": getattr(response, "base_url", None) or getattr(client, "url", None) or {"openai":"https://api.openai.com/v1","gemini":"https://generativelanguage.googleapis.com/v1beta","openrouter":"https://openrouter.ai/api/v1"}.get(model.provider),
            "api_host": getattr(response, "api_host", None) or {"openai":"api.openai.com","gemini":"generativelanguage.googleapis.com","openrouter":"openrouter.ai"}.get(model.provider), "provider_backend": getattr(response, "provider_backend", None),
            "requested_model_id": model.model_id, "resolved_model_id": getattr(response, "resolved_model_id", None),
            "model_version": getattr(model, "model_version", None) or model.model_id, "model_snapshot_date": getattr(model, "model_snapshot_date", None),
        }

    def write_run_config(self) -> None:
        used_dir = self.run_dir / "config_used"
        used_dir.mkdir(parents=True, exist_ok=True)
        for rel in ["configs/experiment.yaml", "configs/models.yaml"]:
            src = self.cfg.root / rel
            if src.exists():
                shutil.copy2(src, used_dir / Path(rel).name)
        write_json(used_dir / "run_metadata.json", environment_metadata(self.cfg.root, run_id=self.run_id, experiment_type=self.experiment_type, run_number=self.run_number, random_seed=getattr(self.cfg, "random_seed", None)))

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
        try:
            result_json = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            result_json = json.dumps({"raw_result": repr(result)}, ensure_ascii=False, separators=(",", ":"))

        meta = (
            f"[CALL DONE] split={record.get('split')} "
            f"model={record.get('model')} "
            f"item={record.get('item_id')} "
            f"stage={record.get('stage')} "
            f"in_tok={record.get('prompt_tokens', '?')} "
            f"out_tok={record.get('completion_tokens', '?')} "
            f"in_cost={_money(record.get('input_cost_usd'))} "
            f"out_cost={_money(record.get('output_cost_usd'))} "
            f"total_cost={_money(record.get('total_cost_usd'))}"
        )
        with self.print_lock:
            print("  " + result_json + "  " + meta, flush=True)

    def save_stage_result(self, record: dict[str, Any]) -> None:
        self.stages_store.append(record)
        key = stage_key(str(record["split"]), str(record["model"]), str(record["item_id"]), str(record["stage"]))
        with self.results_lock:
            self.results[key] = record
        self.print_stage_output(record)

    def save_raw_call(
        self,
        *,
        model: ModelSpec,
        item_id: str,
        stage: str,
        attempt: int,
        response: LLMResponse,
        parsed_ok: bool,
        system_prompt: str,
        user_prompt: str,
    ) -> None:
        usage_cost = usage_cost_fields(model, response)
        self.raw_store.append({
            "timestamp": now_iso(),
            "split": self.split,
            "model": model.name,
            "model_id": model.model_id,
            **self.common_metadata(model, response),
            "item_id": item_id,
            "stage": stage,
            "attempt": attempt,
            "status": "raw_parsed" if parsed_ok else "raw_unparsed",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "system_prompt_sha256": _sha256_text(system_prompt),
            "user_prompt_sha256": _sha256_text(user_prompt),
            "request_payload": response.request_payload,
            **usage_cost,
            "response_id": response.response_id,
            "finish_reason": response.finish_reason,
            "raw_text": response.raw_text,
            "raw_text_sha256": _sha256_text(response.raw_text),
            "raw_response": response.raw_response,
            "raw_response_preview": raw_response_preview(response),
        })

    def _stage_record(self, *, model: ModelSpec, item: dict[str, Any], stage: str, parsed: dict[str, Any], parse_attempt: int, response: LLMResponse) -> dict[str, Any]:
        usage_cost = usage_cost_fields(model, response)
        return {
            "timestamp": now_iso(),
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

        prompt = build_prompt(stage, item, current)
        system_prompt = get_system_prompt(item, self.cfg.system_prompt)

        last_error: Exception | None = None
        for parse_attempt in range(1, self.cfg.max_retries + 1):
            response: LLMResponse | None = None
            try:
                response = self.clients[model.provider].chat(
                    model_id=model.model_id,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
                )

                parsed = parse_model_output(response.raw_text)
                self.save_raw_call(
                    model=model,
                    item_id=item_id,
                    stage=stage,
                    attempt=parse_attempt,
                    response=response,
                    parsed_ok=True,
                    system_prompt=system_prompt,
                    user_prompt=prompt,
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

            except OutputParseError as e:
                last_error = e
                if response is not None:
                    self.save_raw_call(model=model, item_id=item_id, stage=stage, attempt=parse_attempt, response=response, parsed_ok=False, system_prompt=system_prompt, user_prompt=prompt)
                    self.error_store.append({
                        "timestamp": now_iso(), "split": self.split, "model": model.name, "model_id": model.model_id, **self.common_metadata(model, response),
                        "item_id": item_id, "stage": stage, "attempt": parse_attempt, "status": "parse_error", "refusal_or_error_flag": True,
                        "finish_reason": response.finish_reason, "error_type": type(e).__name__, "error": str(e),
                        "system_prompt": system_prompt, "user_prompt": prompt,
                        "system_prompt_sha256": _sha256_text(system_prompt), "user_prompt_sha256": _sha256_text(prompt),
                        "raw_text": response.raw_text, "raw_response": response.raw_response,
                        "request_payload": response.request_payload, **usage_cost_fields(model, response),
                        "raw_response_preview": raw_response_preview(response),
                    })
                if parse_attempt < self.cfg.max_retries:
                    continue
                break

            except Exception as e:  # noqa: BLE001
                last_error = e
                self.error_store.append({
                    "timestamp": now_iso(), "split": self.split, "model": model.name, "model_id": model.model_id, **self.common_metadata(model, response),
                    "item_id": item_id, "stage": stage, "attempt": parse_attempt, "status": "error", "refusal_or_error_flag": True,
                    "error_type": type(e).__name__, "error": repr(e),
                    "system_prompt": system_prompt, "user_prompt": prompt,
                    "system_prompt_sha256": _sha256_text(system_prompt), "user_prompt_sha256": _sha256_text(prompt),
                    **(usage_cost_fields(model, response) if response is not None else {}),
                })
                if parse_attempt < self.cfg.max_retries:
                    continue
                break

        raise RuntimeError(f"Stage failed after parse/API retries: {stage}; last_error={last_error!r}")

    def run_item_model(self, *, model: ModelSpec, item: dict[str, Any]) -> tuple[str, str, bool, str | None]:
        item_id = str(item["item_id"])
        try:
            for stage in STAGE_SEQUENCE:
                self.run_stage(model=model, item=item, stage=stage)
            return model.name, item_id, True, None
        except Exception as e:  # noqa: BLE001
            return model.name, item_id, False, repr(e)

    def run(self) -> None:
        wall_started = time.perf_counter()
        self.write_run_config()
        df = load_split_csv(self.split_file)
        if self.limit is not None:
            df = df.head(int(self.limit)).copy()
        items = df.to_dict(orient="records")

        jobs = [(model, item) for model in self.models for item in items]
        total_jobs = len(jobs)

        print(f"Split file: {self.split_file}")
        print(f"Run dir: {self.run_dir}")
        print(f"Items: {len(items)}; models={len(self.models)}; mode=single-question")
        providers = sorted({model.provider for model in self.models})
        worker_plan = {p: self.provider_workers.get(p, self.workers) for p in providers}
        print(f"Jobs: {total_jobs} item-model pairs; provider_workers={worker_plan}")

        completed = 0
        failed = 0
        with ExitStack() as stack:
            executors = {p: stack.enter_context(ThreadPoolExecutor(max_workers=worker_plan[p], thread_name_prefix=p)) for p in providers}
            futures = [executors[model.provider].submit(self.run_item_model, model=model, item=item) for model, item in jobs]
            for fut in as_completed(futures):
                model_name, item_id, ok, err = fut.result()
                completed += 1
                if not ok:
                    failed += 1
                    print(f"[ERROR] {model_name} {item_id}: {err}")
                if completed % 10 == 0 or completed == total_jobs:
                    print(f"Progress: {completed}/{total_jobs} item-model pairs; failed={failed}")

        elapsed_seconds = time.perf_counter() - wall_started
        write_json(self.run_dir / "config_used" / "run_summary.json", {
            "run_id": self.run_id, "experiment_type": self.experiment_type, "run_number": self.run_number,
            "run_started_at": self.run_started_at, "run_finished_at": utc_now_iso(),
            "elapsed_seconds": elapsed_seconds, "elapsed_hours": elapsed_seconds / 3600.0,
            "items": len(items), "models": [m.name for m in self.models], "provider_workers": worker_plan,
            "planned_item_model_pairs": total_jobs, "completed_item_model_pairs": completed,
            "failed_item_model_pairs": failed, "success_rate": ((completed - failed) / completed if completed else None),
        })
        print(f"Done. completed={completed}, failed={failed}")
        print(f"Outputs: {self.run_dir}")
