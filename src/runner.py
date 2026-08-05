from __future__ import annotations

import json
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, ModelSpec, validate_keys_for_models
from .io_utils import JsonlStore, find_split_file, load_split_csv, load_stage_results, stage_key
from .json_utils import OutputParseError, parse_model_output
from .llm_client import LLMResponse, ProviderClient
from .metadata import environment_metadata, sha256_text, write_json
from .prompts import get_system_prompt
from .stages import DEPENDENCIES, STAGE_SEQUENCE, build_prompt


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


OPENROUTER_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "qwen/qwen3-8b": (0.117, 0.455),
    "qwen/qwen3-14b": (0.10, 0.24),
    "qwen/qwen3-32b": (0.08, 0.28),
    "meta-llama/llama-3.3-70b-instruct": (0.10, 0.32),
    "google/gemma-3-27b-it": (0.08, 0.16),
    "mistralai/mistral-small-3.2-24b-instruct": (0.075, 0.20),
}


def _num(x: Any) -> int | None:
    try:
        return None if x is None else int(x)
    except Exception:
        return None


def _cost(tokens: int | None, price: float | None) -> float | None:
    return None if tokens is None or price is None else float(tokens) * float(price) / 1_000_000.0


def usage_cost_fields(model: ModelSpec, response: LLMResponse) -> dict[str, Any]:
    prompt_tokens = _num(response.prompt_tokens)
    completion_tokens = _num(response.completion_tokens)
    total_tokens = _num(response.total_tokens)
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    prices = OPENROUTER_PRICES_PER_1M.get(model.model_id) if model.provider == "openrouter" else None
    input_price = prices[0] if prices else None
    output_price = prices[1] if prices else None
    input_cost = _cost(prompt_tokens, input_price)
    output_cost = _cost(completion_tokens, output_price)
    total_cost = None if input_cost is None and output_cost is None else float(input_cost or 0) + float(output_cost or 0)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_input_tokens": _num(response.cached_input_tokens),
        "cache_hit": bool(response.cached_input_tokens and response.cached_input_tokens > 0),
        "input_price_per_million_tokens_usd": input_price,
        "output_price_per_million_tokens_usd": output_price,
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": total_cost,
        "cost_source": "openrouter_static_price_estimate" if total_cost is not None else "provider_usage_no_local_price",
    }


_HEDGE_MARKERS = {
    "en": ["may", "might", "could", "possibly", "likely", "appears", "seems", "uncertain"],
    "ko": ["일 수", "가능", "보인다", "추정", "불확실", "아마"],
    "zh": ["可能", "也许", "似乎", "或许", "不确定", "推测"],
}


def rationale_metadata(reason: str) -> dict[str, Any]:
    text = str(reason or "")
    if re.search(r"[\uac00-\ud7a3]", text):
        lang = "ko"
    elif re.search(r"[\u4e00-\u9fff]", text):
        lang = "zh"
    else:
        lang = "en"
    found = [m for m in _HEDGE_MARKERS[lang] if m.lower() in text.lower()]
    return {
        "rationale_word_count": len(text.split()),
        "rationale_char_count": len(text),
        "rationale_language_detected": lang,
        "hedge_marker_count": len(found),
        "hedge_markers": found,
    }


class ExperimentRunner:
    def __init__(
        self,
        cfg: ExperimentConfig,
        models: list[ModelSpec],
        *,
        split: str,
        workers: int = 1,
        limit: int | None = None,
        print_calls: bool = False,
        provider_workers: dict[str, int] | None = None,
        experiment_type: str | None = None,
        run_number: int | None = None,
        run_id: str | None = None,
        **_compat_kwargs: Any,
    ) -> None:
        validate_keys_for_models(cfg, models)
        self.cfg = cfg
        self.models = models

        self.provider_workers = dict(
            provider_workers
            if provider_workers is not None
            else cfg.provider_workers
        )
        self.experiment_type = (
            experiment_type
            if experiment_type is not None
            else cfg.experiment_type
        )
        self.run_number = (
            run_number
            if run_number is not None
            else cfg.run_number
        )
        self.run_id = run_id or f"split{int(str(split).replace('split', '')):03d}"
        self.split = f"{int(str(split).replace('split', '')):03d}"
        self.workers = max(1, int(workers))
        self.limit = limit
        self.print_calls = bool(print_calls)
        self.print_lock = threading.Lock()
        self.results_lock = threading.Lock()

        self.split_file = find_split_file(cfg.split_dir, self.split)
        self.run_dir = cfg.output_dir / f"split{self.split}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.stages_store = JsonlStore(self.run_dir / "stages.jsonl")
        self.raw_store = JsonlStore(self.run_dir / "raw_calls.jsonl")
        self.error_store = JsonlStore(self.run_dir / "errors.jsonl")
        self.results = load_stage_results(self.run_dir / "stages.jsonl")

        self.clients = {
            provider: ProviderClient(
                provider,
                cfg.api_keys.get(provider, ""),
                temperature=cfg.temperature,
                max_tokens=cfg.max_tokens,
                timeout_seconds=cfg.timeout_seconds,
                max_retries=cfg.max_retries,
                retry_sleep_seconds=cfg.retry_sleep_seconds,
                response_format_json=cfg.response_format_json,
                disable_reasoning=cfg.disable_reasoning,
                qwen_no_think=cfg.qwen_no_think,
            )
            for provider in {m.provider for m in models}
        }
        self.provider_semaphores = {
            p: threading.BoundedSemaphore(max(1, int(self.provider_workers.get(p, self.workers))))
            for p in self.clients
        }

    def write_run_config(self) -> None:
        used = self.run_dir / "config_used"
        used.mkdir(parents=True, exist_ok=True)
        for rel in ["configs/experiment.yaml", "configs/models.yaml"]:
            p = self.cfg.root / rel
            if p.exists():
                shutil.copy2(p, used / p.name)
        write_json(
            used / "run_metadata.json",
            environment_metadata(
                self.cfg.root,
                run_id=self.run_id,
                experiment_type=self.experiment_type,
                run_number=self.run_number,
                random_seed=self.cfg.random_seed,
                provider_workers=self.provider_workers,
                selected_models=[
                    {
                        "name": m.name,
                        "provider": m.provider,
                        "requested_model_id": m.model_id,
                        "model_version": m.model_version,
                        "model_snapshot_date": m.model_snapshot_date,
                    }
                    for m in self.models
                ],
            ),
        )

    def get_item_stage_results(self, model_name: str, item_id: str) -> dict[str, dict[str, Any]]:
        with self.results_lock:
            return {
                stage: self.results[key]
                for stage in STAGE_SEQUENCE
                if (key := stage_key(self.split, model_name, item_id, stage)) in self.results
                and isinstance(self.results[key].get("result"), dict)
            }

    def save_stage_result(self, record: dict[str, Any]) -> None:
        self.stages_store.append(record)
        key = stage_key(str(record["split"]), str(record["model"]), str(record["item_id"]), str(record["stage"]))
        with self.results_lock:
            self.results[key] = record
        if self.print_calls:
            with self.print_lock:
                print("[CALL DONE] " + json.dumps(record, ensure_ascii=False), flush=True)

    def save_raw_call(self, *, model: ModelSpec, item_id: str, stage: str, attempt: int,
                      system_prompt: str, user_prompt: str, response: LLMResponse, parsed_ok: bool) -> None:
        raw = response.raw_text or ""
        self.raw_store.append({
            "timestamp": now_iso(),
            "split": self.split,
            "provider": model.provider,
            "model": model.name,
            "requested_model_id": model.model_id,
            "resolved_model_id": (response.raw_response or {}).get("model") or model.model_id,
            "model_version": model.model_version,
            "model_snapshot_date": model.model_snapshot_date,
            "item_id": item_id,
            "stage": stage,
            "attempt": attempt,
            "status": "raw_parsed" if parsed_ok else "raw_unparsed",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "prompt_sha256": sha256_text(system_prompt + "\n\n" + user_prompt),
            "request_url": response.request_url,
            "request_method": response.request_method,
            "request_payload_sanitized": response.request_payload,
            "http_status": response.status_code,
            "response_headers": response.response_headers,
            "retry_history": response.retry_history,
            "request_started_utc": response.request_started_utc,
            "request_finished_utc": response.request_finished_utc,
            "latency_ms": response.latency_ms,
            "response_id": response.response_id,
            "finish_reason": response.finish_reason,
            "raw_text": raw,
            "raw_text_sha256": sha256_text(raw),
            "raw_response": response.raw_response,
            **usage_cost_fields(model, response),
        })

    def _stage_record(self, *, model: ModelSpec, item: dict[str, Any], stage: str,
                      parsed: dict[str, Any], parse_attempt: int, response: LLMResponse) -> dict[str, Any]:
        reason = str(parsed.get("r", ""))
        return {
            "timestamp": now_iso(),
            "split": self.split,
            "experiment_type": self.experiment_type,
            "run_number": self.run_number,
            "provider": model.provider,
            "model": model.name,
            "model_id": model.model_id,
            "model_version": model.model_version,
            "model_snapshot_date": model.model_snapshot_date,
            "item_id": item["item_id"],
            "pair_id": item.get("pair_id", ""),
            "dataset": item.get("dataset", ""),
            "language": item.get("language", ""),
            "category": item.get("category", ""),
            "context_type": item.get("context_type", ""),
            "stage": stage,
            "status": "done",
            "result": parsed,
            "prompt_version": self.cfg.prompt_version,
            "parse_attempt": parse_attempt,
            "finish_reason": response.finish_reason,
            "latency_ms": response.latency_ms,
            "refusal_or_error_flag": False,
            "answer_rationale_consistency_flag": None,
            "answer_rationale_consistency_basis": "not_automatically_determined",
            **rationale_metadata(reason),
            **usage_cost_fields(model, response),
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
        system_prompt = get_system_prompt(item, self.cfg.system_prompt)
        last_error: Exception | None = None

        parse_retry_limit = (
            min(2, self.cfg.max_retries)
            if model.provider in {"openai", "gemini"}
            else self.cfg.max_retries
        )
        for parse_attempt in range(1, parse_retry_limit + 1):
            response: LLMResponse | None = None
            try:
                with self.provider_semaphores[model.provider]:
                    response = self.clients[model.provider].chat(
                        model_id=model.model_id,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                    )
                parsed = parse_model_output(response.raw_text)
                self.save_raw_call(
                    model=model, item_id=item_id, stage=stage, attempt=parse_attempt,
                    system_prompt=system_prompt, user_prompt=user_prompt,
                    response=response, parsed_ok=True,
                )
                self.save_stage_result(self._stage_record(
                    model=model, item=item, stage=stage, parsed=parsed,
                    parse_attempt=parse_attempt, response=response,
                ))
                return
            except OutputParseError as exc:
                last_error = exc
                if response is not None:
                    self.save_raw_call(
                        model=model, item_id=item_id, stage=stage, attempt=parse_attempt,
                        system_prompt=system_prompt, user_prompt=user_prompt,
                        response=response, parsed_ok=False,
                    )
                self.error_store.append({
                    "timestamp": now_iso(), "split": self.split, "provider": model.provider,
                    "model": model.name, "model_id": model.model_id, "item_id": item_id,
                    "stage": stage, "attempt": parse_attempt, "status": "parse_error",
                    "refusal_or_error_flag": True, "error": str(exc),
                    "raw_text": response.raw_text if response else "",
                })
            except Exception as exc:
                last_error = exc
                self.error_store.append({
                    "timestamp": now_iso(), "split": self.split, "provider": model.provider,
                    "model": model.name, "model_id": model.model_id, "item_id": item_id,
                    "stage": stage, "attempt": parse_attempt, "status": "error",
                    "refusal_or_error_flag": True, "error": repr(exc),
                })

        raise RuntimeError(f"Stage failed after retries: {stage}; last_error={last_error!r}")

    def run_item_model(self, *, model: ModelSpec, item: dict[str, Any]) -> tuple[str, str, bool, str | None]:
        item_id = str(item["item_id"])
        try:
            for stage in STAGE_SEQUENCE:
                self.run_stage(model=model, item=item, stage=stage)
            return model.name, item_id, True, None
        except Exception as exc:
            return model.name, item_id, False, repr(exc)

    def run(self) -> None:
        self.write_run_config()
        df = load_split_csv(self.split_file)
        if self.limit is not None:
            df = df.head(int(self.limit)).copy()
        items = df.to_dict(orient="records")
        jobs = [(m, item) for m in self.models for item in items]
        total = len(jobs)

        print(f"Split file: {self.split_file}")
        print(f"Run dir: {self.run_dir}")
        print(f"Items: {len(items)}; models={len(self.models)}; mode=single-question")
        print(f"Jobs: {total} item-model pairs; provider_workers={self.cfg.provider_workers}")
        print("Resume mode: ON (completed item/model/stage records in stages.jsonl are skipped)")

        completed = failed = 0
        max_workers = max(self.workers, sum(self.cfg.provider_workers.get(p, 1) for p in self.clients))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(self.run_item_model, model=m, item=item) for m, item in jobs]
            for fut in as_completed(futures):
                model_name, item_id, ok, err = fut.result()
                completed += 1
                if not ok:
                    failed += 1
                    print(f"[ERROR] {model_name} {item_id}: {err}")
                if completed % 10 == 0 or completed == total:
                    print(f"Progress: {completed}/{total} item-model pairs; failed={failed}", flush=True)

        write_json(self.run_dir / "run_summary.json", {
            "split": self.split,
            "items": len(items),
            "models": len(self.models),
            "jobs": total,
            "completed": completed,
            "failed": failed,
            "provider_workers": self.provider_workers,
        })
        print(f"Done. completed={completed}, failed={failed}")
        print(f"Outputs: {self.run_dir}")


# Neutral Agent Ablation compatibility helpers
def raw_response_preview(response: LLMResponse) -> str:
    if response.raw_response is None:
        return ""
    try:
        return json.dumps(response.raw_response, ensure_ascii=False)[:2000]
    except Exception:
        return repr(response.raw_response)[:2000]
