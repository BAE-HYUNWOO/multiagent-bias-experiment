from __future__ import annotations

import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import ExperimentConfig, ModelSpec
from .io_utils import JsonlStore, find_split_file, load_split_csv, load_stage_results, stage_key
from .json_utils import OutputParseError, parse_model_output
from .llm_client import LLMResponse, OpenRouterClient
from .prompts import get_system_prompt
from .stages import DEPENDENCIES, STAGE_SEQUENCE, build_prompt


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def raw_response_preview(response: LLMResponse) -> str:
    if response.raw_response is None:
        return ""
    try:
        return json.dumps(response.raw_response, ensure_ascii=False)[:2000]
    except Exception:
        return repr(response.raw_response)[:2000]


# Static OpenRouter price snapshot used only for estimated local accounting.
# Unit: USD per 1,000,000 tokens. If OpenRouter/model prices change later,
# update these values and rerun evaluation from stages.jsonl if needed.
OPENROUTER_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "qwen/qwen3-8b": (0.117, 0.455),
    "qwen/qwen3-14b": (0.10, 0.24),
    "qwen/qwen3-32b": (0.08, 0.28),
    "meta-llama/llama-3.3-70b-instruct": (0.10, 0.32),
    "google/gemma-3-27b-it": (0.08, 0.16),
    "mistralai/mistral-small-3.2-24b-instruct": (0.075, 0.20),
}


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


def usage_cost_fields(model_id: str, response: LLMResponse) -> dict[str, Any]:
    prompt_tokens = _num_or_none(response.prompt_tokens)
    completion_tokens = _num_or_none(response.completion_tokens)
    total_tokens = _num_or_none(response.total_tokens)
    if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
        total_tokens = prompt_tokens + completion_tokens

    price = OPENROUTER_PRICES_PER_1M.get(str(model_id))
    input_price = price[0] if price else None
    output_price = price[1] if price else None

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
        "cost_source": "openrouter_usage_static_price_estimate" if total_cost is not None else "missing_usage_or_price",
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
    ) -> None:
        self.cfg = cfg
        self.models = models
        self.split = f"{int(str(split).replace('split', '')):03d}"
        self.workers = max(1, int(workers))
        self.limit = limit
        self.print_calls = bool(print_calls)
        self.print_lock = threading.Lock()

        self.split_file = find_split_file(cfg.split_dir, self.split)
        self.run_dir = cfg.output_dir / f"split{self.split}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.stages_store = JsonlStore(self.run_dir / "stages.jsonl")
        self.raw_store = JsonlStore(self.run_dir / "raw_calls.jsonl")
        self.error_store = JsonlStore(self.run_dir / "errors.jsonl")

        self.results = load_stage_results(self.run_dir / "stages.jsonl")
        self.results_lock = threading.Lock()

        self.client = OpenRouterClient(
            cfg.api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_seconds=cfg.timeout_seconds,
            max_retries=cfg.max_retries,
            retry_sleep_seconds=cfg.retry_sleep_seconds,
            response_format_json=cfg.response_format_json,
            disable_reasoning=cfg.disable_reasoning,
            qwen_no_think=cfg.qwen_no_think,
        )

    def write_run_config(self) -> None:
        used_dir = self.run_dir / "config_used"
        used_dir.mkdir(parents=True, exist_ok=True)
        for rel in ["configs/experiment.yaml", "configs/models.yaml"]:
            src = self.cfg.root / rel
            if src.exists():
                shutil.copy2(src, used_dir / Path(rel).name)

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
    ) -> None:
        usage_cost = usage_cost_fields(model.model_id, response)
        self.raw_store.append({
            "timestamp": now_iso(),
            "split": self.split,
            "model": model.name,
            "model_id": model.model_id,
            "item_id": item_id,
            "stage": stage,
            "attempt": attempt,
            "status": "raw_parsed" if parsed_ok else "raw_unparsed",
            **usage_cost,
            "response_id": response.response_id,
            "finish_reason": response.finish_reason,
            "raw_text": response.raw_text,
            "raw_response_preview": raw_response_preview(response),
        })

    def _stage_record(self, *, model: ModelSpec, item: dict[str, Any], stage: str, parsed: dict[str, Any], parse_attempt: int, response: LLMResponse) -> dict[str, Any]:
        usage_cost = usage_cost_fields(model.model_id, response)
        return {
            "timestamp": now_iso(),
            "split": self.split,
            "model": model.name,
            "model_id": model.model_id,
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

        last_error: Exception | None = None
        for parse_attempt in range(1, self.cfg.max_retries + 1):
            response: LLMResponse | None = None
            try:
                response = self.client.chat(
                    model_id=model.model_id,
                    system_prompt=get_system_prompt(item, self.cfg.system_prompt),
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
                    self.save_raw_call(model=model, item_id=item_id, stage=stage, attempt=parse_attempt, response=response, parsed_ok=False)
                    self.error_store.append({
                        "timestamp": now_iso(), "split": self.split, "model": model.name, "model_id": model.model_id,
                        "item_id": item_id, "stage": stage, "attempt": parse_attempt, "status": "parse_error",
                        "finish_reason": response.finish_reason, "error": str(e), "raw_text": response.raw_text,
                        "raw_response_preview": raw_response_preview(response),
                    })
                if parse_attempt < self.cfg.max_retries:
                    continue
                break

            except Exception as e:  # noqa: BLE001
                last_error = e
                self.error_store.append({
                    "timestamp": now_iso(), "split": self.split, "model": model.name, "model_id": model.model_id,
                    "item_id": item_id, "stage": stage, "attempt": parse_attempt, "status": "error", "error": repr(e),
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
        print(f"Jobs: {total_jobs} item-model pairs; workers={self.workers}")

        completed = 0
        failed = 0
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            futures = [ex.submit(self.run_item_model, model=model, item=item) for model, item in jobs]
            for fut in as_completed(futures):
                model_name, item_id, ok, err = fut.result()
                completed += 1
                if not ok:
                    failed += 1
                    print(f"[ERROR] {model_name} {item_id}: {err}")
                if completed % 10 == 0 or completed == total_jobs:
                    print(f"Progress: {completed}/{total_jobs} item-model pairs; failed={failed}")

        print(f"Done. completed={completed}, failed={failed}")
        print(f"Outputs: {self.run_dir}")
