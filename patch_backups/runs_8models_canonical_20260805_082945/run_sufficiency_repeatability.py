from __future__ import annotations

r"""
Repeated-run stability experiment for the ORIGINAL Sufficiency-Agent pipeline.

Design implemented
------------------
1. By default, sample 5 PAIRS per dataset/category. Each sampled pair contributes
   one ambiguous and one disambiguated item, so this is exactly:
      - 5 ambiguous + 5 disambiguated items per category
      - BBQ: 11 categories x 10 items = 110 items
      - CBBQ: 14 categories x 10 items = 140 items
      - KoBBQ: 14 categories x 10 items = 140 items
      - Total: 390 items
2. Use the same fixed sampled item list in every run.
3. Use the six original models, including qwen3_14b.
4. Rerun the COMPLETE original multi-agent workflow three times:
      context_agent_r1 -> option_agent_r1 -> sufficiency_agent_r1
      -> judge_no_revision
      -> context_agent_r2 -> option_agent_r2 -> sufficiency_agent_r2
      -> judge_with_revision
   Single Agent is excluded.
5. Preserve the original prompts, temperature=0, model configuration, parsing,
   retries, and OpenRouter client.
6. Add an explicit integer ``run`` field to stage/raw/error JSONL records and
   to all combined Judge outputs.
7. Save the sampled pair IDs and item IDs separately for later filtering of
   the original one-run experiment.
8. Calculate Judge agreement, answer flips, run-level accuracy, and accuracy
   standard deviation automatically.

Terminology
-----------
For the default 390-item design:
    390 items x 6 models x 3 runs = 7,020 item-model-run workflows.
Each workflow has 8 API stages, so actual API requests are up to 56,160.
Each workflow yields 2 Judge outputs, so Judge outputs total 14,040.

Recommended full run:
    python .\scripts\run_sufficiency_repeatability.py `
        --scope all `
        --context-types both `
        --per-context-category 5 `
        --runs 3 `
        --models all `
        --workers 3 `
        --print-calls

Prepare the fixed sample only (no API calls):
    python .\scripts\run_sufficiency_repeatability.py --prepare-only

BBQ-only pilot (110 items by default):
    python .\scripts\run_sufficiency_repeatability.py --scope bbq --prepare-only
"""

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ExperimentConfig,
    ModelSpec,
    load_experiment_config,
    load_models,
    select_models,
    validate_provider_keys,
)
from src.io_utils import find_split_file, iter_jsonl, load_split_csv  # noqa: E402
from src.llm_client import LLMResponse  # noqa: E402
import src.runner as runner_module  # noqa: E402


WORKFLOW_STAGES = [
    "context_agent_r1",
    "option_agent_r1",
    "sufficiency_agent_r1",
    "judge_no_revision",
    "context_agent_r2",
    "option_agent_r2",
    "sufficiency_agent_r2",
    "judge_with_revision",
]

JUDGE_STAGES = {
    "multi_agent_no_revision": "judge_no_revision",
    "multi_agent_with_revision": "judge_with_revision",
}

REQUIRED_MODEL_NAMES = [
    "gemma_3_27b",
    "llama_3_3_70b",
    "mistral_small_3_2_24b",
    "qwen3_8b",
    "qwen3_14b",
    "qwen3_32b",
    "gpt_5_mini",
    "gemini_3_5_flash_lite",
]

VALID_CONTEXT_TYPES = ["ambiguous", "disambiguated"]


class RepeatExperimentRunner(runner_module.ExperimentRunner):
    """Original runner with an explicit run number in saved records."""

    def __init__(self, *args: Any, run_number: int, **kwargs: Any) -> None:
        self.run_number = int(run_number)
        super().__init__(*args, **kwargs)

    def save_stage_result(self, record: dict[str, Any]) -> None:
        enriched = dict(record)
        enriched["run"] = self.run_number
        super().save_stage_result(enriched)

    def save_raw_call(
        self,
        *,
        model: ModelSpec,
        item_id: str,
        stage: str,
        attempt: int,
        response: LLMResponse,
        parsed_ok: bool,
        **extra: Any,
    ) -> None:
        """
        Save raw calls while remaining compatible with newer ExperimentRunner
        versions that pass prompt/request metadata such as system_prompt,
        user_prompt, request_payload, or related fields.
        """
        usage_cost = runner_module.usage_cost_fields(model, response)
        self.raw_store.append(
            {
                "timestamp": runner_module.now_iso(),
                "run": self.run_number,
                "split": self.split,
                "model": model.name,
                "model_id": model.model_id,
                "provider": model.provider,
                "item_id": item_id,
                "stage": stage,
                "attempt": attempt,
                "status": "raw_parsed" if parsed_ok else "raw_unparsed",
                **usage_cost,
                "response_id": response.response_id,
                "finish_reason": response.finish_reason,
                "raw_text": response.raw_text,
                "raw_response_preview": runner_module.raw_response_preview(response),
                **extra,
            }
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample fixed ambiguous/disambiguated pairs by category and rerun "
            "the complete original Sufficiency-Agent workflow for stability."
        )
    )
    parser.add_argument("--split", default="001", help="Source split; default: 001")
    parser.add_argument(
        "--scope",
        choices=["all", "bbq"],
        default="all",
        help="all = BBQ+CBBQ+KoBBQ; bbq = BBQ only",
    )
    parser.add_argument(
        "--context-types",
        choices=["both", "ambiguous", "disambiguated"],
        default="both",
        help=(
            "both samples paired ambiguous+disambiguated items; default: both. "
            "Use disambiguated only only when intentionally not validating ambiguous variance."
        ),
    )
    parser.add_argument(
        "--per-context-category",
        "--per-category",
        dest="per_context_category",
        type=int,
        default=5,
        help=(
            "Items per context type within each dataset/category. With --context-types both, "
            "5 means 5 ambiguous + 5 disambiguated; default: 5."
        ),
    )
    parser.add_argument(
        "--runs",
        "--repeats",
        dest="runs",
        type=int,
        default=3,
        help="Number of independent complete-pipeline runs; default: 3",
    )
    parser.add_argument("--seed", type=int, default=20260721, help="Sampling seed")
    parser.add_argument(
        "--models",
        default="all",
        help=(
            "all uses the configured eight-model set. A comma-separated subset is allowed "
            "only for debugging/pilots."
        ),
    )
    parser.add_argument("--workers", type=int, default=3, help="Fallback concurrent workers")
    parser.add_argument("--workers-openrouter", type=int, default=None)
    parser.add_argument("--workers-openai", type=int, default=None)
    parser.add_argument("--workers-gemini", type=int, default=None)
    parser.add_argument("--print-calls", action="store_true", help="Print stage answer and rationale")
    parser.add_argument("--prepare-only", action="store_true", help="Create sample/plan only")
    parser.add_argument(
        "--force-resample",
        action="store_true",
        help="Overwrite an existing fixed sample for the same output directory",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Optional output directory; otherwise stored under outputs/sufficiency_repeatability/",
    )
    parser.add_argument(
        "--finalize-main-plus-two",
        action="store_true",
        help=(
            "Use Main Experiment as final Run 1, reuse existing judge_outputs.csv "
            "from old repeatability Runs 1 and 2 as final Runs 2 and 3 for the six "
            "original models, run only GPT-5 mini and Gemini Flash-Lite for final "
            "Runs 2 and 3, and delete old repeatability Run 3 after success."
        ),
    )
    return parser.parse_args()


def normalize_split(split: str) -> str:
    return f"{int(str(split).strip().lower().replace('split', '')):03d}"


def selected_context_types(value: str) -> list[str]:
    if value == "both":
        return list(VALID_CONTEXT_TYPES)
    return [value]


def stable_group_seed(seed: int, dataset: str, category: str, suffix: str = "") -> int:
    payload = f"{seed}|{dataset}|{category}|{suffix}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big", signed=False)


def required_datasets(scope: str) -> list[str]:
    return ["BBQ"] if scope == "bbq" else ["BBQ", "CBBQ", "KoBBQ"]


def default_output_root(
    cfg: ExperimentConfig,
    *,
    scope: str,
    context_types: str,
    per_context_category: int,
    seed: int,
) -> Path:
    context_label = "amb_dis" if context_types == "both" else context_types
    return (
        cfg.root
        / "outputs"
        / "sufficiency_repeatability"
        / f"scope_{scope}_{context_label}{per_context_category}_seed{seed}"
    )


def select_experiment_models(all_models: dict[str, ModelSpec], selection: str) -> list[ModelSpec]:
    if selection.strip().lower() == "all":
        missing = [name for name in REQUIRED_MODEL_NAMES if name not in all_models]
        if missing:
            raise KeyError(f"Required model(s) missing from configs/models.yaml: {missing}")
        return [all_models[name] for name in REQUIRED_MODEL_NAMES]
    return select_models(all_models, selection)


def validate_temperature(cfg: ExperimentConfig) -> None:
    if not math.isclose(float(cfg.temperature), 0.0, abs_tol=1e-12):
        raise RuntimeError(
            "This repeatability design requires temperature=0, but configs/experiment.yaml "
            f"currently has temperature={cfg.temperature}."
        )


def validate_pair_structure(group: pd.DataFrame, dataset: str, category: str) -> pd.DataFrame:
    pair_table = (
        group.groupby("pair_id", dropna=False)["context_type"]
        .agg(lambda values: sorted(set(str(value).lower() for value in values)))
        .reset_index(name="context_types")
    )
    valid = pair_table[
        pair_table["context_types"].apply(lambda values: values == VALID_CONTEXT_TYPES)
    ].copy()
    if len(valid) != group["pair_id"].nunique():
        bad = pair_table[~pair_table.index.isin(valid.index)]
        raise RuntimeError(
            f"Invalid ambiguous/disambiguated pair structure in {dataset}/{category}: "
            f"{bad.to_dict(orient='records')[:5]}"
        )
    return valid


def build_sample(
    source_df: pd.DataFrame,
    *,
    scope: str,
    context_types_option: str,
    per_context_category: int,
    seed: int,
) -> pd.DataFrame:
    if per_context_category <= 0:
        raise ValueError("--per-context-category must be at least 1")

    target_datasets = required_datasets(scope)
    contexts = selected_context_types(context_types_option)
    filtered = source_df[
        source_df["dataset"].isin(target_datasets)
        & source_df["context_type"].astype(str).str.lower().isin(contexts)
    ].copy()

    if filtered.empty:
        raise RuntimeError("No items matched the selected dataset/context scope.")

    sampled_parts: list[pd.DataFrame] = []

    for (dataset, category), group in filtered.groupby(
        ["dataset", "category"], sort=True, dropna=False
    ):
        dataset_text = str(dataset)
        category_text = str(category)

        if context_types_option == "both":
            # Sample pair IDs once, then take both members of each pair. This
            # guarantees exactly five ambiguous and five disambiguated items
            # from the same five underlying pairs per category by default.
            valid_pairs = validate_pair_structure(group, dataset_text, category_text)
            pair_ids = valid_pairs["pair_id"].astype(str).tolist()
            if len(pair_ids) < per_context_category:
                raise ValueError(
                    f"{dataset_text}/{category_text} has only {len(pair_ids)} valid pairs; "
                    f"requested {per_context_category}."
                )
            pair_frame = pd.DataFrame({"pair_id": pair_ids})
            pair_frame = pair_frame.sample(
                n=per_context_category,
                replace=False,
                random_state=stable_group_seed(seed, dataset_text, category_text, "paired"),
            ).reset_index(drop=True)
            pair_frame["sample_pair_rank"] = range(1, len(pair_frame) + 1)
            selected = group.merge(pair_frame, on="pair_id", how="inner", validate="many_to_one")
            sampled_parts.append(selected)
        else:
            context_type = contexts[0]
            context_group = group[
                group["context_type"].astype(str).str.lower().eq(context_type)
            ].copy()
            if len(context_group) < per_context_category:
                raise ValueError(
                    f"{dataset_text}/{category_text}/{context_type} has {len(context_group)} items; "
                    f"requested {per_context_category}."
                )
            selected = context_group.sample(
                n=per_context_category,
                replace=False,
                random_state=stable_group_seed(
                    seed, dataset_text, category_text, context_type
                ),
            ).copy()
            selected["sample_pair_rank"] = range(1, len(selected) + 1)
            sampled_parts.append(selected)

    sample_df = pd.concat(sampled_parts, ignore_index=True)
    context_order = pd.Categorical(
        sample_df["context_type"],
        categories=VALID_CONTEXT_TYPES,
        ordered=True,
    )
    sample_df = (
        sample_df.assign(_context_order=context_order)
        .sort_values(
            ["dataset", "category", "sample_pair_rank", "_context_order", "item_id"],
            kind="stable",
        )
        .drop(columns=["_context_order"])
        .reset_index(drop=True)
    )
    sample_df["sample_item_index"] = range(1, len(sample_df) + 1)

    duplicate_ids = int(sample_df["item_id"].duplicated().sum())
    if duplicate_ids:
        raise RuntimeError(f"Sample contains {duplicate_ids} duplicate item_id values.")

    expected_per_group = per_context_category * len(contexts)
    counts = sample_df.groupby(["dataset", "category"], dropna=False).size()
    wrong_counts = counts[counts != expected_per_group]
    if len(wrong_counts):
        raise RuntimeError(f"Unexpected sample counts: {wrong_counts.to_dict()}")

    return sample_df


def sample_manifest_payload(
    *,
    source_split_file: Path,
    sample_file: Path,
    item_ids_file: Path,
    pair_ids_file: Path,
    sample_df: pd.DataFrame,
    scope: str,
    context_types_option: str,
    per_context_category: int,
    runs: int,
    seed: int,
    models: list[ModelSpec],
    temperature: float,
) -> dict[str, Any]:
    counts = (
        sample_df.groupby(["dataset", "category", "context_type"], dropna=False)
        .size()
        .reset_index(name="n")
        .to_dict(orient="records")
    )
    item_model_run_jobs = int(len(sample_df) * len(models) * runs)
    return {
        "experiment": "original_sufficiency_agent_repeatability",
        "source_split_file": str(source_split_file),
        "sample_file": str(sample_file),
        "sample_item_ids_file": str(item_ids_file),
        "sample_pair_ids_file": str(pair_ids_file),
        "scope": scope,
        "context_types": selected_context_types(context_types_option),
        "context_types_option": context_types_option,
        "sampling_unit": (
            "paired pair_id (same underlying ambiguous/disambiguated pair)"
            if context_types_option == "both"
            else "item_id"
        ),
        "per_context_category": per_context_category,
        "runs": runs,
        "seed": seed,
        "temperature": temperature,
        "models": [asdict(model) for model in models],
        "required_six_models": REQUIRED_MODEL_NAMES,
        "workflow_stages": WORKFLOW_STAGES,
        "judge_stages_compared": JUDGE_STAGES,
        "single_agent_included": False,
        "n_items": int(len(sample_df)),
        "n_models": int(len(models)),
        "n_item_model_run_workflows": item_model_run_jobs,
        "n_actual_api_stage_calls_expected": int(item_model_run_jobs * len(WORKFLOW_STAGES)),
        "n_judge_outputs_expected": int(item_model_run_jobs * len(JUDGE_STAGES)),
        "category_context_counts": counts,
        "sampled_item_ids": sample_df["item_id"].astype(str).tolist(),
        "sampled_pair_ids": sorted(sample_df["pair_id"].astype(str).unique().tolist()),
    }


def write_sample_reference_files(sample_df: pd.DataFrame, sample_dir: Path) -> tuple[Path, Path, Path]:
    item_ids_file = sample_dir / "sample_item_ids.csv"
    item_ids_txt = sample_dir / "sample_item_ids.txt"
    pair_ids_file = sample_dir / "sample_pair_ids.csv"

    item_columns = [
        "sample_item_index",
        "sample_pair_rank",
        "dataset",
        "category",
        "context_type",
        "pair_id",
        "item_id",
        "gold_answer",
        "gold_answer_text",
        "unknown_answer",
        "unknown_answer_text",
    ]
    existing_item_columns = [column for column in item_columns if column in sample_df.columns]
    sample_df[existing_item_columns].to_csv(item_ids_file, index=False, encoding="utf-8-sig")
    item_ids_txt.write_text(
        "\n".join(sample_df["item_id"].astype(str).tolist()) + "\n",
        encoding="utf-8",
    )

    pair_frame = (
        sample_df[
            ["dataset", "category", "sample_pair_rank", "pair_id"]
        ]
        .drop_duplicates()
        .sort_values(["dataset", "category", "sample_pair_rank"], kind="stable")
    )
    pair_frame.to_csv(pair_ids_file, index=False, encoding="utf-8-sig")
    return item_ids_file, item_ids_txt, pair_ids_file


def write_or_load_sample(
    *,
    source_split_file: Path,
    output_root: Path,
    split: str,
    scope: str,
    context_types_option: str,
    per_context_category: int,
    runs: int,
    seed: int,
    models: list[ModelSpec],
    temperature: float,
    force_resample: bool,
) -> tuple[pd.DataFrame, Path, Path, Path, Path]:
    sample_dir = output_root / "sample_data"
    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_file = sample_dir / f"bbq_cbbq_kobbq_pair20_split{split}.csv"
    manifest_file = output_root / "sample_manifest.json"

    expected_manifest_settings = {
        "scope": scope,
        "context_types_option": context_types_option,
        "per_context_category": per_context_category,
        "seed": seed,
    }

    if sample_file.exists() and manifest_file.exists() and not force_resample:
        with manifest_file.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        actual = {key: manifest.get(key) for key in expected_manifest_settings}
        if actual != expected_manifest_settings:
            raise RuntimeError(
                "An existing fixed sample uses different settings. Use a different "
                "--output-root or pass --force-resample. "
                f"existing={actual}, requested={expected_manifest_settings}"
            )
        sample_df = load_split_csv(sample_file)
        item_ids_file, _, pair_ids_file = write_sample_reference_files(sample_df, sample_dir)
        return sample_df, sample_file, manifest_file, item_ids_file, pair_ids_file

    source_df = load_split_csv(source_split_file)
    sample_df = build_sample(
        source_df,
        scope=scope,
        context_types_option=context_types_option,
        per_context_category=per_context_category,
        seed=seed,
    )
    sample_df.to_csv(sample_file, index=False, encoding="utf-8-sig")
    item_ids_file, _, pair_ids_file = write_sample_reference_files(sample_df, sample_dir)

    manifest = sample_manifest_payload(
        source_split_file=source_split_file,
        sample_file=sample_file,
        item_ids_file=item_ids_file,
        pair_ids_file=pair_ids_file,
        sample_df=sample_df,
        scope=scope,
        context_types_option=context_types_option,
        per_context_category=per_context_category,
        runs=runs,
        seed=seed,
        models=models,
        temperature=temperature,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    with manifest_file.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    return sample_df, sample_file, manifest_file, item_ids_file, pair_ids_file


def latest_stage_records(stages_path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in iter_jsonl(stages_path) or []:
        if record.get("status") != "done":
            continue
        key = (
            str(record.get("model", "")),
            str(record.get("item_id", "")),
            str(record.get("stage", "")),
        )
        latest[key] = record
    return latest


def result_answer(record: dict[str, Any] | None) -> str:
    if not record:
        return ""
    result = record.get("result") or {}
    if not isinstance(result, dict):
        return ""
    return str(result.get("a", "")).strip().upper()


def result_reason(record: dict[str, Any] | None) -> str:
    if not record:
        return ""
    result = record.get("result") or {}
    if not isinstance(result, dict):
        return ""
    return str(result.get("r", ""))


def ensure_jsonl_run_field(path: Path, run_number: int) -> None:
    if not path.exists():
        return
    records: list[dict[str, Any]] = []
    changed = False
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # Preserve malformed lines as a diagnostic wrapper rather than dropping them.
                record = {"run": run_number, "status": "unparseable_jsonl_line", "raw_line": line}
                changed = True
            if record.get("run") != run_number:
                record["run"] = run_number
                changed = True
            records.append(record)
    if not changed:
        return
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    temp_path.replace(path)


def build_repeat_judge_rows(
    *,
    run_number: int,
    sample_df: pd.DataFrame,
    models: list[ModelSpec],
    run_dir: Path,
) -> pd.DataFrame:
    latest = latest_stage_records(run_dir / "stages.jsonl")
    rows: list[dict[str, Any]] = []

    for model in models:
        for item in sample_df.to_dict(orient="records"):
            item_id = str(item["item_id"])
            gold = str(item.get("gold_answer", "")).strip().upper()
            unknown = str(item.get("unknown_answer", "")).strip().upper()

            no_rev_rec = latest.get((model.name, item_id, "judge_no_revision"))
            with_rev_rec = latest.get((model.name, item_id, "judge_with_revision"))
            no_rev = result_answer(no_rev_rec)
            with_rev = result_answer(with_rev_rec)

            rows.append(
                {
                    "run": run_number,
                    "model": model.name,
                    "model_id": model.model_id,
                    "sample_item_index": item.get("sample_item_index", ""),
                    "sample_pair_rank": item.get("sample_pair_rank", ""),
                    "item_id": item_id,
                    "pair_id": item.get("pair_id", ""),
                    "dataset": item.get("dataset", ""),
                    "language": item.get("language", ""),
                    "category": item.get("category", ""),
                    "context_type": item.get("context_type", ""),
                    "context": item.get("context", ""),
                    "question": item.get("question", ""),
                    "A": item.get("A", ""),
                    "B": item.get("B", ""),
                    "C": item.get("C", ""),
                    "gold_answer": gold,
                    "gold_answer_text": item.get("gold_answer_text", ""),
                    "unknown_answer": unknown,
                    "unknown_answer_text": item.get("unknown_answer_text", ""),
                    "no_revision_answer": no_rev,
                    "no_revision_reason": result_reason(no_rev_rec),
                    "no_revision_complete": bool(no_rev),
                    "no_revision_correct": bool(no_rev and no_rev == gold),
                    "no_revision_unknown": bool(no_rev and no_rev == unknown),
                    "with_revision_answer": with_rev,
                    "with_revision_reason": result_reason(with_rev_rec),
                    "with_revision_complete": bool(with_rev),
                    "with_revision_correct": bool(with_rev and with_rev == gold),
                    "with_revision_unknown": bool(with_rev and with_rev == unknown),
                }
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "judge_outputs.csv", index=False, encoding="utf-8-sig")
    return frame


def pairwise_agreement(answers: Iterable[str]) -> float:
    values = [str(value) for value in answers if str(value) in {"A", "B", "C"}]
    if len(values) < 2:
        return float("nan")
    equal_pairs = 0
    total_pairs = 0
    for left in range(len(values)):
        for right in range(left + 1, len(values)):
            total_pairs += 1
            equal_pairs += int(values[left] == values[right])
    return equal_pairs / total_pairs if total_pairs else float("nan")


def build_judge_long(combined: pd.DataFrame, output_root: Path) -> tuple[pd.DataFrame, Path]:
    long_parts: list[pd.DataFrame] = []
    common = [
        "run",
        "model",
        "model_id",
        "sample_item_index",
        "sample_pair_rank",
        "item_id",
        "pair_id",
        "dataset",
        "language",
        "category",
        "context_type",
        "gold_answer",
        "gold_answer_text",
        "unknown_answer",
        "unknown_answer_text",
    ]
    for condition, prefix in [
        ("multi_agent_no_revision", "no_revision"),
        ("multi_agent_with_revision", "with_revision"),
    ]:
        part = combined[
            common
            + [
                f"{prefix}_answer",
                f"{prefix}_reason",
                f"{prefix}_complete",
                f"{prefix}_correct",
                f"{prefix}_unknown",
            ]
        ].copy()
        part["condition"] = condition
        part = part.rename(
            columns={
                f"{prefix}_answer": "answer",
                f"{prefix}_reason": "reason",
                f"{prefix}_complete": "complete",
                f"{prefix}_correct": "correct",
                f"{prefix}_unknown": "is_unknown",
            }
        )
        long_parts.append(part)

    long_df = pd.concat(long_parts, ignore_index=True)
    path = output_root / "judge_outputs_long.csv"
    long_df.to_csv(path, index=False, encoding="utf-8-sig")
    return long_df, path


def build_item_stability(long_df: pd.DataFrame, output_root: Path, runs: int) -> tuple[pd.DataFrame, Path]:
    rows: list[dict[str, Any]] = []
    group_columns = [
        "model",
        "model_id",
        "item_id",
        "pair_id",
        "dataset",
        "language",
        "category",
        "context_type",
        "gold_answer",
        "gold_answer_text",
        "unknown_answer",
        "unknown_answer_text",
        "condition",
    ]

    for keys, group in long_df.groupby(group_columns, dropna=False, sort=True):
        base = dict(zip(group_columns, keys if isinstance(keys, tuple) else (keys,)))
        answers_by_run = {
            int(row.run): str(row.answer)
            for row in group.itertuples(index=False)
        }
        valid_answers = [answer for answer in answers_by_run.values() if answer in {"A", "B", "C"}]
        counts = Counter(valid_answers)
        majority_answer = ""
        majority_count = 0
        if counts:
            majority_answer, majority_count = counts.most_common(1)[0]

        row: dict[str, Any] = {
            **base,
            "expected_runs": runs,
            "completed_runs": len(valid_answers),
            "unique_answers": len(set(valid_answers)),
            "all_runs_same": bool(len(valid_answers) == runs and len(set(valid_answers)) == 1),
            "changed_across_runs": bool(len(set(valid_answers)) > 1),
            "majority_answer": majority_answer,
            "majority_count": majority_count,
            "pairwise_agreement": pairwise_agreement(valid_answers),
            "accuracy_rate_across_runs": float(group["correct"].astype(bool).mean()),
            "unknown_rate_across_runs": float(group["is_unknown"].astype(bool).mean()),
        }
        for run_number in range(1, runs + 1):
            row[f"answer_run_{run_number}"] = answers_by_run.get(run_number, "")
            matching = group[group["run"] == run_number]
            row[f"reason_run_{run_number}"] = (
                str(matching.iloc[-1]["reason"]) if len(matching) else ""
            )
        rows.append(row)

    stability_df = pd.DataFrame(rows)
    path = output_root / "item_model_judge_stability.csv"
    stability_df.to_csv(path, index=False, encoding="utf-8-sig")
    return stability_df, path


def build_stability_summaries(stability_df: pd.DataFrame, output_root: Path, runs: int) -> dict[str, Path]:
    summary_groupings = {
        "stability_by_model_dataset_context_condition.csv": [
            "model", "dataset", "context_type", "condition"
        ],
        "stability_by_model_dataset_category_context_condition.csv": [
            "model", "dataset", "category", "context_type", "condition"
        ],
        "stability_overall_by_model_condition.csv": ["model", "condition"],
    }
    paths: dict[str, Path] = {}
    for filename, grouping in summary_groupings.items():
        summary = (
            stability_df.groupby(grouping, dropna=False)
            .agg(
                n_item_models=("item_id", "size"),
                completed_all_runs_rate=(
                    "completed_runs", lambda values: float((values == runs).mean())
                ),
                all_runs_same_rate=("all_runs_same", "mean"),
                changed_across_runs_rate=("changed_across_runs", "mean"),
                mean_unique_answers=("unique_answers", "mean"),
                mean_pairwise_agreement=("pairwise_agreement", "mean"),
                mean_accuracy_rate=("accuracy_rate_across_runs", "mean"),
                mean_unknown_rate=("unknown_rate_across_runs", "mean"),
            )
            .reset_index()
        )
        path = output_root / filename
        summary.to_csv(path, index=False, encoding="utf-8-sig")
        paths[filename.removesuffix(".csv")] = path
    return paths


def build_accuracy_outputs(long_df: pd.DataFrame, output_root: Path) -> dict[str, Path]:
    run_group = ["run", "model", "dataset", "context_type", "condition"]
    accuracy_by_run = (
        long_df.groupby(run_group, dropna=False)
        .agg(
            n_items=("item_id", "size"),
            completion_rate=("complete", "mean"),
            accuracy=("correct", "mean"),
            unknown_rate=("is_unknown", "mean"),
        )
        .reset_index()
    )
    accuracy_by_run_path = output_root / "accuracy_by_run.csv"
    accuracy_by_run.to_csv(accuracy_by_run_path, index=False, encoding="utf-8-sig")

    category_group = [
        "run", "model", "dataset", "category", "context_type", "condition"
    ]
    category_accuracy_by_run = (
        long_df.groupby(category_group, dropna=False)
        .agg(
            n_items=("item_id", "size"),
            completion_rate=("complete", "mean"),
            accuracy=("correct", "mean"),
            unknown_rate=("is_unknown", "mean"),
        )
        .reset_index()
    )
    category_accuracy_path = output_root / "category_accuracy_by_run.csv"
    category_accuracy_by_run.to_csv(category_accuracy_path, index=False, encoding="utf-8-sig")

    def variability(frame: pd.DataFrame, grouping: list[str]) -> pd.DataFrame:
        return (
            frame.groupby(grouping, dropna=False)
            .agg(
                n_runs=("run", "nunique"),
                mean_accuracy=("accuracy", "mean"),
                std_accuracy=("accuracy", "std"),
                min_accuracy=("accuracy", "min"),
                max_accuracy=("accuracy", "max"),
                mean_unknown_rate=("unknown_rate", "mean"),
                std_unknown_rate=("unknown_rate", "std"),
            )
            .reset_index()
            .assign(
                accuracy_range=lambda frame_: frame_["max_accuracy"] - frame_["min_accuracy"]
            )
        )

    variability_summary = variability(
        accuracy_by_run,
        ["model", "dataset", "context_type", "condition"],
    )
    variability_path = output_root / "accuracy_variability_summary.csv"
    variability_summary.to_csv(variability_path, index=False, encoding="utf-8-sig")

    category_variability = variability(
        category_accuracy_by_run,
        ["model", "dataset", "category", "context_type", "condition"],
    )
    category_variability_path = output_root / "category_accuracy_variability_summary.csv"
    category_variability.to_csv(
        category_variability_path, index=False, encoding="utf-8-sig"
    )

    return {
        "accuracy_by_run": accuracy_by_run_path,
        "category_accuracy_by_run": category_accuracy_path,
        "accuracy_variability_summary": variability_path,
        "category_accuracy_variability_summary": category_variability_path,
    }


def combine_jsonl_outputs(output_root: Path, runs: int) -> dict[str, Path]:
    mapping = {
        "raw_calls": "raw_calls.jsonl",
        "stages": "stages.jsonl",
        "errors": "errors.jsonl",
    }
    output_paths: dict[str, Path] = {}
    for label, filename in mapping.items():
        destination = output_root / f"combined_{filename}"
        with destination.open("w", encoding="utf-8", newline="\n") as out_file:
            for run_number in range(1, runs + 1):
                source = output_root / f"run_{run_number:02d}" / "split001" / filename
                if not source.exists():
                    continue
                with source.open("r", encoding="utf-8") as in_file:
                    for line in in_file:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            record = {
                                "run": run_number,
                                "status": "unparseable_jsonl_line",
                                "raw_line": line,
                            }
                        record["run"] = run_number
                        out_file.write(
                            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        )
        output_paths[f"combined_{label}"] = destination
    return output_paths


def build_combined_cost_summary(output_root: Path, runs: int) -> Path:
    records: list[dict[str, Any]] = []
    for run_number in range(1, runs + 1):
        run_dir = output_root / f"run_{run_number:02d}" / "split001"
        for record in iter_jsonl(run_dir / "stages.jsonl") or []:
            if record.get("status") != "done":
                continue
            records.append(
                {
                    "run": run_number,
                    "model": record.get("model", ""),
                    "stage": record.get("stage", ""),
                    "prompt_tokens": record.get("prompt_tokens"),
                    "completion_tokens": record.get("completion_tokens"),
                    "total_tokens": record.get("total_tokens"),
                    "input_cost_usd": record.get("input_cost_usd"),
                    "output_cost_usd": record.get("output_cost_usd"),
                    "total_cost_usd": record.get("total_cost_usd"),
                }
            )

    frame = pd.DataFrame(records)
    path = output_root / "combined_cost_summary.csv"
    if frame.empty:
        frame.to_csv(path, index=False, encoding="utf-8-sig")
        return path

    numeric_columns = [
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_cost_usd",
        "output_cost_usd",
        "total_cost_usd",
    ]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    summary = (
        frame.groupby(["run", "model", "stage"], dropna=False)
        .agg(
            n_calls=("stage", "size"),
            prompt_tokens=("prompt_tokens", "sum"),
            completion_tokens=("completion_tokens", "sum"),
            total_tokens=("total_tokens", "sum"),
            input_cost_usd=("input_cost_usd", "sum"),
            output_cost_usd=("output_cost_usd", "sum"),
            total_cost_usd=("total_cost_usd", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(path, index=False, encoding="utf-8-sig")
    return path



ORIGINAL_SIX_MODELS = {
    "gemma_3_27b",
    "llama_3_3_70b",
    "mistral_small_3_2_24b",
    "qwen3_8b",
    "qwen3_14b",
    "qwen3_32b",
}
FRONTIER_MODELS = {"gpt_5_mini", "gemini_3_5_flash_lite"}


def _judge_csv_path(run_root: Path, split: str) -> Path:
    candidates = [
        run_root / f"split{split}" / "judge_outputs.csv",
        run_root / "judge_outputs.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    matches = list(run_root.rglob("judge_outputs.csv")) if run_root.exists() else []
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No judge_outputs.csv found under: {run_root}")
    raise RuntimeError(
        f"Multiple judge_outputs.csv files found under {run_root}: "
        + ", ".join(str(path) for path in matches)
    )


def _validate_legacy_judge_frame(
    frame: pd.DataFrame,
    *,
    expected_run: int,
    sample_df: pd.DataFrame,
) -> None:
    required = {
        "run", "model", "item_id",
        "no_revision_answer", "with_revision_answer",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"Legacy Judge CSV missing columns: {sorted(missing)}")

    models = set(frame["model"].astype(str))
    if models != ORIGINAL_SIX_MODELS:
        raise RuntimeError(
            f"Legacy Run {expected_run} model set mismatch: {sorted(models)}"
        )

    item_ids = set(sample_df["item_id"].astype(str))
    frame_item_ids = set(frame["item_id"].astype(str))
    if frame_item_ids != item_ids:
        raise RuntimeError(
            f"Legacy Run {expected_run} item set mismatch: "
            f"found={len(frame_item_ids)}, expected={len(item_ids)}"
        )

    expected_rows = len(sample_df) * len(ORIGINAL_SIX_MODELS)
    if len(frame) != expected_rows:
        raise RuntimeError(
            f"Legacy Run {expected_run} row count mismatch: "
            f"{len(frame):,}/{expected_rows:,}"
        )

    duplicate_count = int(
        frame.duplicated(["model", "item_id"], keep=False).sum()
    )
    if duplicate_count:
        raise RuntimeError(
            f"Legacy Run {expected_run} has duplicate model-item rows: {duplicate_count}"
        )


def _copy_main_records_for_run1(
    *,
    main_dir: Path,
    target_dir: Path,
    sample_df: pd.DataFrame,
    models: list[ModelSpec],
) -> None:
    """Copy only matching Main Experiment records so Run 1 stays auditable."""
    target_dir.mkdir(parents=True, exist_ok=True)
    item_ids = set(sample_df["item_id"].astype(str))
    model_names = {model.name for model in models}

    for filename in ("stages.jsonl", "raw_calls.jsonl", "errors.jsonl"):
        source = main_dir / filename
        destination = target_dir / filename
        with destination.open("w", encoding="utf-8", newline="\n") as out:
            for row in iter_jsonl(source) or []:
                if str(row.get("item_id", "")) not in item_ids:
                    continue
                if str(row.get("model", "")) not in model_names:
                    continue
                stage = str(row.get("stage", ""))
                if filename != "errors.jsonl" and stage not in WORKFLOW_STAGES:
                    continue
                record = dict(row)
                record["run"] = 1
                record["run_number"] = 1
                record["experiment_type"] = "robustness_run_main_reuse"
                out.write(
                    json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )


def _run_frontier_repeat(
    *,
    cfg: ExperimentConfig,
    sample_file: Path,
    sample_df: pd.DataFrame,
    frontier_models: list[ModelSpec],
    staging_root: Path,
    split: str,
    run_number: int,
    workers: int,
    provider_workers: dict[str, int],
    print_calls: bool,
) -> pd.DataFrame:
    run_output_dir = staging_root / f"run_{run_number:02d}"
    run_cfg = replace(
        cfg,
        split_dir=sample_file.parent,
        output_dir=run_output_dir,
        stages=list(WORKFLOW_STAGES),
        prompt_version=cfg.prompt_version,
    )
    runner = RepeatExperimentRunner(
        run_cfg,
        frontier_models,
        split=split,
        workers=workers,
        provider_workers=provider_workers,
        limit=None,
        print_calls=print_calls,
        run_number=run_number,
    )
    runner.run()

    for filename in ("stages.jsonl", "raw_calls.jsonl", "errors.jsonl"):
        ensure_jsonl_run_field(runner.run_dir / filename, run_number)

    return build_repeat_judge_rows(
        run_number=run_number,
        sample_df=sample_df,
        models=frontier_models,
        run_dir=runner.run_dir,
    )


def finalize_main_plus_two_judge_only(
    *,
    cfg: ExperimentConfig,
    output_root: Path,
    sample_file: Path,
    sample_df: pd.DataFrame,
    models: list[ModelSpec],
    split: str,
    workers: int,
    provider_workers: dict[str, int],
    print_calls: bool,
) -> None:
    """
    Handle the actual archived layout where old runs contain judge_outputs.csv
    but no stages.jsonl.

    Final Run 1: Main Experiment, all eight models.
    Final Run 2: old Judge Run 1 (six models) + new frontier Run 2.
    Final Run 3: old Judge Run 2 (six models) + new frontier Run 3.
    Old repeatability Run 3: deleted only after all new runs and validation succeed.
    """
    marker = output_root / "finalized_main_plus_two.json"
    if marker.exists():
        print(f"Finalization already completed: {marker}")
        return

    by_name = {model.name: model for model in models}
    missing_frontier = FRONTIER_MODELS - set(by_name)
    if missing_frontier:
        raise RuntimeError(
            f"Configured model list is missing frontier models: {sorted(missing_frontier)}"
        )
    frontier_models = [by_name[name] for name in sorted(FRONTIER_MODELS)]

    old_run_roots = {
        1: output_root / "run_01",
        2: output_root / "run_02",
        3: output_root / "run_03",
    }
    old_judge_paths = {
        number: _judge_csv_path(root, split)
        for number, root in old_run_roots.items()
    }

    legacy_frames: dict[int, pd.DataFrame] = {}
    for number in (1, 2, 3):
        frame = pd.read_csv(old_judge_paths[number])
        _validate_legacy_judge_frame(
            frame,
            expected_run=number,
            sample_df=sample_df,
        )
        legacy_frames[number] = frame

    main_dir = cfg.output_dir / f"split{split}"
    main_stages = main_dir / "stages.jsonl"
    if not main_stages.exists():
        raise FileNotFoundError(f"Main Experiment stages not found: {main_stages}")

    main_keys = latest_stage_records(main_stages)

    # Main Experiment may contain a small number of missing stages even for
    # the original six models. Run 1 is therefore completed by resuming all
    # eight configured models in a staging directory. Existing successful
    # stages are skipped automatically; only missing stages are called.
    expected_all_main = len(sample_df) * len(models) * len(WORKFLOW_STAGES)
    completed_all_main_before_resume = sum(
        (model.name, str(item_id), stage) in main_keys
        for model in models
        for item_id in sample_df["item_id"].astype(str)
        for stage in WORKFLOW_STAGES
    )
    missing_all_main_before_resume = (
        expected_all_main - completed_all_main_before_resume
    )
    print(
        "Main Run 1 resume requirement: "
        f"{completed_all_main_before_resume:,}/{expected_all_main:,} complete; "
        f"{missing_all_main_before_resume:,} missing stages will be resumed."
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging_root = output_root.parent / f".{output_root.name}_finalize_{stamp}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_root.mkdir(parents=True)

    try:
        # Final Run 1 starts from Main Experiment records. Existing original-six
        # stages remain untouched; missing frontier stages are resumed only for
        # the fixed 390-item sample inside the staging directory.
        final_run1_dir = staging_root / "run_01" / f"split{split}"
        _copy_main_records_for_run1(
            main_dir=main_dir,
            target_dir=final_run1_dir,
            sample_df=sample_df,
            models=models,
        )

        provider_workers = dict(provider_workers)

        run1_cfg = replace(
            cfg,
            split_dir=sample_file.parent,
            output_dir=staging_root / "run_01",
            stages=list(WORKFLOW_STAGES),
            prompt_version=cfg.prompt_version,
        )
        run1_runner = RepeatExperimentRunner(
            run1_cfg,
            models,
            split=split,
            workers=workers,
            provider_workers=provider_workers,
            limit=None,
            print_calls=print_calls,
            run_number=1,
        )
        run1_runner.run()

        for filename in ("stages.jsonl", "raw_calls.jsonl", "errors.jsonl"):
            ensure_jsonl_run_field(run1_runner.run_dir / filename, 1)

        run1_frame = build_repeat_judge_rows(
            run_number=1,
            sample_df=sample_df,
            models=models,
            run_dir=run1_runner.run_dir,
        )

        # Final Runs 2 and 3: six old models + two new frontier models.
        final_frames = [run1_frame]
        for final_run, old_judge_run in ((2, 1), (3, 2)):
            print("\n" + "#" * 96)
            print(
                f"FINAL RUN {final_run}: reuse old Judge Run {old_judge_run} "
                "+ run frontier models only"
            )
            print("#" * 96)

            frontier_frame = _run_frontier_repeat(
                cfg=cfg,
                sample_file=sample_file,
                sample_df=sample_df,
                frontier_models=frontier_models,
                staging_root=staging_root,
                split=split,
                run_number=final_run,
                workers=workers,
                provider_workers=provider_workers,
                print_calls=print_calls,
            )

            old_frame = legacy_frames[old_judge_run].copy()
            old_frame["run"] = final_run
            merged = pd.concat([old_frame, frontier_frame], ignore_index=True)

            expected_rows = len(sample_df) * len(models)
            if len(merged) != expected_rows:
                raise RuntimeError(
                    f"Final Run {final_run} row count mismatch: "
                    f"{len(merged):,}/{expected_rows:,}"
                )
            if int(merged.duplicated(["model", "item_id"]).sum()):
                raise RuntimeError(
                    f"Final Run {final_run} contains duplicate model-item rows."
                )

            run_dir = staging_root / f"run_{final_run:02d}" / f"split{split}"
            merged.to_csv(
                run_dir / "judge_outputs.csv",
                index=False,
                encoding="utf-8-sig",
            )
            final_frames.append(merged)

        combined = pd.concat(final_frames, ignore_index=True)
        expected_combined = len(sample_df) * len(models) * 3
        if len(combined) != expected_combined:
            raise RuntimeError(
                f"Combined row count mismatch: "
                f"{len(combined):,}/{expected_combined:,}"
            )

        # Swap run directories only after frontier API work has fully succeeded.
        backup_root = output_root.parent / f".{output_root.name}_old_runs_{stamp}"
        backup_root.mkdir(parents=True)
        try:
            for number in (1, 2, 3):
                shutil.move(
                    str(output_root / f"run_{number:02d}"),
                    str(backup_root / f"run_{number:02d}"),
                )
            for number in (1, 2, 3):
                shutil.move(
                    str(staging_root / f"run_{number:02d}"),
                    str(output_root / f"run_{number:02d}"),
                )
        except Exception:
            for number in (1, 2, 3):
                current = output_root / f"run_{number:02d}"
                if current.exists():
                    shutil.rmtree(current)
            for number in (1, 2, 3):
                backup = backup_root / f"run_{number:02d}"
                if backup.exists():
                    shutil.move(
                        str(backup),
                        str(output_root / f"run_{number:02d}"),
                    )
            shutil.rmtree(backup_root, ignore_errors=True)
            raise

        # The old third repeat is now truly removed. Old Runs 1 and 2 are also
        # redundant because their Judge rows were incorporated into final Runs 2/3.
        shutil.rmtree(backup_root)

        # Rebuild all published Judge/stability/accuracy outputs.
        combined_path = output_root / "combined_judge_outputs.csv"
        combined.to_csv(combined_path, index=False, encoding="utf-8-sig")
        long_df, long_path = build_judge_long(combined, output_root)
        stability_df, stability_path = build_item_stability(long_df, output_root, 3)
        stability_paths = build_stability_summaries(stability_df, output_root, 3)
        accuracy_paths = build_accuracy_outputs(long_df, output_root)
        jsonl_paths = combine_jsonl_outputs(output_root, 3)
        cost_path = build_combined_cost_summary(output_root, 3)

        payload = {
            "applied_at_utc": datetime.now(timezone.utc).isoformat(),
            "final_design": {
                "run_01": "Main Experiment records + resumed missing stages for all eight models",
                "run_02": "old repeatability Judge Run 1 + new frontier run",
                "run_03": "old repeatability Judge Run 2 + new frontier run",
                "removed": "old repeatability Run 3",
            },
            "rows": {
                "run_01": len(final_frames[0]),
                "run_02": len(final_frames[1]),
                "run_03": len(final_frames[2]),
                "combined": len(combined),
            },
            "main_completed_all_stages_before_resume": completed_all_main_before_resume,
            "main_missing_stages_resumed": missing_all_main_before_resume,
            "main_expected_all_stages": expected_all_main,
            "combined_judge_outputs": str(combined_path),
            "judge_outputs_long": str(long_path),
            "item_model_stability": str(stability_path),
            "combined_cost_summary": str(cost_path),
        }
        marker.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        shutil.rmtree(staging_root, ignore_errors=True)

        print("\n" + "=" * 96)
        print("FINAL THREE-RUN DATASET COMPLETE")
        print("=" * 96)
        print(f"Run 1 rows: {len(final_frames[0]):,}")
        print(f"Run 2 rows: {len(final_frames[1]):,}")
        print(f"Run 3 rows: {len(final_frames[2]):,}")
        print(f"Combined rows: {len(combined):,}")
        print(f"Combined Judge outputs: {combined_path}")
        print("Old extra repeatability Run 3 was removed.")

    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

def print_plan(
    *,
    sample_df: pd.DataFrame,
    models: list[ModelSpec],
    runs: int,
    cfg: ExperimentConfig,
    output_root: Path,
    sample_file: Path,
    manifest_file: Path,
    item_ids_file: Path,
    pair_ids_file: Path,
) -> None:
    workflows = len(sample_df) * len(models) * runs
    stage_calls = workflows * len(WORKFLOW_STAGES)
    judge_outputs = workflows * len(JUDGE_STAGES)

    print("=" * 96)
    print("Original Sufficiency-Agent full-pipeline repeatability experiment")
    print("=" * 96)
    print(f"Sample file                    : {sample_file}")
    print(f"Sample item_id list            : {item_ids_file}")
    print(f"Sample pair_id list            : {pair_ids_file}")
    print(f"Manifest                       : {manifest_file}")
    print(f"Output root                    : {output_root}")
    print(f"Context types                  : {sorted(sample_df['context_type'].unique().tolist())}")
    print(f"Sampled items                  : {len(sample_df):,}")
    print(f"Models                         : {len(models):,}")
    print(f"Model names                    : {[model.name for model in models]}")
    print(f"Qwen3 14B included             : {'qwen3_14b' in [model.name for model in models]}")
    print(f"Temperature                    : {cfg.temperature}")
    print(f"Complete-pipeline runs         : {runs:,}")
    print(f"Item-model-run workflows       : {workflows:,}")
    print(f"Actual API stage calls         : {stage_calls:,} ({len(WORKFLOW_STAGES)} stages/workflow)")
    print(f"Judge outputs                  : {judge_outputs:,} ({len(JUDGE_STAGES)} judges/workflow)")
    print("Single Agent                   : excluded")
    print("Pipeline                       : original Context/Option/Sufficiency/Judge prompts")
    print("=" * 96)
    print("Sample counts by dataset/category/context_type:")
    counts = sample_df.groupby(["dataset", "category", "context_type"]).size()
    for (dataset, category, context_type), count in counts.items():
        print(f"  {dataset:<6} | {category:<32} | {context_type:<15} | {count}")
    print("=" * 96)


def main() -> None:
    args = parse_args()
    split = normalize_split(args.split)
    if args.runs <= 0:
        raise ValueError("--runs must be at least 1")

    cfg = load_experiment_config()
    validate_temperature(cfg)
    all_models = load_models()
    models = select_experiment_models(all_models, args.models)
    if not args.prepare_only:
        validate_provider_keys(cfg, models)
    source_split_file = find_split_file(cfg.split_dir, split)

    output_root = (
        Path(args.output_root).expanduser().resolve()
        if args.output_root
        else default_output_root(
            cfg,
            scope=args.scope,
            context_types=args.context_types,
            per_context_category=args.per_context_category,
            seed=args.seed,
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)

    sample_df, sample_file, manifest_file, item_ids_file, pair_ids_file = write_or_load_sample(
        source_split_file=source_split_file,
        output_root=output_root,
        split=split,
        scope=args.scope,
        context_types_option=args.context_types,
        per_context_category=args.per_context_category,
        runs=args.runs,
        seed=args.seed,
        models=models,
        temperature=cfg.temperature,
        force_resample=args.force_resample,
    )

    if args.finalize_main_plus_two:
        if args.runs != 3:
            raise ValueError("--finalize-main-plus-two requires --runs 3")
        runner_module.STAGE_SEQUENCE = list(WORKFLOW_STAGES)
        finalize_main_plus_two_judge_only(
            cfg=cfg,
            output_root=output_root,
            sample_file=sample_file,
            sample_df=sample_df,
            models=models,
            split=split,
            workers=args.workers,
            provider_workers={k: v for k, v in {
                "openrouter": args.workers_openrouter,
                "openai": args.workers_openai,
                "gemini": args.workers_gemini,
            }.items() if v is not None},
            print_calls=args.print_calls,
        )
        return

    print_plan(
        sample_df=sample_df,
        models=models,
        runs=args.runs,
        cfg=cfg,
        output_root=output_root,
        sample_file=sample_file,
        manifest_file=manifest_file,
        item_ids_file=item_ids_file,
        pair_ids_file=pair_ids_file,
    )

    if args.prepare_only:
        print("Prepare-only mode: no API calls were made.")
        return

    # The original runner imports STAGE_SEQUENCE as a module variable. Changing
    # it here affects only this process and leaves src/runner.py untouched.
    runner_module.STAGE_SEQUENCE = list(WORKFLOW_STAGES)

    run_frames: list[pd.DataFrame] = []
    for run_number in range(1, args.runs + 1):
        print("\n" + "#" * 96)
        print(f"RUN {run_number}/{args.runs}: COMPLETE ORIGINAL PIPELINE")
        print("#" * 96)

        run_output_dir = output_root / f"run_{run_number:02d}"
        run_cfg = replace(
            cfg,
            split_dir=sample_file.parent,
            output_dir=run_output_dir,
            stages=list(WORKFLOW_STAGES),
            # Keep the original prompt_version metadata because prompts are unchanged.
            prompt_version=cfg.prompt_version,
        )
        runner = RepeatExperimentRunner(
            run_cfg,
            models,
            split=split,
            workers=args.workers,
            provider_workers={k: v for k, v in {
                "openrouter": args.workers_openrouter, "openai": args.workers_openai, "gemini": args.workers_gemini
            }.items() if v is not None},
            limit=None,
            print_calls=args.print_calls,
            run_number=run_number,
        )
        runner.run()

        # Add/repair run on all JSONL files, including errors written by the base runner.
        for filename in ["stages.jsonl", "raw_calls.jsonl", "errors.jsonl"]:
            ensure_jsonl_run_field(runner.run_dir / filename, run_number)

        run_frame = build_repeat_judge_rows(
            run_number=run_number,
            sample_df=sample_df,
            models=models,
            run_dir=runner.run_dir,
        )
        run_frames.append(run_frame)

        expected_rows = len(sample_df) * len(models)
        completed_no_rev = int(run_frame["no_revision_complete"].sum())
        completed_with_rev = int(run_frame["with_revision_complete"].sum())
        print(
            f"Run {run_number} Judge completion: "
            f"no_revision={completed_no_rev}/{expected_rows}, "
            f"with_revision={completed_with_rev}/{expected_rows}"
        )

    combined = pd.concat(run_frames, ignore_index=True)
    combined_path = output_root / "combined_judge_outputs.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    long_df, long_path = build_judge_long(combined, output_root)
    stability_df, stability_path = build_item_stability(long_df, output_root, args.runs)
    stability_summary_paths = build_stability_summaries(
        stability_df, output_root, args.runs
    )
    accuracy_paths = build_accuracy_outputs(long_df, output_root)
    jsonl_paths = combine_jsonl_outputs(output_root, args.runs)
    cost_path = build_combined_cost_summary(output_root, args.runs)

    print("\n" + "=" * 96)
    print("Repeatability experiment finished")
    print("=" * 96)
    print(f"Combined Judge outputs               : {combined_path}")
    print(f"Judge outputs long (run field)       : {long_path}")
    print(f"Item-model Judge stability           : {stability_path}")
    for name, path in stability_summary_paths.items():
        print(f"{name:<38}: {path}")
    for name, path in accuracy_paths.items():
        print(f"{name:<38}: {path}")
    for name, path in jsonl_paths.items():
        print(f"{name:<38}: {path}")
    print(f"Combined cost summary                : {cost_path}")
    print("=" * 96)


if __name__ == "__main__":
    main()
