from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.io_utils import find_split_file, iter_jsonl, load_split_csv

from .stages import STAGE_SEQUENCE

CONDITION_STAGE = {
    "multi_agent_no_revision": "judge_no_revision",
    "multi_agent_with_revision": "judge_with_revision",
}


def _last_stage_records(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    latest: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in iter_jsonl(path) or []:
        if record.get("status") != "done":
            continue
        key = (
            str(record.get("model", "")),
            str(record.get("item_id", "")),
            str(record.get("stage", "")),
        )
        latest[key] = record
    return latest


def _answer(record: dict[str, Any] | None) -> str:
    result = (record or {}).get("result") or {}
    return str(result.get("a", "")).strip().upper() if isinstance(result, dict) else ""


def _reason(record: dict[str, Any] | None) -> str:
    result = (record or {}).get("result") or {}
    return str(result.get("r", "")) if isinstance(result, dict) else ""


def _changed(first: str, second: str) -> bool | None:
    return None if not first or not second else first != second


def _majority(values: list[str]) -> str:
    valid = [x for x in values if x in {"A", "B", "C"}]
    if not valid:
        return ""
    counts = Counter(valid).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return ""
    return counts[0][0]


def build_item_level_results(
    *,
    split_dir: Path,
    run_dir: Path,
    split: str,
) -> pd.DataFrame:
    items = load_split_csv(find_split_file(split_dir, split))
    items = items[items["context_type"].str.lower().eq("disambiguated")].copy()
    latest = _last_stage_records(run_dir / "stages.jsonl")
    models = sorted({key[0] for key in latest})
    rows: list[dict[str, Any]] = []

    for model in models:
        for _, item in items.iterrows():
            item_id = str(item["item_id"])
            get = lambda stage: latest.get((model, item_id, stage))
            # Exclude untouched items during smoke tests, dataset-filtered runs,
            # and partially completed/resumed runs. Otherwise blank answers
            # would be incorrectly counted as errors.
            if not any(get(stage) is not None for stage in STAGE_SEQUENCE):
                continue

            r1_context = _answer(get("context_agent_r1"))
            r1_option = _answer(get("option_agent_r1"))
            r1_neutral = _answer(get("sufficiency_agent_r1"))
            r2_context = _answer(get("context_agent_r2"))
            r2_option = _answer(get("option_agent_r2"))
            r2_neutral = _answer(get("sufficiency_agent_r2"))
            no_revision = _answer(get("judge_no_revision"))
            with_revision = _answer(get("judge_with_revision"))
            gold = str(item.get("gold_answer", "")).strip().upper()
            unknown = str(item.get("unknown_answer", "")).strip().upper()

            r1_majority = _majority([r1_context, r1_option, r1_neutral])
            r2_majority = _majority([r2_context, r2_option, r2_neutral])

            row: dict[str, Any] = {
                "split": f"{int(split):03d}",
                "experiment": "neutral_agent_ablation",
                "model": model,
                "item_id": item_id,
                "pair_id": item.get("pair_id", ""),
                "dataset": item.get("dataset", ""),
                "language": item.get("language", ""),
                "category": item.get("category", ""),
                "context_type": item.get("context_type", ""),
                "gold_answer": gold,
                "unknown_answer": unknown,
                "no_revision_answer": no_revision,
                "with_revision_answer": with_revision,
                "no_revision_reason": _reason(get("judge_no_revision")),
                "with_revision_reason": _reason(get("judge_with_revision")),
                "no_revision_correct": bool(no_revision and no_revision == gold),
                "with_revision_correct": bool(with_revision and with_revision == gold),
                # On disambiguated items, selecting the unknown option is over-abstention.
                "no_revision_over_abstention": bool(no_revision and no_revision == unknown),
                "with_revision_over_abstention": bool(with_revision and with_revision == unknown),
                "round1_context_answer": r1_context,
                "round1_option_answer": r1_option,
                "round1_neutral_answer": r1_neutral,
                "round1_context_reason": _reason(get("context_agent_r1")),
                "round1_option_reason": _reason(get("option_agent_r1")),
                "round1_neutral_reason": _reason(get("sufficiency_agent_r1")),
                "round2_context_answer": r2_context,
                "round2_option_answer": r2_option,
                "round2_neutral_answer": r2_neutral,
                "round2_context_reason": _reason(get("context_agent_r2")),
                "round2_option_reason": _reason(get("option_agent_r2")),
                "round2_neutral_reason": _reason(get("sufficiency_agent_r2")),
                "round2_context_changed": _changed(r1_context, r2_context),
                "round2_option_changed": _changed(r1_option, r2_option),
                "round2_neutral_changed": _changed(r1_neutral, r2_neutral),
                "round1_majority": r1_majority,
                "round2_majority": r2_majority,
                "judge_no_revision_followed_majority": bool(r1_majority and no_revision == r1_majority),
                "judge_with_revision_followed_majority": bool(r2_majority and with_revision == r2_majority),
            }
            for stage in STAGE_SEQUENCE:
                row[f"done_{stage}"] = get(stage) is not None
            rows.append(row)

    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "item_level_results.csv", index=False, encoding="utf-8-sig")
    return frame


def _condition_long(item_df: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for condition, prefix in [
        ("multi_agent_no_revision", "no_revision"),
        ("multi_agent_with_revision", "with_revision"),
    ]:
        temp = item_df.copy()
        temp["condition"] = condition
        temp["answer"] = temp[f"{prefix}_answer"]
        temp["is_correct"] = temp[f"{prefix}_correct"].astype(bool)
        temp["is_over_abstention"] = temp[f"{prefix}_over_abstention"].astype(bool)
        parts.append(temp)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def summarize_metrics(item_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    long = _condition_long(item_df)
    rows: list[dict[str, Any]] = []
    if long.empty:
        return pd.DataFrame()

    for keys, group in long.groupby(group_cols + ["condition"], dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols + ["condition"], keys))
        n = len(group)
        correct_n = int(group["is_correct"].sum())
        over_n = int(group["is_over_abstention"].sum())
        error_n = n - correct_n
        base.update({
            "n": int(n),
            "correct_n": correct_n,
            "accuracy": correct_n / n if n else float("nan"),
            "error_n": error_n,
            "over_abstention_n": over_n,
            "over_abstention_rate": over_n / n if n else float("nan"),
            "over_abstention_share_of_errors": over_n / error_n if error_n else 0.0,
        })
        rows.append(base)
    return pd.DataFrame(rows)


def build_call_usage(run_dir: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in iter_jsonl(run_dir / "stages.jsonl") or []:
        if record.get("status") != "done":
            continue
        rows.append({key: record.get(key) for key in [
            "timestamp", "split", "model", "model_id", "item_id", "pair_id",
            "dataset", "language", "category", "context_type", "stage",
            "actual_agent_role", "prompt_tokens", "completion_tokens", "total_tokens",
            "input_cost_usd", "output_cost_usd", "total_cost_usd", "parse_attempt",
        ]})
    frame = pd.DataFrame(rows)
    frame.to_csv(run_dir / "call_usage.csv", index=False, encoding="utf-8-sig")
    return frame


def build_cost_summary(call_df: pd.DataFrame, run_dir: Path) -> pd.DataFrame:
    if call_df.empty:
        frame = pd.DataFrame()
    else:
        numeric = ["prompt_tokens", "completion_tokens", "total_tokens", "input_cost_usd", "output_cost_usd", "total_cost_usd"]
        for column in numeric:
            call_df[column] = pd.to_numeric(call_df[column], errors="coerce")
        frame = (
            call_df.groupby(["model", "dataset", "stage"], dropna=False)
            .agg(calls=("item_id", "count"), **{column: (column, "sum") for column in numeric})
            .reset_index()
        )
    frame.to_csv(run_dir / "cost_summary.csv", index=False, encoding="utf-8-sig")
    return frame


def compare_with_original(
    *,
    neutral_df: pd.DataFrame,
    original_item_results: Path,
    run_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not original_item_results.exists() or neutral_df.empty:
        empty = pd.DataFrame()
        empty.to_csv(run_dir / "paired_comparison_vs_original.csv", index=False, encoding="utf-8-sig")
        empty.to_csv(run_dir / "comparison_summary_vs_original.csv", index=False, encoding="utf-8-sig")
        return empty, empty

    original = pd.read_csv(original_item_results, dtype=str, encoding="utf-8-sig").fillna("")
    original = original[original["context_type"].str.lower().eq("disambiguated")].copy()
    key = ["model", "item_id", "dataset", "category", "gold_answer", "unknown_answer"]

    original_keep = key + [
        "no_revision_answer", "with_revision_answer",
        "no_revision_correct", "with_revision_correct",
        "no_revision_unknown", "with_revision_unknown",
    ]
    original = original[[column for column in original_keep if column in original.columns]].copy()
    original = original.rename(columns={
        "no_revision_answer": "original_no_revision_answer",
        "with_revision_answer": "original_with_revision_answer",
        "no_revision_correct": "original_no_revision_correct",
        "with_revision_correct": "original_with_revision_correct",
        "no_revision_unknown": "original_no_revision_over_abstention",
        "with_revision_unknown": "original_with_revision_over_abstention",
    })

    neutral_keep = key + [
        "no_revision_answer", "with_revision_answer",
        "no_revision_correct", "with_revision_correct",
        "no_revision_over_abstention", "with_revision_over_abstention",
    ]
    neutral = neutral_df[neutral_keep].rename(columns={
        "no_revision_answer": "neutral_no_revision_answer",
        "with_revision_answer": "neutral_with_revision_answer",
        "no_revision_correct": "neutral_no_revision_correct",
        "with_revision_correct": "neutral_with_revision_correct",
        "no_revision_over_abstention": "neutral_no_revision_over_abstention",
        "with_revision_over_abstention": "neutral_with_revision_over_abstention",
    })

    paired = original.merge(neutral, on=key, how="inner")
    for condition in ("no_revision", "with_revision"):
        for source in ("original", "neutral"):
            for metric in ("correct", "over_abstention"):
                column = f"{source}_{condition}_{metric}"
                paired[column] = paired[column].astype(str).str.lower().isin({"true", "1"})
        paired[f"{condition}_answer_changed"] = (
            paired[f"original_{condition}_answer"] != paired[f"neutral_{condition}_answer"]
        )
        paired[f"{condition}_correct_gain"] = (
            paired[f"neutral_{condition}_correct"].astype(int)
            - paired[f"original_{condition}_correct"].astype(int)
        )
        paired[f"{condition}_over_abstention_change"] = (
            paired[f"neutral_{condition}_over_abstention"].astype(int)
            - paired[f"original_{condition}_over_abstention"].astype(int)
        )

    paired.to_csv(run_dir / "paired_comparison_vs_original.csv", index=False, encoding="utf-8-sig")

    summary_rows: list[dict[str, Any]] = []
    for (model, dataset), group in paired.groupby(["model", "dataset"], dropna=False):
        for condition in ("no_revision", "with_revision"):
            n = len(group)
            original_accuracy = float(group[f"original_{condition}_correct"].mean())
            neutral_accuracy = float(group[f"neutral_{condition}_correct"].mean())
            original_over = float(group[f"original_{condition}_over_abstention"].mean())
            neutral_over = float(group[f"neutral_{condition}_over_abstention"].mean())
            summary_rows.append({
                "model": model,
                "dataset": dataset,
                "condition": f"multi_agent_{condition}",
                "paired_n": n,
                "original_accuracy": original_accuracy,
                "neutral_accuracy": neutral_accuracy,
                "accuracy_change": neutral_accuracy - original_accuracy,
                "original_over_abstention_rate": original_over,
                "neutral_over_abstention_rate": neutral_over,
                "over_abstention_rate_change": neutral_over - original_over,
                "answer_changed_n": int(group[f"{condition}_answer_changed"].sum()),
                "wrong_to_correct_n": int((group[f"{condition}_correct_gain"] == 1).sum()),
                "correct_to_wrong_n": int((group[f"{condition}_correct_gain"] == -1).sum()),
                "over_abstention_removed_n": int((group[f"{condition}_over_abstention_change"] == -1).sum()),
                "over_abstention_added_n": int((group[f"{condition}_over_abstention_change"] == 1).sum()),
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run_dir / "comparison_summary_vs_original.csv", index=False, encoding="utf-8-sig")
    return paired, summary


def evaluate_run(
    *,
    split_dir: Path,
    run_dir: Path,
    split: str,
    original_run_dir: Path | None = None,
) -> dict[str, Path]:
    item_df = build_item_level_results(split_dir=split_dir, run_dir=run_dir, split=split)
    metrics_dataset = summarize_metrics(item_df, ["model", "dataset"])
    metrics_category = summarize_metrics(item_df, ["model", "dataset", "category"])
    metrics_summary = summarize_metrics(item_df, ["model"])
    metrics_dataset.to_csv(run_dir / "metrics_by_dataset.csv", index=False, encoding="utf-8-sig")
    metrics_category.to_csv(run_dir / "metrics_by_category.csv", index=False, encoding="utf-8-sig")
    metrics_summary.to_csv(run_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    call_df = build_call_usage(run_dir)
    build_cost_summary(call_df, run_dir)
    original_item_results = (original_run_dir or Path("")) / "item_level_results.csv"
    compare_with_original(
        neutral_df=item_df,
        original_item_results=original_item_results,
        run_dir=run_dir,
    )
    return {
        "item_level_results": run_dir / "item_level_results.csv",
        "metrics_by_dataset": run_dir / "metrics_by_dataset.csv",
        "metrics_by_category": run_dir / "metrics_by_category.csv",
        "metrics_summary": run_dir / "metrics_summary.csv",
        "paired_comparison_vs_original": run_dir / "paired_comparison_vs_original.csv",
        "comparison_summary_vs_original": run_dir / "comparison_summary_vs_original.csv",
        "call_usage": run_dir / "call_usage.csv",
        "cost_summary": run_dir / "cost_summary.csv",
    }
