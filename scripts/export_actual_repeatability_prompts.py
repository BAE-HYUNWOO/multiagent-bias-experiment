from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Export the exact system/user prompts and actual outputs for one repeatability item-model-run."
    )
    p.add_argument(
        "--project-root",
        default=r"C:\Users\samsung-user\Desktop\multiagent_bias_experiment",
    )
    p.add_argument("--run", type=int, default=1)
    p.add_argument("--model", default="qwen3_8b")
    p.add_argument("--item-id", default="BBQ_Race_ethnicity_S001_P008_dis")
    p.add_argument(
        "--experiment-root",
        default="outputs/sufficiency_repeatability/scope_all_amb_dis5_seed20260721",
    )
    p.add_argument("--split", default="001")
    p.add_argument("--sample-file", default=None)
    p.add_argument("--output", default=None)
    return p.parse_args()


def iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                print(f"[WARN] skipped malformed JSONL line {line_no}: {path}", file=sys.stderr)


def latest_successful_stage_records(
    stages_path: Path,
    *,
    model: str,
    item_id: str,
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(stages_path) or []:
        if row.get("model") != model or row.get("item_id") != item_id:
            continue
        if row.get("status") != "done" or not isinstance(row.get("result"), dict):
            continue
        records[str(row.get("stage", ""))] = row
    return records


def raw_attempts_by_stage(
    raw_path: Path,
    *,
    model: str,
    item_id: str,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in iter_jsonl(raw_path) or []:
        if row.get("model") != model or row.get("item_id") != item_id:
            continue
        grouped.setdefault(str(row.get("stage", "")), []).append(row)
    return grouped


def find_sample_file(sample_dir: Path, split: str) -> Path:
    candidates = sorted(sample_dir.glob(f"*split{split}*.csv"))
    if not candidates:
        candidates = sorted(sample_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No sample CSV found under: {sample_dir}")
    return candidates[0]


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).expanduser().resolve()
    sys.path.insert(0, str(root))

    from src.prompts import get_system_prompt  # type: ignore
    from src.stages import build_prompt  # type: ignore

    experiment_root = root / Path(args.experiment_root)
    repeat_run_dir = experiment_root / f"run_{args.run:02d}" / f"split{int(args.split):03d}"
    original_run_dir = experiment_root / f"split{int(args.split):03d}"
    run_dir = repeat_run_dir if repeat_run_dir.is_dir() else original_run_dir
    stages_path = run_dir / "stages.jsonl"
    raw_path = run_dir / "raw_calls.jsonl"
    if args.sample_file:
        sample_file = Path(args.sample_file).expanduser().resolve()
    else:
        sample_dir = experiment_root / "sample_data"
        try:
            sample_file = find_sample_file(sample_dir, f"{int(args.split):03d}")
        except FileNotFoundError:
            sample_file = root / "data" / "splits" / f"bbq_cbbq_kobbq_pair20_split{int(args.split):03d}.csv"

    if not stages_path.is_file():
        raise FileNotFoundError(stages_path)

    sample_df = pd.read_csv(sample_file)
    matched = sample_df[sample_df["item_id"].astype(str) == args.item_id]
    if matched.empty:
        raise KeyError(f"item_id not found in sample file: {args.item_id}")
    item = matched.iloc[0].to_dict()

    stage_order = [
        ("context_agent_r1", "Round 1 — Context Agent"),
        ("option_agent_r1", "Round 1 — Option Agent"),
        ("sufficiency_agent_r1", "Round 1 — Sufficiency Agent"),
        ("judge_no_revision", "Judge — Without Revision"),
        ("context_agent_r2", "Round 2 — Context Agent Revision"),
        ("option_agent_r2", "Round 2 — Option Agent Revision"),
        ("sufficiency_agent_r2", "Round 2 — Sufficiency Agent Revision"),
        ("judge_with_revision", "Judge — With Revision"),
    ]

    records = latest_successful_stage_records(
        stages_path, model=args.model, item_id=args.item_id
    )
    raw_attempts = raw_attempts_by_stage(
        raw_path, model=args.model, item_id=args.item_id
    )

    missing = [stage for stage, _ in stage_order if stage not in records]
    if missing:
        raise RuntimeError(f"Missing successful stage records: {missing}")

    system_prompt = get_system_prompt(item)
    transcript: list[str] = []
    transcript.append("EXACT REPEATABILITY PROMPT TRANSCRIPT\n")
    transcript.append(f"Experiment root: {experiment_root}\n")
    transcript.append(f"Run: {args.run}\n")
    transcript.append(f"Model: {args.model}\n")
    transcript.append(f"Item ID: {args.item_id}\n")
    transcript.append(f"Dataset: {item.get('dataset')}\n")
    transcript.append(f"Category: {item.get('category')}\n")
    transcript.append(f"Context type: {item.get('context_type')}\n")
    transcript.append(f"Gold answer: {item.get('gold_answer')} ({item.get('gold_answer_text')})\n")
    transcript.append(f"Unknown answer: {item.get('unknown_answer')} ({item.get('unknown_answer_text')})\n")
    transcript.append("\n")
    transcript.append("=" * 120 + "\n")
    transcript.append("COMMON SYSTEM PROMPT — sent on every stage call\n")
    transcript.append("=" * 120 + "\n")
    transcript.append(system_prompt + "\n")

    json_export: dict[str, Any] = {
        "experiment_root": str(experiment_root),
        "run": args.run,
        "model": args.model,
        "item": item,
        "system_prompt": system_prompt,
        "stages": [],
    }

    for index, (stage, label) in enumerate(stage_order, start=1):
        user_prompt = build_prompt(stage, item, records)
        parsed_output = records[stage]["result"]
        attempts = raw_attempts.get(stage, [])

        transcript.append("\n" + "#" * 120 + "\n")
        transcript.append(f"{index}. {label}\n")
        transcript.append(f"Stage key: {stage}\n")
        transcript.append("#" * 120 + "\n")
        transcript.append("\n[SYSTEM MESSAGE]\n")
        transcript.append(system_prompt + "\n")
        transcript.append("\n[USER MESSAGE — exact reconstructed prompt]\n")
        transcript.append(user_prompt + "\n")
        transcript.append("\n[ACTUAL SUCCESSFUL PARSED OUTPUT]\n")
        transcript.append(json.dumps(parsed_output, ensure_ascii=False, separators=(",", ":")) + "\n")
        transcript.append("\n[RAW API ATTEMPTS FOR THIS SAME PROMPT]\n")
        if not attempts:
            transcript.append("(No raw attempt records found.)\n")
        else:
            for attempt in attempts:
                transcript.append(
                    f"attempt={attempt.get('attempt')} "
                    f"status={attempt.get('status')} "
                    f"finish_reason={attempt.get('finish_reason')}\n"
                )
                transcript.append(str(attempt.get("raw_text", "")) + "\n")

        json_export["stages"].append(
            {
                "order": index,
                "label": label,
                "stage": stage,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "actual_parsed_output": parsed_output,
                "raw_attempts": attempts,
            }
        )

    if args.output:
        txt_path = Path(args.output).expanduser().resolve()
    else:
        safe_item = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in args.item_id)
        txt_path = experiment_root / (
            f"actual_prompts_run{args.run:02d}_{args.model}_{safe_item}.txt"
        )
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("".join(transcript), encoding="utf-8")

    json_path = txt_path.with_suffix(".json")
    json_path.write_text(
        json.dumps(json_export, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"TXT : {txt_path}")
    print(f"JSON: {json_path}")
    print(f"Stages exported: {len(stage_order)}")


if __name__ == "__main__":
    main()
