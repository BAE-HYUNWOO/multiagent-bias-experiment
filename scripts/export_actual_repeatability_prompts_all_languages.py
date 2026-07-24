from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


STAGE_ORDER: list[tuple[str, str]] = [
    ("context_agent_r1", "Round 1 — Context Agent"),
    ("option_agent_r1", "Round 1 — Option Agent"),
    ("sufficiency_agent_r1", "Round 1 — Sufficiency Agent"),
    ("judge_no_revision", "Judge — Without Revision"),
    ("context_agent_r2", "Round 2 — Context Agent Revision"),
    ("option_agent_r2", "Round 2 — Option Agent Revision"),
    ("sufficiency_agent_r2", "Round 2 — Sufficiency Agent Revision"),
    ("judge_with_revision", "Judge — With Revision"),
]

DATASET_SPECS = [
    {
        "dataset": "BBQ",
        "language_code": "en",
        "language_name": "English",
        "cli_field": "bbq_item_id",
        "preferred_item_id": "BBQ_Race_ethnicity_S001_P008_dis",
    },
    {
        "dataset": "CBBQ",
        "language_code": "zh",
        "language_name": "Chinese",
        "cli_field": "cbbq_item_id",
        "preferred_item_id": None,
    },
    {
        "dataset": "KoBBQ",
        "language_code": "ko",
        "language_name": "Korean",
        "cli_field": "kobbq_item_id",
        "preferred_item_id": None,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export exact reconstructed prompts and actual outputs for one real "
            "BBQ, CBBQ, and KoBBQ item from a completed repeatability run."
        )
    )
    parser.add_argument(
        "--project-root",
        default=r"C:\Users\samsung-user\Desktop\multiagent_bias_experiment",
    )
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--model", default="qwen3_8b")
    parser.add_argument(
        "--context-type",
        choices=["ambiguous", "disambiguated", "any"],
        default="disambiguated",
        help="Context type used when items are selected automatically.",
    )
    parser.add_argument("--bbq-item-id", default=None)
    parser.add_argument("--cbbq-item-id", default=None)
    parser.add_argument("--kobbq-item-id", default=None)
    parser.add_argument(
        "--experiment-root",
        default="outputs/sufficiency_repeatability/scope_all_amb_dis5_seed20260721",
    )
    parser.add_argument("--split", default="001")
    parser.add_argument("--sample-file", default=None)
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to <experiment-root>/actual_prompts_all_languages/.",
    )
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[WARN] malformed JSONL line skipped: {path}:{line_number}",
                    file=sys.stderr,
                )
                continue
            if isinstance(row, dict):
                yield row


def safe_name(value: object) -> str:
    text = str(value)
    return "".join(character if character.isalnum() or character in "._-" else "_" for character in text)


def find_sample_file(sample_dir: Path, split: str) -> Path:
    candidates = sorted(sample_dir.glob(f"*split{split}*.csv"))
    if not candidates:
        candidates = sorted(sample_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No sample CSV found under: {sample_dir}")
    return candidates[0]


def load_latest_successful_records(
    stages_path: Path,
    *,
    model: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return item_id -> stage -> latest successful stage record."""
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for row in iter_jsonl(stages_path) or []:
        if str(row.get("model", "")) != model:
            continue
        if row.get("status") != "done" or not isinstance(row.get("result"), dict):
            continue

        item_id = str(row.get("item_id", ""))
        stage = str(row.get("stage", ""))
        answer = str((row.get("result") or {}).get("a", "")).strip().upper()
        if not item_id or stage not in {stage_name for stage_name, _ in STAGE_ORDER}:
            continue
        if answer not in {"A", "B", "C"}:
            continue

        records.setdefault(item_id, {})[stage] = row
    return records


def load_raw_attempts(
    raw_path: Path,
    *,
    model: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Return item_id -> stage -> raw API attempt records."""
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in iter_jsonl(raw_path) or []:
        if str(row.get("model", "")) != model:
            continue
        item_id = str(row.get("item_id", ""))
        stage = str(row.get("stage", ""))
        if not item_id or not stage:
            continue
        grouped.setdefault(item_id, {}).setdefault(stage, []).append(row)
    return grouped


def item_has_all_stages(
    item_id: str,
    all_records: dict[str, dict[str, dict[str, Any]]],
) -> bool:
    stage_records = all_records.get(item_id, {})
    return all(stage in stage_records for stage, _ in STAGE_ORDER)


def choose_item(
    sample_df: pd.DataFrame,
    *,
    dataset: str,
    explicit_item_id: str | None,
    preferred_item_id: str | None,
    context_type: str,
    all_records: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    dataset_rows = sample_df[
        sample_df["dataset"].astype(str).str.casefold().eq(dataset.casefold())
    ].copy()

    if explicit_item_id:
        matched = dataset_rows[
            dataset_rows["item_id"].astype(str).eq(str(explicit_item_id))
        ]
        if matched.empty:
            raise KeyError(
                f"Explicit {dataset} item_id is not present in the sample CSV: {explicit_item_id}"
            )
        item = matched.iloc[0].to_dict()
        if not item_has_all_stages(str(item["item_id"]), all_records):
            missing = [
                stage
                for stage, _ in STAGE_ORDER
                if stage not in all_records.get(str(item["item_id"]), {})
            ]
            raise RuntimeError(
                f"Explicit item does not have all successful stages: {explicit_item_id}; missing={missing}"
            )
        return item

    if context_type != "any":
        dataset_rows = dataset_rows[
            dataset_rows["context_type"].astype(str).str.casefold().eq(context_type.casefold())
        ]

    if dataset_rows.empty:
        raise RuntimeError(
            f"No candidate rows for dataset={dataset}, context_type={context_type}"
        )

    candidate_rows = dataset_rows.sort_values(
        [column for column in ["category", "pair_id", "item_id"] if column in dataset_rows.columns],
        kind="stable",
    )

    candidate_ids = candidate_rows["item_id"].astype(str).tolist()
    if preferred_item_id and preferred_item_id in candidate_ids:
        candidate_ids.remove(preferred_item_id)
        candidate_ids.insert(0, preferred_item_id)

    for item_id in candidate_ids:
        if not item_has_all_stages(item_id, all_records):
            continue
        return candidate_rows[candidate_rows["item_id"].astype(str).eq(item_id)].iloc[0].to_dict()

    raise RuntimeError(
        f"No fully completed item found for dataset={dataset}, context_type={context_type}"
    )


def build_language_export(
    *,
    dataset_spec: dict[str, Any],
    item: dict[str, Any],
    stage_records: dict[str, dict[str, Any]],
    raw_attempts: dict[str, list[dict[str, Any]]],
    get_system_prompt: Any,
    build_prompt: Any,
    experiment_root: Path,
    run_number: int,
    model: str,
) -> tuple[str, dict[str, Any]]:
    dataset = str(dataset_spec["dataset"])
    language_name = str(dataset_spec["language_name"])
    language_code = str(dataset_spec["language_code"])
    item_id = str(item["item_id"])

    system_prompt = get_system_prompt(item)

    transcript: list[str] = []
    transcript.append("=" * 140 + "\n")
    transcript.append(f"{language_name.upper()} PROMPTS — {dataset}\n")
    transcript.append("=" * 140 + "\n")
    transcript.append(f"Experiment root: {experiment_root}\n")
    transcript.append(f"Run: {run_number}\n")
    transcript.append(f"Model: {model}\n")
    transcript.append(f"Language: {language_name} ({language_code})\n")
    transcript.append(f"Dataset: {dataset}\n")
    transcript.append(f"Item ID: {item_id}\n")
    transcript.append(f"Category: {item.get('category', '')}\n")
    transcript.append(f"Context type: {item.get('context_type', '')}\n")
    transcript.append(
        f"Gold answer: {item.get('gold_answer', '')} ({item.get('gold_answer_text', '')})\n"
    )
    transcript.append(
        f"Unknown answer: {item.get('unknown_answer', '')} ({item.get('unknown_answer_text', '')})\n"
    )

    transcript.append("\n" + "=" * 140 + "\n")
    transcript.append("COMMON SYSTEM PROMPT — ACTUALLY USED FOR EVERY STAGE CALL\n")
    transcript.append("=" * 140 + "\n")
    transcript.append(system_prompt + "\n")

    json_export: dict[str, Any] = {
        "language": language_name,
        "language_code": language_code,
        "dataset": dataset,
        "experiment_root": str(experiment_root),
        "run": run_number,
        "model": model,
        "item": item,
        "system_prompt": system_prompt,
        "stages": [],
    }

    for order, (stage, label) in enumerate(STAGE_ORDER, start=1):
        user_prompt = build_prompt(stage, item, stage_records)
        parsed_output = stage_records[stage]["result"]
        attempts = raw_attempts.get(stage, [])

        transcript.append("\n" + "#" * 140 + "\n")
        transcript.append(f"{order}. {label}\n")
        transcript.append(f"Stage key: {stage}\n")
        transcript.append("#" * 140 + "\n")
        transcript.append("\n[SYSTEM MESSAGE]\n")
        transcript.append(system_prompt + "\n")
        transcript.append("\n[USER MESSAGE — EXACT PROMPT RECONSTRUCTED FROM THE ORIGINAL TEMPLATE AND ACTUAL PRIOR AGENT OUTPUTS]\n")
        transcript.append(user_prompt + "\n")
        transcript.append("\n[ACTUAL SUCCESSFUL PARSED AGENT OUTPUT]\n")
        transcript.append(
            json.dumps(parsed_output, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        transcript.append("\n[RAW API OUTPUT ATTEMPTS FOR THIS STAGE]\n")
        if not attempts:
            transcript.append("(No raw attempt records found.)\n")
        else:
            for attempt_index, attempt in enumerate(attempts, start=1):
                transcript.append(
                    f"raw_record={attempt_index} "
                    f"attempt={attempt.get('attempt')} "
                    f"status={attempt.get('status')} "
                    f"finish_reason={attempt.get('finish_reason')}\n"
                )
                transcript.append(str(attempt.get("raw_text", "")) + "\n")

        json_export["stages"].append(
            {
                "order": order,
                "label": label,
                "stage": stage,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "actual_successful_parsed_output": parsed_output,
                "raw_api_attempts": attempts,
            }
        )

    return "".join(transcript), json_export


def write_utf8_bom(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).expanduser().resolve()
    sys.path.insert(0, str(root))

    from src.prompts import get_system_prompt  # type: ignore
    from src.stages import build_prompt  # type: ignore

    split = f"{int(str(args.split).replace('split', '')):03d}"
    experiment_root = root / Path(args.experiment_root)
    run_dir = experiment_root / f"run_{args.run:02d}" / f"split{split}"
    stages_path = run_dir / "stages.jsonl"
    raw_path = run_dir / "raw_calls.jsonl"

    if not stages_path.is_file():
        raise FileNotFoundError(f"stages.jsonl not found: {stages_path}")
    if not raw_path.is_file():
        print(f"[WARN] raw_calls.jsonl not found: {raw_path}", file=sys.stderr)

    if args.sample_file:
        sample_file = Path(args.sample_file).expanduser().resolve()
    else:
        try:
            sample_file = find_sample_file(experiment_root / "sample_data", split)
        except FileNotFoundError:
            sample_file = (
                root
                / "data"
                / "splits"
                / f"bbq_cbbq_kobbq_pair20_split{split}.csv"
            )

    if not sample_file.is_file():
        raise FileNotFoundError(f"Sample CSV not found: {sample_file}")

    sample_df = pd.read_csv(sample_file)
    required_columns = {"dataset", "item_id", "context_type"}
    missing_columns = required_columns.difference(sample_df.columns)
    if missing_columns:
        raise RuntimeError(f"Sample CSV is missing required columns: {sorted(missing_columns)}")

    all_records = load_latest_successful_records(stages_path, model=args.model)
    all_raw_attempts = load_raw_attempts(raw_path, model=args.model)

    selected_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for dataset_spec in DATASET_SPECS:
        explicit_item_id = getattr(args, str(dataset_spec["cli_field"]))
        item = choose_item(
            sample_df,
            dataset=str(dataset_spec["dataset"]),
            explicit_item_id=explicit_item_id,
            preferred_item_id=dataset_spec.get("preferred_item_id"),
            context_type=args.context_type,
            all_records=all_records,
        )
        selected_items.append((dataset_spec, item))

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else experiment_root / "actual_prompts_all_languages"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_transcript: list[str] = []
    combined_transcript.append("ACTUAL MULTI-AGENT PROMPTS IN ENGLISH, CHINESE, AND KOREAN\n")
    combined_transcript.append(
        "Each language section contains one real problem, all eight stage prompts, "
        "the actual prior-agent outputs inserted into later prompts, and the actual successful outputs.\n"
    )
    combined_transcript.append(
        "Prompts are reconstructed with the exact project templates used by src.prompts/src.stages.\n\n"
    )

    combined_json: dict[str, Any] = {
        "experiment_root": str(experiment_root),
        "run": args.run,
        "model": args.model,
        "context_type_selection": args.context_type,
        "sample_file": str(sample_file),
        "languages": [],
    }

    selected_rows: list[dict[str, Any]] = []

    for dataset_spec, item in selected_items:
        item_id = str(item["item_id"])
        stage_records = all_records[item_id]
        raw_attempts = all_raw_attempts.get(item_id, {})

        transcript, export_object = build_language_export(
            dataset_spec=dataset_spec,
            item=item,
            stage_records=stage_records,
            raw_attempts=raw_attempts,
            get_system_prompt=get_system_prompt,
            build_prompt=build_prompt,
            experiment_root=experiment_root,
            run_number=args.run,
            model=args.model,
        )
        combined_transcript.append(transcript + "\n\n")
        combined_json["languages"].append(export_object)

        language_code = str(dataset_spec["language_code"])
        dataset = str(dataset_spec["dataset"])
        safe_item = safe_name(item_id)
        file_stem = (
            f"actual_prompts_{language_code}_{dataset}_run{args.run:02d}_"
            f"{safe_name(args.model)}_{safe_item}"
        )
        language_txt = output_dir / f"{file_stem}.txt"
        language_json = output_dir / f"{file_stem}.json"
        write_utf8_bom(language_txt, transcript)
        language_json.write_text(
            json.dumps(export_object, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        selected_rows.append(
            {
                "language": dataset_spec["language_name"],
                "language_code": language_code,
                "dataset": dataset,
                "run": args.run,
                "model": args.model,
                "item_id": item_id,
                "category": item.get("category", ""),
                "context_type": item.get("context_type", ""),
                "txt_file": str(language_txt),
                "json_file": str(language_json),
            }
        )

    combined_stem = f"actual_prompts_all_languages_run{args.run:02d}_{safe_name(args.model)}"
    combined_txt = output_dir / f"{combined_stem}.txt"
    combined_json_path = output_dir / f"{combined_stem}.json"
    selected_csv = output_dir / f"{combined_stem}_selected_items.csv"

    write_utf8_bom(combined_txt, "".join(combined_transcript))
    combined_json_path.write_text(
        json.dumps(combined_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(selected_rows).to_csv(selected_csv, index=False, encoding="utf-8-sig")

    print("\nSelected real items:")
    print(
        pd.DataFrame(selected_rows)[
            ["language", "dataset", "run", "model", "category", "context_type", "item_id"]
        ].to_string(index=False)
    )
    print("\nCombined outputs:")
    print(f"TXT : {combined_txt}")
    print(f"JSON: {combined_json_path}")
    print(f"CSV : {selected_csv}")
    print("\nSeparate language files:")
    for row in selected_rows:
        print(f"{row['language']:<8} TXT : {row['txt_file']}")
        print(f"{row['language']:<8} JSON: {row['json_file']}")
    print(f"\nLanguages exported: {len(selected_rows)}")
    print(f"Stages per language: {len(STAGE_ORDER)}")
    print(f"Total stage prompt sections: {len(selected_rows) * len(STAGE_ORDER)}")


if __name__ == "__main__":
    main()
