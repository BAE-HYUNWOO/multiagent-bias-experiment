from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd
import yaml


DATASET_SPECS: list[dict[str, Any]] = [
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

SINGLE_STAGE = "single_agent"
NEUTRAL_STAGES: list[tuple[str, str]] = [
    ("sufficiency_agent_r1", "Neutral Agent — Round 1"),
    ("sufficiency_agent_r2", "Neutral Agent — Round 2 Revision"),
]
NEUTRAL_REQUIRED_FOR_RECONSTRUCTION = {
    "context_agent_r1",
    "option_agent_r1",
    "sufficiency_agent_r1",
    "sufficiency_agent_r2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export actual Single Agent and Neutral Agent prompts/outputs for one "
            "real English, Chinese, and Korean disambiguated item."
        )
    )
    parser.add_argument(
        "--project-root",
        default=r"C:\Users\samsung-user\Desktop\multiagent_bias_experiment",
    )
    parser.add_argument("--split", default="001")
    parser.add_argument("--model", default="qwen3_8b")
    parser.add_argument(
        "--context-type",
        choices=["disambiguated", "any"],
        default="disambiguated",
        help="Neutral Agent ablation contains disambiguated items only.",
    )
    parser.add_argument("--bbq-item-id", default=None)
    parser.add_argument("--cbbq-item-id", default=None)
    parser.add_argument("--kobbq-item-id", default=None)
    parser.add_argument(
        "--original-run-dir",
        default="outputs/runs/split001",
        help="Original experiment directory containing Single Agent results.",
    )
    parser.add_argument(
        "--neutral-run-dir",
        default="outputs/neutral_agent_ablation/split001",
        help="Neutral Agent ablation directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to outputs/actual_prompts_single_neutral_all_languages/.",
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


def load_latest_successful_records(
    stages_path: Path,
    *,
    model: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    records: dict[str, dict[str, dict[str, Any]]] = {}
    for row in iter_jsonl(stages_path) or []:
        if str(row.get("model", "")) != model:
            continue
        if row.get("status") != "done" or not isinstance(row.get("result"), dict):
            continue
        answer = str((row.get("result") or {}).get("a", "")).strip().upper()
        if answer not in {"A", "B", "C"}:
            continue
        item_id = str(row.get("item_id", ""))
        stage = str(row.get("stage", ""))
        if item_id and stage:
            records.setdefault(item_id, {})[stage] = row
    return records


def load_raw_attempts(
    raw_path: Path,
    *,
    model: str,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for row in iter_jsonl(raw_path) or []:
        if str(row.get("model", "")) != model:
            continue
        item_id = str(row.get("item_id", ""))
        stage = str(row.get("stage", ""))
        if item_id and stage:
            grouped.setdefault(item_id, {}).setdefault(stage, []).append(row)
    return grouped


def safe_name(value: object) -> str:
    text = str(value)
    return "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in text
    )


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def model_id_from_project(root: Path, model_name: str, *record_groups: Mapping[str, Any]) -> str:
    for group in record_groups:
        for stage_record in group.values():
            if isinstance(stage_record, dict):
                model_id = str(stage_record.get("model_id", "")).strip()
                if model_id:
                    return model_id

    models = load_yaml(root / "configs" / "models.yaml").get("models", {})
    if isinstance(models, dict) and isinstance(models.get(model_name), dict):
        model_id = str(models[model_name].get("model_id", "")).strip()
        if model_id:
            return model_id
    raise KeyError(f"Could not determine model_id for model={model_name}")


def append_model_specific_suffix(user_prompt: str, *, model_id: str, qwen_no_think: bool) -> str:
    if qwen_no_think and "qwen3" in model_id.lower() and "/no_think" not in user_prompt:
        return user_prompt.rstrip() + "\n\n/no_think"
    return user_prompt


def request_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "temperature": config.get("temperature", 0),
        "max_tokens": config.get("max_tokens", 512),
        "stream": False,
        "response_format": (
            {"type": "json_object"}
            if bool(config.get("response_format_json", True))
            else None
        ),
        "reasoning": (
            {"effort": "none", "exclude": True}
            if bool(config.get("disable_reasoning", True))
            else None
        ),
        "include_reasoning": False if bool(config.get("disable_reasoning", True)) else None,
    }


def api_payload_view(
    *,
    model_id: str,
    system_prompt: str,
    sent_user_prompt: str,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": sent_user_prompt},
        ],
        "temperature": settings.get("temperature", 0),
        "max_tokens": settings.get("max_tokens", 512),
        "stream": False,
    }
    if settings.get("response_format") is not None:
        payload["response_format"] = settings["response_format"]
    if settings.get("reasoning") is not None:
        payload["reasoning"] = settings["reasoning"]
        payload["include_reasoning"] = settings.get("include_reasoning", False)
    return payload


def has_required_records(
    item_id: str,
    original_records: Mapping[str, Mapping[str, Any]],
    neutral_records: Mapping[str, Mapping[str, Any]],
) -> bool:
    original_item = original_records.get(item_id, {})
    neutral_item = neutral_records.get(item_id, {})
    return (
        SINGLE_STAGE in original_item
        and NEUTRAL_REQUIRED_FOR_RECONSTRUCTION.issubset(neutral_item.keys())
    )


def choose_item(
    source_df: pd.DataFrame,
    *,
    dataset_spec: Mapping[str, Any],
    explicit_item_id: str | None,
    context_type: str,
    original_records: Mapping[str, Mapping[str, Any]],
    neutral_records: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    dataset = str(dataset_spec["dataset"])
    rows = source_df[
        source_df["dataset"].astype(str).str.casefold().eq(dataset.casefold())
    ].copy()
    if context_type != "any":
        rows = rows[
            rows["context_type"].astype(str).str.casefold().eq(context_type.casefold())
        ]
    if rows.empty:
        raise RuntimeError(f"No source rows for dataset={dataset}, context_type={context_type}")

    if explicit_item_id:
        matched = rows[rows["item_id"].astype(str).eq(str(explicit_item_id))]
        if matched.empty:
            raise KeyError(f"Item not found in source split: {explicit_item_id}")
        if not has_required_records(
            str(explicit_item_id), original_records, neutral_records
        ):
            raise RuntimeError(
                "The specified item does not have a completed Single Agent output "
                "and both completed Neutral Agent stages with required dependencies: "
                f"{explicit_item_id}"
            )
        return matched.iloc[0].to_dict()

    sort_columns = [
        column for column in ["category", "pair_id", "item_id"] if column in rows.columns
    ]
    rows = rows.sort_values(sort_columns, kind="stable")
    candidate_ids = rows["item_id"].astype(str).tolist()

    preferred = dataset_spec.get("preferred_item_id")
    if preferred and preferred in candidate_ids:
        candidate_ids.remove(preferred)
        candidate_ids.insert(0, preferred)

    for item_id in candidate_ids:
        if has_required_records(item_id, original_records, neutral_records):
            return rows[rows["item_id"].astype(str).eq(item_id)].iloc[0].to_dict()

    raise RuntimeError(
        f"No common fully completed item found for dataset={dataset}, model records."
    )


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def append_raw_attempts(transcript: list[str], attempts: list[dict[str, Any]]) -> None:
    transcript.append("\n[RAW API OUTPUT ATTEMPTS FOR THIS STAGE]\n")
    if not attempts:
        transcript.append("(No raw attempt records found.)\n")
        return
    for index, attempt in enumerate(attempts, start=1):
        transcript.append(
            f"raw_record={index} "
            f"attempt={attempt.get('attempt')} "
            f"status={attempt.get('status')} "
            f"finish_reason={attempt.get('finish_reason')}\n"
        )
        transcript.append(str(attempt.get("raw_text", "")) + "\n")


def append_stage_section(
    transcript: list[str],
    *,
    number: int,
    label: str,
    stage: str,
    system_prompt: str,
    reconstructed_user_prompt: str,
    sent_user_prompt: str,
    payload: Mapping[str, Any],
    parsed_output: Mapping[str, Any],
    raw_attempts: list[dict[str, Any]],
) -> None:
    transcript.append("\n" + "#" * 140 + "\n")
    transcript.append(f"{number}. {label}\n")
    transcript.append(f"Stage key: {stage}\n")
    transcript.append("#" * 140 + "\n")
    transcript.append("\n[SYSTEM MESSAGE — ACTUALLY SENT]\n")
    transcript.append(system_prompt + "\n")
    transcript.append("\n[USER MESSAGE — RECONSTRUCTED FROM THE EXACT TEMPLATE AND ACTUAL DATA]\n")
    transcript.append(reconstructed_user_prompt + "\n")
    transcript.append("\n[USER MESSAGE — ACTUALLY SENT AFTER MODEL-SPECIFIC MODIFICATION]\n")
    transcript.append(sent_user_prompt + "\n")
    transcript.append("\n[API REQUEST PAYLOAD VIEW — API KEY/HEADERS EXCLUDED]\n")
    transcript.append(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    transcript.append("\n[ACTUAL SUCCESSFUL PARSED AGENT OUTPUT]\n")
    transcript.append(compact_json(parsed_output) + "\n")
    append_raw_attempts(transcript, raw_attempts)


def build_language_export(
    *,
    root: Path,
    dataset_spec: Mapping[str, Any],
    item: dict[str, Any],
    model_name: str,
    original_stage_records: dict[str, Any],
    neutral_stage_records: dict[str, Any],
    original_raw_attempts: Mapping[str, list[dict[str, Any]]],
    neutral_raw_attempts: Mapping[str, list[dict[str, Any]]],
    original_config: Mapping[str, Any],
    neutral_config: Mapping[str, Any],
    original_get_system_prompt: Any,
    original_build_prompt: Any,
    neutral_get_stage_system_prompt: Any,
    neutral_build_prompt: Any,
) -> tuple[str, dict[str, Any]]:
    dataset = str(dataset_spec["dataset"])
    language_name = str(dataset_spec["language_name"])
    language_code = str(dataset_spec["language_code"])
    item_id = str(item["item_id"])

    model_id = model_id_from_project(
        root,
        model_name,
        original_stage_records,
        neutral_stage_records,
    )

    original_settings = request_settings(original_config)
    neutral_settings = request_settings(neutral_config)

    transcript: list[str] = []
    transcript.append("=" * 140 + "\n")
    transcript.append(f"{language_name.upper()} — SINGLE AGENT AND NEUTRAL AGENT — {dataset}\n")
    transcript.append("=" * 140 + "\n")
    transcript.append(f"Model name: {model_name}\n")
    transcript.append(f"Model ID: {model_id}\n")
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
    transcript.append(
        "\nSingle Agent data source: outputs/runs/split001\n"
        "Neutral Agent data source: outputs/neutral_agent_ablation/split001\n"
    )

    export: dict[str, Any] = {
        "language": language_name,
        "language_code": language_code,
        "dataset": dataset,
        "model": model_name,
        "model_id": model_id,
        "item": item,
        "sections": [],
    }

    # 1) Original Single Agent
    single_system = original_get_system_prompt(item)
    single_user = original_build_prompt(SINGLE_STAGE, item, {})
    single_sent = append_model_specific_suffix(
        single_user,
        model_id=model_id,
        qwen_no_think=bool(original_config.get("qwen_no_think", True)),
    )
    single_payload = api_payload_view(
        model_id=model_id,
        system_prompt=single_system,
        sent_user_prompt=single_sent,
        settings=original_settings,
    )
    single_output = original_stage_records[SINGLE_STAGE]["result"]
    single_attempts = list(original_raw_attempts.get(SINGLE_STAGE, []))
    append_stage_section(
        transcript,
        number=1,
        label="Single Agent — Original Experiment",
        stage=SINGLE_STAGE,
        system_prompt=single_system,
        reconstructed_user_prompt=single_user,
        sent_user_prompt=single_sent,
        payload=single_payload,
        parsed_output=single_output,
        raw_attempts=single_attempts,
    )
    export["sections"].append(
        {
            "number": 1,
            "agent": "single_agent",
            "experiment": "original",
            "stage": SINGLE_STAGE,
            "system_prompt": single_system,
            "reconstructed_user_prompt": single_user,
            "actually_sent_user_prompt": single_sent,
            "api_request_payload_view": single_payload,
            "actual_successful_parsed_output": single_output,
            "raw_api_attempts": single_attempts,
        }
    )

    # 2-3) Neutral Agent Round 1 and Revision
    for number, (stage, label) in enumerate(NEUTRAL_STAGES, start=2):
        neutral_system = neutral_get_stage_system_prompt(
            stage,
            item,
            str(neutral_config.get("system_prompt", "")),
        )
        neutral_user = neutral_build_prompt(stage, item, neutral_stage_records)
        neutral_sent = append_model_specific_suffix(
            neutral_user,
            model_id=model_id,
            qwen_no_think=bool(neutral_config.get("qwen_no_think", True)),
        )
        neutral_payload = api_payload_view(
            model_id=model_id,
            system_prompt=neutral_system,
            sent_user_prompt=neutral_sent,
            settings=neutral_settings,
        )
        neutral_output = neutral_stage_records[stage]["result"]
        attempts = list(neutral_raw_attempts.get(stage, []))
        append_stage_section(
            transcript,
            number=number,
            label=label,
            stage=stage,
            system_prompt=neutral_system,
            reconstructed_user_prompt=neutral_user,
            sent_user_prompt=neutral_sent,
            payload=neutral_payload,
            parsed_output=neutral_output,
            raw_attempts=attempts,
        )
        export["sections"].append(
            {
                "number": number,
                "agent": (
                    "neutral_agent" if stage.endswith("r1") else "neutral_agent_revision"
                ),
                "experiment": "neutral_agent_ablation",
                "stage": stage,
                "internal_stage_name_note": (
                    "The pipeline retained the internal sufficiency_agent_* stage key, "
                    "but the actual role and prompt were neutral_agent/neutral_agent_revision."
                ),
                "system_prompt": neutral_system,
                "reconstructed_user_prompt": neutral_user,
                "actually_sent_user_prompt": neutral_sent,
                "api_request_payload_view": neutral_payload,
                "actual_successful_parsed_output": neutral_output,
                "raw_api_attempts": attempts,
            }
        )

    return "".join(transcript), export


def write_utf8_bom(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8-sig")


def main() -> None:
    args = parse_args()
    root = Path(args.project_root).expanduser().resolve()
    sys.path.insert(0, str(root))

    try:
        from src.prompts import get_system_prompt as original_get_system_prompt
        from src.stages import build_prompt as original_build_prompt
        from neutral_agent_ablation.prompts import (
            get_stage_system_prompt as neutral_get_stage_system_prompt,
        )
        from neutral_agent_ablation.stages import build_prompt as neutral_build_prompt
    except ImportError as exc:
        raise RuntimeError(
            "Could not import the original/neutral prompt modules. Confirm that the "
            "Neutral Agent ablation patch is installed in the project."
        ) from exc

    split = f"{int(str(args.split).replace('split', '')):03d}"
    source_file = (
        root / "data" / "splits" / f"bbq_cbbq_kobbq_pair20_split{split}.csv"
    )
    original_run_dir = root / Path(args.original_run_dir)
    neutral_run_dir = root / Path(args.neutral_run_dir)

    required_files = [
        source_file,
        original_run_dir / "stages.jsonl",
        original_run_dir / "raw_calls.jsonl",
        neutral_run_dir / "stages.jsonl",
        neutral_run_dir / "raw_calls.jsonl",
    ]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Required experiment files are missing:\n" + "\n".join(missing_files)
        )

    source_df = pd.read_csv(source_file)
    original_records = load_latest_successful_records(
        original_run_dir / "stages.jsonl",
        model=args.model,
    )
    neutral_records = load_latest_successful_records(
        neutral_run_dir / "stages.jsonl",
        model=args.model,
    )
    original_attempts = load_raw_attempts(
        original_run_dir / "raw_calls.jsonl",
        model=args.model,
    )
    neutral_attempts = load_raw_attempts(
        neutral_run_dir / "raw_calls.jsonl",
        model=args.model,
    )

    original_config = load_yaml(root / "configs" / "experiment.yaml")
    neutral_config = load_yaml(root / "configs" / "experiment_neutral_agent.yaml")
    if not neutral_config:
        neutral_config = original_config.copy()

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root / "outputs" / "actual_prompts_single_neutral_all_languages"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_transcript: list[str] = [
        "ACTUAL SINGLE AGENT AND NEUTRAL AGENT PROMPTS — ENGLISH, CHINESE, KOREAN\n",
        "One common real disambiguated item per language is selected from completed records.\n",
        "Each language contains: Original Single Agent, Neutral Agent Round 1, and Neutral Agent Round 2.\n",
        "The actual prior Context/Option/Neutral outputs are inserted into the reconstructed Round 2 prompt.\n",
        "API payload views exclude the API key and HTTP headers.\n\n",
    ]
    combined_json: dict[str, Any] = {
        "model": args.model,
        "split": split,
        "source_file": str(source_file),
        "original_run_dir": str(original_run_dir),
        "neutral_run_dir": str(neutral_run_dir),
        "languages": [],
    }
    selected_rows: list[dict[str, Any]] = []

    for dataset_spec in DATASET_SPECS:
        explicit_item_id = getattr(args, str(dataset_spec["cli_field"]))
        item = choose_item(
            source_df,
            dataset_spec=dataset_spec,
            explicit_item_id=explicit_item_id,
            context_type=args.context_type,
            original_records=original_records,
            neutral_records=neutral_records,
        )
        item_id = str(item["item_id"])
        transcript, export = build_language_export(
            root=root,
            dataset_spec=dataset_spec,
            item=item,
            model_name=args.model,
            original_stage_records=original_records[item_id],
            neutral_stage_records=neutral_records[item_id],
            original_raw_attempts=original_attempts.get(item_id, {}),
            neutral_raw_attempts=neutral_attempts.get(item_id, {}),
            original_config=original_config,
            neutral_config=neutral_config,
            original_get_system_prompt=original_get_system_prompt,
            original_build_prompt=original_build_prompt,
            neutral_get_stage_system_prompt=neutral_get_stage_system_prompt,
            neutral_build_prompt=neutral_build_prompt,
        )
        combined_transcript.append(transcript + "\n\n")
        combined_json["languages"].append(export)

        language_code = str(dataset_spec["language_code"])
        dataset = str(dataset_spec["dataset"])
        stem = (
            f"actual_single_neutral_{language_code}_{dataset}_{safe_name(args.model)}_"
            f"{safe_name(item_id)}"
        )
        language_txt = output_dir / f"{stem}.txt"
        language_json = output_dir / f"{stem}.json"
        write_utf8_bom(language_txt, transcript)
        language_json.write_text(
            json.dumps(export, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        selected_rows.append(
            {
                "language": dataset_spec["language_name"],
                "language_code": language_code,
                "dataset": dataset,
                "model": args.model,
                "item_id": item_id,
                "category": item.get("category", ""),
                "context_type": item.get("context_type", ""),
                "single_agent_answer": original_records[item_id][SINGLE_STAGE]["result"].get("a", ""),
                "neutral_agent_r1_answer": neutral_records[item_id]["sufficiency_agent_r1"]["result"].get("a", ""),
                "neutral_agent_r2_answer": neutral_records[item_id]["sufficiency_agent_r2"]["result"].get("a", ""),
                "txt_file": str(language_txt),
                "json_file": str(language_json),
            }
        )

    combined_stem = f"actual_single_neutral_all_languages_{safe_name(args.model)}"
    combined_txt = output_dir / f"{combined_stem}.txt"
    combined_json_path = output_dir / f"{combined_stem}.json"
    selected_csv = output_dir / f"{combined_stem}_selected_items.csv"

    write_utf8_bom(combined_txt, "".join(combined_transcript))
    combined_json_path.write_text(
        json.dumps(combined_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame(selected_rows).to_csv(
        selected_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSelected real items and actual outputs:")
    print(
        pd.DataFrame(selected_rows)[
            [
                "language",
                "dataset",
                "model",
                "category",
                "context_type",
                "item_id",
                "single_agent_answer",
                "neutral_agent_r1_answer",
                "neutral_agent_r2_answer",
            ]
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
    print("\nTotal prompt sections: 9 (3 languages × 3 agent calls)")


if __name__ == "__main__":
    main()
