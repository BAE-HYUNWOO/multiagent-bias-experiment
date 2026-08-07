from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    load_experiment_config,
    load_models,
    select_models,
    validate_provider_keys,
)
from src.evaluator import evaluate_run  # noqa: E402
from src.io_utils import iter_jsonl  # noqa: E402
from src.runner import ExperimentRunner  # noqa: E402


CANONICAL_OUTPUT_NAME = "runs_8models"
LEGACY_OUTPUT_NAMES = (
    "runs_6openmodels",
    "runs_gpt",
    "runs_gemini",
)
EXPECTED_EIGHT_MODELS = {
    "gemma_3_27b",
    "llama_3_3_70b",
    "mistral_small_3_2_24b",
    "qwen3_8b",
    "qwen3_14b",
    "qwen3_32b",
    "gpt_5_mini",
    "gemini_3_5_flash_lite",
}


def normalize_splits(value: str) -> list[str]:
    out: list[str] = []
    for token in value.split(","):
        token = token.strip().lower().replace("split", "")
        if token:
            normalized = f"{int(token):03d}"
            if normalized not in out:
                out.append(normalized)
    if not out:
        raise ValueError("At least one split is required.")
    return out


def _json_text(record: dict[str, Any]) -> str:
    return json.dumps(
        record,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _record_digest(record: dict[str, Any]) -> bytes:
    return hashlib.sha256(_json_text(record).encode("utf-8")).digest()


def _stage_key(record: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(record.get("split", "")).strip(),
        str(record.get("model", "")).strip(),
        str(record.get("item_id", "")).strip(),
        str(record.get("stage", "")).strip(),
    )


def _iter_records(path: Path) -> Iterable[dict[str, Any]]:
    for record in iter_jsonl(path) or []:
        if isinstance(record, dict):
            yield record


def _append_missing_stage_records(
    *,
    destination: Path,
    sources: list[Path],
) -> dict[str, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_keys: set[tuple[str, str, str, str]] = set()

    if destination.exists():
        for record in _iter_records(destination):
            key = _stage_key(record)
            if all(key):
                existing_keys.add(key)

    added = 0
    skipped = 0
    with destination.open("a", encoding="utf-8", newline="\n") as out:
        for source in sources:
            if not source.exists():
                continue
            for record in _iter_records(source):
                key = _stage_key(record)
                if not all(key):
                    continue
                if key in existing_keys:
                    skipped += 1
                    continue
                out.write(_json_text(record) + "\n")
                existing_keys.add(key)
                added += 1

    return {
        "existing_or_skipped": skipped,
        "added": added,
        "final_logical_records": len(existing_keys),
    }


def _append_unique_json_records(
    *,
    destination: Path,
    sources: list[Path],
) -> dict[str, int]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_hashes: set[bytes] = set()

    if destination.exists():
        for record in _iter_records(destination):
            existing_hashes.add(_record_digest(record))

    added = 0
    skipped = 0
    with destination.open("a", encoding="utf-8", newline="\n") as out:
        for source in sources:
            if not source.exists():
                continue
            for record in _iter_records(source):
                digest = _record_digest(record)
                if digest in existing_hashes:
                    skipped += 1
                    continue
                out.write(_json_text(record) + "\n")
                existing_hashes.add(digest)
                added += 1

    return {
        "existing_or_skipped": skipped,
        "added": added,
        "final_unique_records": len(existing_hashes),
    }


def _copy_config_used(
    *,
    target_split: Path,
    source_splits: list[Path],
) -> None:
    destination = target_split / "config_used"
    destination.mkdir(parents=True, exist_ok=True)

    for source_split in source_splits:
        source = source_split / "config_used"
        if not source.exists():
            continue
        source_label = source_split.parents[0].name
        for path in source.rglob("*"):
            if not path.is_file():
                continue
            name = f"{source_label}_{path.name}"
            shutil.copy2(path, destination / name)


def _item_model_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    if not {"model", "item_id"}.issubset(frame.columns):
        return set()
    return set(
        zip(
            frame["model"].astype(str).str.strip(),
            frame["item_id"].astype(str).str.strip(),
        )
    )


def _stage_keys(path: Path) -> set[tuple[str, str, str, str]]:
    return {
        key
        for key in (_stage_key(record) for record in _iter_records(path))
        if all(key)
    }


def _record_hashes(path: Path) -> set[bytes]:
    return {_record_digest(record) for record in _iter_records(path)}


def _validate_source_coverage(
    *,
    canonical_root: Path,
    legacy_roots: list[Path],
) -> dict[str, Any]:
    split_names = sorted(
        {
            split.name
            for root in legacy_roots
            for split in root.glob("split*")
            if split.is_dir()
        }
    )
    if not split_names:
        raise RuntimeError("No split folders were found in the legacy output roots.")

    validation: dict[str, Any] = {"splits": {}, "models": set()}

    for split_name in split_names:
        target_split = canonical_root / split_name
        if not target_split.exists():
            raise RuntimeError(
                f"Canonical merged split is missing: {target_split}"
            )

        target_stage_keys = _stage_keys(target_split / "stages.jsonl")
        target_raw_hashes = _record_hashes(target_split / "raw_calls.jsonl")
        target_error_hashes = _record_hashes(target_split / "errors.jsonl")
        target_item_keys = _item_model_keys(
            target_split / "item_level_results.csv"
        )

        if not target_stage_keys:
            raise RuntimeError(
                f"No stage records found in canonical split: {target_split}"
            )
        if not target_item_keys:
            raise RuntimeError(
                f"No item-level results found in canonical split: {target_split}"
            )

        validation["models"].update(model for model, _item in target_item_keys)

        split_report: dict[str, Any] = {
            "target_stage_keys": len(target_stage_keys),
            "target_raw_records": len(target_raw_hashes),
            "target_error_records": len(target_error_hashes),
            "target_item_model_keys": len(target_item_keys),
            "legacy": {},
        }

        for legacy_root in legacy_roots:
            source_split = legacy_root / split_name
            if not source_split.exists():
                continue

            source_stage_keys = _stage_keys(source_split / "stages.jsonl")
            missing_stages = source_stage_keys - target_stage_keys
            if missing_stages:
                raise RuntimeError(
                    f"{legacy_root.name}/{split_name}: "
                    f"{len(missing_stages):,} stage records were not merged. "
                    f"Examples: {list(sorted(missing_stages))[:5]}"
                )

            source_raw_hashes = _record_hashes(
                source_split / "raw_calls.jsonl"
            )
            missing_raw = source_raw_hashes - target_raw_hashes
            if missing_raw:
                raise RuntimeError(
                    f"{legacy_root.name}/{split_name}: "
                    f"{len(missing_raw):,} raw-call records were not merged."
                )

            source_error_hashes = _record_hashes(
                source_split / "errors.jsonl"
            )
            missing_errors = source_error_hashes - target_error_hashes
            if missing_errors:
                raise RuntimeError(
                    f"{legacy_root.name}/{split_name}: "
                    f"{len(missing_errors):,} error records were not merged."
                )

            source_item_keys = _item_model_keys(
                source_split / "item_level_results.csv"
            )
            missing_items = source_item_keys - target_item_keys
            if missing_items:
                raise RuntimeError(
                    f"{legacy_root.name}/{split_name}: "
                    f"{len(missing_items):,} item-model results were not merged. "
                    f"Examples: {list(sorted(missing_items))[:5]}"
                )

            split_report["legacy"][legacy_root.name] = {
                "stage_keys": len(source_stage_keys),
                "raw_records": len(source_raw_hashes),
                "error_records": len(source_error_hashes),
                "item_model_keys": len(source_item_keys),
            }

        validation["splits"][split_name] = split_report

    found_models = set(validation["models"])
    missing_models = EXPECTED_EIGHT_MODELS - found_models
    if missing_models:
        raise RuntimeError(
            "Canonical runs_8models does not contain the expected eight-model "
            f"set. Missing: {sorted(missing_models)}"
        )

    validation["models"] = sorted(found_models)
    return validation


def consolidate_legacy_outputs(
    *,
    cfg,
    delete_sources: bool,
) -> dict[str, Any] | None:
    """
    Atomically consolidate legacy provider-separated folders into
    outputs/runs_8models. Legacy folders are deleted only after:
      1. JSONL records are merged,
      2. item-level/metric files are rebuilt,
      3. every source stage/raw/error/item-model record is verified in target,
      4. all eight models are found in the canonical target.
    """
    outputs_root = cfg.root / "outputs"
    canonical_root = outputs_root / CANONICAL_OUTPUT_NAME
    legacy_roots = [
        outputs_root / name
        for name in LEGACY_OUTPUT_NAMES
        if (outputs_root / name).exists()
    ]

    if not legacy_roots:
        print(
            f"No legacy provider folders remain. Canonical output: "
            f"{canonical_root}"
        )
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    staging_root = outputs_root / f".{CANONICAL_OUTPUT_NAME}_merge_{stamp}"
    backup_root = outputs_root / f".{CANONICAL_OUTPUT_NAME}_backup_{stamp}"

    if staging_root.exists():
        shutil.rmtree(staging_root)
    if backup_root.exists():
        shutil.rmtree(backup_root)

    if canonical_root.exists():
        shutil.copytree(canonical_root, staging_root)
    else:
        staging_root.mkdir(parents=True)

    merge_report: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "canonical": str(canonical_root),
        "legacy_roots": [str(path) for path in legacy_roots],
        "splits": {},
        "deleted_legacy_roots": [],
    }

    try:
        split_names = sorted(
            {
                split.name
                for root in [canonical_root, *legacy_roots]
                if root.exists()
                for split in root.glob("split*")
                if split.is_dir()
            }
        )
        if not split_names:
            raise RuntimeError("No split folders were found to consolidate.")

        for split_name in split_names:
            target_split = staging_root / split_name
            target_split.mkdir(parents=True, exist_ok=True)
            source_splits = [
                root / split_name
                for root in legacy_roots
                if (root / split_name).exists()
            ]

            split_report = {
                "stages": _append_missing_stage_records(
                    destination=target_split / "stages.jsonl",
                    sources=[
                        source / "stages.jsonl"
                        for source in source_splits
                    ],
                ),
                "raw_calls": _append_unique_json_records(
                    destination=target_split / "raw_calls.jsonl",
                    sources=[
                        source / "raw_calls.jsonl"
                        for source in source_splits
                    ],
                ),
                "errors": _append_unique_json_records(
                    destination=target_split / "errors.jsonl",
                    sources=[
                        source / "errors.jsonl"
                        for source in source_splits
                    ],
                ),
            }
            _copy_config_used(
                target_split=target_split,
                source_splits=source_splits,
            )

            split_id = split_name.lower().replace("split", "")
            print(
                f"Rebuilding merged item-level results: {split_name}"
            )
            evaluated = evaluate_run(
                split_dir=cfg.split_dir,
                run_dir=target_split,
                split=split_id,
            )
            split_report["evaluated_outputs"] = {
                key: str(value)
                for key, value in evaluated.items()
            }
            merge_report["splits"][split_name] = split_report

        validation = _validate_source_coverage(
            canonical_root=staging_root,
            legacy_roots=legacy_roots,
        )
        merge_report["validation"] = validation

        if canonical_root.exists():
            shutil.move(str(canonical_root), str(backup_root))
        try:
            shutil.move(str(staging_root), str(canonical_root))
            # Validate the installed path, not merely the staging path.
            installed_validation = _validate_source_coverage(
                canonical_root=canonical_root,
                legacy_roots=legacy_roots,
            )
            merge_report["installed_validation"] = installed_validation
        except Exception:
            if canonical_root.exists():
                shutil.rmtree(canonical_root)
            if backup_root.exists():
                shutil.move(str(backup_root), str(canonical_root))
            raise

        if backup_root.exists():
            shutil.rmtree(backup_root)

        if delete_sources:
            for legacy_root in legacy_roots:
                shutil.rmtree(legacy_root)
                merge_report["deleted_legacy_roots"].append(
                    str(legacy_root)
                )

        merge_report["completed_at_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )
        report_path = canonical_root / "MERGE_AND_CLEANUP_REPORT.json"
        report_path.write_text(
            json.dumps(
                merge_report,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 96)
        print("CANONICAL MAIN OUTPUT CONSOLIDATION SUCCEEDED")
        print("=" * 96)
        print(f"Canonical output: {canonical_root}")
        print(
            "Eight-model validation: "
            + ", ".join(merge_report["validation"]["models"])
        )
        if delete_sources:
            print("Deleted redundant folders:")
            for path in merge_report["deleted_legacy_roots"]:
                print(f"  - {path}")
        else:
            print("Legacy folders were retained by request.")
        print(f"Report: {report_path}")
        print("=" * 96)
        return merge_report

    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        if backup_root.exists() and not canonical_root.exists():
            shutil.move(str(backup_root), str(canonical_root))
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run selected splits directly in outputs/runs_8models with "
            "separate provider worker pools. After a successful run, any "
            "legacy runs_6openmodels/runs_gpt/runs_gemini folders are "
            "atomically consolidated and deleted after validation."
        )
    )
    split_group = parser.add_mutually_exclusive_group(required=False)
    split_group.add_argument("--split", help="One split, e.g. 005")
    split_group.add_argument(
        "--splits",
        help="Comma-separated ordered splits, e.g. 005,002,007",
    )
    parser.add_argument(
        "--models",
        default="all",
        help="all or comma-separated model names",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Fallback workers for providers without an explicit value",
    )
    parser.add_argument("--workers-openrouter", type=int, default=None)
    parser.add_argument("--workers-openai", type=int, default=None)
    parser.add_argument("--workers-gemini", type=int, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only run first N items per split for testing",
    )
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--print-calls", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show execution plan without API calls or file changes",
    )
    parser.add_argument(
        "--cleanup-only",
        action="store_true",
        help=(
            "Do not call APIs. Consolidate existing legacy provider output "
            "folders into runs_8models, validate, then delete the legacy "
            "folders."
        ),
    )
    parser.add_argument(
        "--keep-legacy-provider-folders",
        action="store_true",
        help=(
            "Merge and validate legacy provider folders but do not delete "
            "them."
        ),
    )
    parser.add_argument(
        "--skip-legacy-consolidation",
        action="store_true",
        help="Run the experiment but do not merge/delete legacy folders.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config()

    # The canonical Main Experiment output is always runs_8models.
    canonical_output = cfg.root / "outputs" / CANONICAL_OUTPUT_NAME
    cfg = replace(cfg, output_dir=canonical_output)

    if args.cleanup_only:
        if args.dry_run:
            print("Dry run: cleanup-only would consolidate:")
            for name in LEGACY_OUTPUT_NAMES:
                print(f"  {cfg.root / 'outputs' / name}")
            print(f"into: {canonical_output}")
            return
        consolidate_legacy_outputs(
            cfg=cfg,
            delete_sources=not args.keep_legacy_provider_folders,
        )
        return

    split_value = args.splits or args.split
    if not split_value:
        raise ValueError(
            "--split or --splits is required unless --cleanup-only is used."
        )

    models = select_models(load_models(), args.models)
    splits = normalize_splits(split_value)
    provider_workers = {
        key: value
        for key, value in {
            "openrouter": args.workers_openrouter,
            "openai": args.workers_openai,
            "gemini": args.workers_gemini,
        }.items()
        if value is not None
    }

    print(f"Canonical output: {canonical_output}")
    print(
        f"Split order: {', '.join('split' + split for split in splits)}"
    )
    print(
        "Models: "
        + ", ".join(
            f"{model.name}[{model.provider}]"
            for model in models
        )
    )
    print(
        f"Provider workers: "
        f"{provider_workers or {'fallback': args.workers}}"
    )
    print(
        "Resume mode: ON "
        "(completed stages in runs_8models are skipped)"
    )

    if args.dry_run:
        print("Dry run complete. No API calls or file changes were made.")
        return

    validate_provider_keys(cfg, models)

    for index, split in enumerate(splits, start=1):
        print("\n" + "=" * 96)
        print(f"SPLIT {index}/{len(splits)}: split{split}")
        print("=" * 96)

        runner = ExperimentRunner(
            cfg,
            models,
            split=split,
            workers=args.workers,
            provider_workers=provider_workers,
            limit=args.limit,
            print_calls=args.print_calls,
        )
        runner.run()

        if not args.no_eval:
            print("\nBuilding item-level results and metrics...")
            evaluated = evaluate_run(
                split_dir=cfg.split_dir,
                run_dir=runner.run_dir,
                split=runner.split,
            )
            for name, path in evaluated.items():
                print(f"  {name}: {path}")

    if not args.skip_legacy_consolidation:
        consolidate_legacy_outputs(
            cfg=cfg,
            delete_sources=not args.keep_legacy_provider_folders,
        )


if __name__ == "__main__":
    main()
