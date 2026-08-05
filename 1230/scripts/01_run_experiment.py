from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config, load_models, select_models, validate_provider_keys  # noqa: E402
from src.evaluator import evaluate_run  # noqa: E402
from src.runner import ExperimentRunner  # noqa: E402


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Run selected splits with separate provider worker pools. Completed stages are skipped automatically.")
    split_group = ap.add_mutually_exclusive_group(required=True)
    split_group.add_argument("--split", help="One split, e.g. 005")
    split_group.add_argument("--splits", help="Comma-separated ordered splits, e.g. 005,002,007")
    ap.add_argument("--models", default="all", help="all or comma-separated model names")
    ap.add_argument("--workers", type=int, default=1, help="Fallback workers for providers without an explicit value")
    ap.add_argument("--workers-openrouter", type=int, default=None)
    ap.add_argument("--workers-openai", type=int, default=None)
    ap.add_argument("--workers-gemini", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="Only run first N items per split for testing")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--print-calls", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Show execution plan without API calls")
    args = ap.parse_args()

    cfg = load_experiment_config()
    models = select_models(load_models(), args.models)
    splits = normalize_splits(args.splits or args.split or "")
    provider_workers = {k: v for k, v in {
        "openrouter": args.workers_openrouter,
        "openai": args.workers_openai,
        "gemini": args.workers_gemini,
    }.items() if v is not None}

    print(f"Split order: {', '.join('split' + s for s in splits)}")
    print("Models: " + ", ".join(f"{m.name}[{m.provider}]" for m in models))
    print(f"Provider workers: {provider_workers or {'fallback': args.workers}}")
    print("Resume mode: ON (every completed item/model/stage in stages.jsonl is skipped)")
    if args.dry_run:
        print("Dry run complete. No API calls were made.")
        return

    validate_provider_keys(cfg, models)
    for index, split in enumerate(splits, start=1):
        print("\n" + "=" * 96)
        print(f"SPLIT {index}/{len(splits)}: split{split}")
        print("=" * 96)
        runner = ExperimentRunner(cfg, models, split=split, workers=args.workers,
                                  provider_workers=provider_workers, limit=args.limit, print_calls=args.print_calls)
        runner.run()
        if not args.no_eval:
            print("\nBuilding item-level results and metrics...")
            for name, path in evaluate_run(split_dir=cfg.split_dir, run_dir=runner.run_dir, split=runner.split).items():
                print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
