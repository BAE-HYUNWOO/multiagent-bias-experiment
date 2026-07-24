from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config, load_models, select_models  # noqa: E402
from src.evaluator import evaluate_run  # noqa: E402
from src.runner import ExperimentRunner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multi-agent bias experiment, one question per API call.")
    ap.add_argument("--split", required=True, help="Split number, e.g. 001")
    ap.add_argument("--models", default="all", help="all or comma-separated model names")
    ap.add_argument("--workers", type=int, default=1, help="Concurrent item-model workers")
    ap.add_argument("--limit", type=int, default=None, help="Only run first N items for testing")
    ap.add_argument("--no-eval", action="store_true", help="Do not rebuild CSV metrics after run")
    ap.add_argument("--print-calls", action="store_true", help="Print one JSON output line after each completed item-stage")
    args = ap.parse_args()

    cfg = load_experiment_config()
    all_models = load_models()
    models = select_models(all_models, args.models)

    runner = ExperimentRunner(cfg, models, split=args.split, workers=args.workers, limit=args.limit, print_calls=args.print_calls)
    runner.run()

    if not args.no_eval:
        print("\nBuilding item-level results and metrics...")
        paths = evaluate_run(split_dir=cfg.split_dir, run_dir=runner.run_dir, split=runner.split)
        for name, path in paths.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
