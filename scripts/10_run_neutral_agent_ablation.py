from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config, load_models, select_models  # noqa: E402
from neutral_agent_ablation.evaluator import evaluate_run  # noqa: E402
from neutral_agent_ablation.runner import NeutralAgentAblationRunner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run disambiguated-only Sufficiency-to-Neutral Agent ablation."
    )
    parser.add_argument("--split", default="001", help="Existing split to reuse; design default is 001")
    parser.add_argument("--models", default="all", help="all or comma-separated model names")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="Applied after disambiguated filtering")
    parser.add_argument("--datasets", default="all", help="all or comma-separated BBQ,CBBQ,KoBBQ")
    parser.add_argument("--print-calls", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()

    cfg = load_experiment_config(ROOT / "configs" / "experiment_neutral_agent.yaml")
    models = select_models(load_models(ROOT / "configs" / "models.yaml"), args.models)
    datasets = None if args.datasets.lower() == "all" else {
        value.strip() for value in args.datasets.split(",") if value.strip()
    }

    runner = NeutralAgentAblationRunner(
        cfg,
        models,
        split=args.split,
        workers=args.workers,
        limit=args.limit,
        datasets=datasets,
        print_calls=args.print_calls,
    )
    runner.run()

    if not args.no_eval:
        print("\nBuilding Neutral Agent item-level results and comparison metrics...")
        original_run_dir = ROOT / "outputs" / "runs_8models" / f"split{runner.split}"
        paths = evaluate_run(
            split_dir=cfg.split_dir,
            run_dir=runner.run_dir,
            split=runner.split,
            original_run_dir=original_run_dir,
        )
        for name, path in paths.items():
            print(f"  {name}: {path}")


if __name__ == "__main__":
    main()

