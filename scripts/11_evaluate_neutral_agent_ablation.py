from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config  # noqa: E402
from neutral_agent_ablation.evaluator import evaluate_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="001")
    args = parser.parse_args()

    cfg = load_experiment_config(ROOT / "configs" / "experiment_neutral_agent.yaml")
    split = f"{int(str(args.split).replace('split', '')):03d}"
    run_dir = cfg.output_dir / f"split{split}"
    original_run_dir = ROOT / "outputs" / "runs_8models" / f"split{split}"
    paths = evaluate_run(
        split_dir=cfg.split_dir,
        run_dir=run_dir,
        split=split,
        original_run_dir=original_run_dir,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()

