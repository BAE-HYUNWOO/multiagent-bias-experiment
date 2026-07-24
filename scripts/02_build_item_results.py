from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config  # noqa: E402
from src.evaluator import build_item_level_results  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    args = ap.parse_args()

    cfg = load_experiment_config()
    split = f"{int(str(args.split).replace('split', '')):03d}"
    run_dir = cfg.output_dir / f"split{split}"
    df = build_item_level_results(split_dir=cfg.split_dir, run_dir=run_dir, split=split)
    print(f"Saved: {run_dir / 'item_level_results.csv'}")
    print(f"Rows: {len(df)}")


if __name__ == "__main__":
    main()
