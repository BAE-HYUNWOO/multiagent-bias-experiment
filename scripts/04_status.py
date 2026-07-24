from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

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
    if not (run_dir / "stages.jsonl").exists():
        print(f"No stages.jsonl yet: {run_dir}")
        return

    df = build_item_level_results(split_dir=cfg.split_dir, run_dir=run_dir, split=split)
    stage_cols = [c for c in df.columns if c.startswith("done_")]
    rows = []
    for model, g in df.groupby("model"):
        for col in stage_cols:
            rows.append({
                "model": model,
                "stage": col.replace("done_", ""),
                "done": int(g[col].sum()),
                "expected": int(len(g)),
                "pct": round(float(g[col].mean() * 100), 2) if len(g) else 0,
            })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
