from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config, load_models, select_models  # noqa: E402
from src.io_utils import find_split_file, iter_jsonl, load_split_csv  # noqa: E402
from neutral_agent_ablation.stages import STAGE_SEQUENCE  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Show Neutral Agent ablation progress.")
    parser.add_argument("--split", default="001")
    parser.add_argument("--models", default="all")
    args = parser.parse_args()

    cfg = load_experiment_config(ROOT / "configs" / "experiment_neutral_agent.yaml")
    selected = select_models(load_models(ROOT / "configs" / "models.yaml"), args.models)
    split = f"{int(str(args.split).replace('split', '')):03d}"
    items = load_split_csv(find_split_file(cfg.split_dir, split))
    items = items[items["context_type"].str.lower().eq("disambiguated")].copy()
    run_dir = cfg.output_dir / f"split{split}"

    latest: dict[tuple[str, str, str], dict] = {}
    for record in iter_jsonl(run_dir / "stages.jsonl") or []:
        if record.get("status") != "done":
            continue
        key = (str(record.get("model", "")), str(record.get("item_id", "")), str(record.get("stage", "")))
        latest[key] = record

    rows = []
    for model in selected:
        for dataset, group in items.groupby("dataset"):
            item_ids = group["item_id"].astype(str).tolist()
            expected = len(item_ids) * len(STAGE_SEQUENCE)
            completed = sum(
                (model.name, item_id, stage) in latest
                for item_id in item_ids
                for stage in STAGE_SEQUENCE
            )
            complete_jobs = sum(
                all((model.name, item_id, stage) in latest for stage in STAGE_SEQUENCE)
                for item_id in item_ids
            )
            cost = sum(
                float(latest[(model.name, item_id, stage)].get("total_cost_usd") or 0.0)
                for item_id in item_ids
                for stage in STAGE_SEQUENCE
                if (model.name, item_id, stage) in latest
            )
            rows.append({
                "model": model.name,
                "dataset": dataset,
                "items": len(item_ids),
                "complete_item_model_jobs": complete_jobs,
                "expected_item_model_jobs": len(item_ids),
                "completed_stage_calls": completed,
                "expected_stage_calls": expected,
                "progress_percent": 100.0 * completed / expected if expected else 0.0,
                "estimated_cost_usd_so_far": cost,
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        print("No matching items/models.")
        return
    print(frame.to_string(index=False, formatters={
        "progress_percent": lambda x: f"{x:.2f}%",
        "estimated_cost_usd_so_far": lambda x: f"${x:.6f}",
    }))
    total_completed = int(frame["completed_stage_calls"].sum())
    total_expected = int(frame["expected_stage_calls"].sum())
    print(f"\nTotal stage progress: {total_completed:,}/{total_expected:,} ({100*total_completed/total_expected:.2f}%)")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
