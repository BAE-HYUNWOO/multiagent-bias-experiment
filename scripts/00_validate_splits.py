from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config  # noqa: E402
from src.io_utils import REQUIRED_COLUMNS, load_split_csv  # noqa: E402


def main() -> None:
    cfg = load_experiment_config()
    split_dir = cfg.split_dir
    files = sorted(split_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No split CSV files found in: {split_dir}")

    print(f"Split dir: {split_dir}")
    print(f"CSV files: {len(files)}")

    all_fps = []
    for path in files:
        df = load_split_csv(path)
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise RuntimeError(f"{path.name}: missing columns {missing}")

        n = len(df)
        item_dups = int(df["item_id"].duplicated().sum())
        fp_dups = int(df["item_fingerprint"].duplicated().sum()) if "item_fingerprint" in df.columns else 0

        pair_bad = 0
        for pair_id, g in df.groupby("pair_id"):
            cts = sorted(g["context_type"].astype(str).str.lower().unique().tolist())
            if len(g) != 2 or cts != ["ambiguous", "disambiguated"]:
                pair_bad += 1

        group_counts = (
            df.drop_duplicates(["dataset", "category", "pair_id"])
            .groupby(["dataset", "category"])
            .size()
            .reset_index(name="pairs")
        )
        non20 = group_counts[group_counts["pairs"] != 20]

        print(f"\n{path.name}")
        print(f"  rows={n}, item_id_dups={item_dups}, fingerprint_dups={fp_dups}, bad_pairs={pair_bad}")
        print(f"  dataset/category groups={len(group_counts)}")
        if len(non20):
            print("  WARNING: groups not equal to 20 pairs:")
            print(non20.to_string(index=False))

        if item_dups or fp_dups or pair_bad:
            raise RuntimeError(f"Validation failed for {path.name}")

        if "item_fingerprint" in df.columns:
            tmp = df[["item_fingerprint"]].copy()
            tmp["file"] = path.name
            all_fps.append(tmp)

    if all_fps:
        all_df = pd.concat(all_fps, ignore_index=True)
        cross_dups = int(all_df["item_fingerprint"].duplicated().sum())
        print(f"\nCross-split duplicate item_fingerprint: {cross_dups}")
        if cross_dups:
            dup = all_df[all_df["item_fingerprint"].duplicated(keep=False)].head(20)
            print(dup.to_string(index=False))
            raise RuntimeError("Cross-split duplicate fingerprints found.")

    print("\nOK: split validation complete.")


if __name__ == "__main__":
    main()
