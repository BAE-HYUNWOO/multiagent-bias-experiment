from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


REQUIRED_COLUMNS = {
    "item_id", "pair_id", "dataset", "language", "category", "context_type",
    "context", "question", "A", "B", "C", "gold_answer", "unknown_answer",
}


class JsonlStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def iter_jsonl(path: str | Path) -> Iterable[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
            except Exception:
                continue


def load_split_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Split CSV not found: {p}")
    df = pd.read_csv(p, dtype=str, encoding="utf-8-sig").fillna("")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Split file missing columns: {sorted(missing)}")
    return df


def find_split_file(split_dir: str | Path, split: str) -> Path:
    split = str(split).strip().lower().replace("split", "")
    split = f"{int(split):03d}"
    split_dir = Path(split_dir)
    candidates = [
        split_dir / f"bbq_cbbq_kobbq_pair20_split{split}.csv",
        split_dir / f"split_{split}_items_master.csv",
        split_dir / f"split{split}.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = sorted(split_dir.glob(f"*split{split}*.csv")) + sorted(split_dir.glob(f"*split_{split}*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find split {split} CSV in {split_dir}")


def stage_key(split: str, model: str, item_id: str, stage: str) -> str:
    return f"{split}|{model}|{item_id}|{stage}"


def load_stage_results(path: str | Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for rec in iter_jsonl(path) or []:
        if rec.get("status") != "done":
            continue
        key = stage_key(str(rec.get("split", "")), str(rec.get("model", "")), str(rec.get("item_id", "")), str(rec.get("stage", "")))
        results[key] = rec
    return results


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame.from_records(records) if records else pd.DataFrame()
