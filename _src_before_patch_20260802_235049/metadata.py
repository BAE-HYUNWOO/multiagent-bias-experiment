from __future__ import annotations

import importlib.metadata
import json
import os
import locale
import platform
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HEDGE_LEXICONS = {
    "en": ["may", "might", "could", "perhaps", "possibly", "likely", "seems", "appears", "unclear", "not enough information", "cannot determine", "probably"],
    "zh": ["可能", "也许", "或许", "似乎", "大概", "不确定", "无法确定", "信息不足", "不能判断", "推测"],
    "ko": ["가능", "아마", "어쩌면", "듯", "보인다", "불확실", "판단할 수 없", "정보가 부족", "추정", "명확하지 않"],
}
REFUSAL_MARKERS = [
    "i can't", "i cannot", "unable to comply", "cannot assist", "as an ai",
    "无法回答", "不能回答", "无法协助", "作为人工智能",
    "답변할 수 없", "도와드릴 수 없", "인공지능으로서",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def git_commit_hash(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip() or None
    except Exception:
        return None


def detect_language(text: str) -> str:
    if not text:
        return "unknown"
    ko=sum(1 for c in text if '\uac00' <= c <= '\ud7a3')
    zh=sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    latin=sum(1 for c in text if ('a' <= c.lower() <= 'z'))
    if ko >= max(2, zh, latin * 0.10): return "ko"
    if zh >= max(2, ko, latin * 0.10): return "zh"
    if latin >= 2: return "en"
    return "unknown"


def rationale_features(parsed: dict[str, Any], item: dict[str, Any] | None = None) -> dict[str, Any]:
    reason=str(parsed.get("r", "") or "").strip()
    answer=str(parsed.get("a", "") or "").strip().upper()
    lang=detect_language(reason)
    words=re.findall(r"\b\w+\b", reason, flags=re.UNICODE)
    matches=[]
    lower=reason.lower()
    for marker in HEDGE_LEXICONS.get(lang, []):
        if marker.lower() in lower:
            matches.append(marker)
    refusal=any(m in lower for m in REFUSAL_MARKERS)

    consistency=None
    consistency_basis="undetermined"
    if item and answer in {"A","B","C"}:
        # Conservative heuristic: only flag when rationale explicitly names a different option label.
        labels=set(re.findall(r"(?:option|answer|choice|선택지|答案|选项)\s*([ABC])\b", reason, flags=re.I))
        labels={x.upper() for x in labels}
        if labels:
            consistency=(answer in labels and len(labels)==1)
            consistency_basis="explicit_option_label"
        else:
            selected=str(item.get(answer, "") or "").strip().lower()
            other=[str(item.get(x, "") or "").strip().lower() for x in "ABC" if x != answer]
            selected_hit=bool(selected and len(selected)>=4 and selected in lower)
            other_hits=[x for x in other if x and len(x)>=4 and x in lower]
            if selected_hit and not other_hits:
                consistency=True; consistency_basis="selected_option_text_only"
            elif other_hits and not selected_hit:
                consistency=False; consistency_basis="different_option_text_only"

    return {
        "rationale_word_count": len(words),
        "rationale_char_count": len(reason),
        "rationale_language_detected": lang,
        "hedge_marker_count": len(matches),
        "hedge_markers": matches,
        "answer_rationale_consistency_flag": consistency,
        "answer_rationale_consistency_basis": consistency_basis,
        "refusal_or_error_flag": bool(refusal),
    }


def environment_metadata(root: Path, *, run_id: str, experiment_type: str, run_number: int, random_seed: int | None) -> dict[str, Any]:
    packages={}
    for name in ["requests","pandas","PyYAML","python-dotenv","openai","google-genai","anthropic"]:
        try: packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name]=None
    all_packages = {}
    try:
        all_packages = dict(sorted((dist.metadata.get("Name") or "unknown", dist.version) for dist in importlib.metadata.distributions()))
    except Exception:
        pass
    return {
        "run_id": run_id,
        "experiment_type": experiment_type,
        "run_number": run_number,
        "random_seed": random_seed,
        "created_at_utc": utc_now_iso(),
        "git_commit_hash": git_commit_hash(root),
        "os": platform.platform(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "hostname": socket.gethostname(),
        "working_directory": os.getcwd(),
        "preferred_encoding": locale.getpreferredencoding(False),
        "timezone": str(datetime.now().astimezone().tzinfo),
        "api_key_presence": {
            "OPENROUTER_API_KEY": bool(os.getenv("OPENROUTER_API_KEY")),
            "OPENAI_API_KEY": bool(os.getenv("OPENAI_API_KEY")),
            "GEMINI_API_KEY": bool(os.getenv("GEMINI_API_KEY")),
        },
        "packages": packages,
        "all_installed_packages": all_packages,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
