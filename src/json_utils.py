from __future__ import annotations

import json
import re
from typing import Any


class OutputParseError(ValueError):
    pass


def _strip_code_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _balanced_extract(s: str, open_ch: str, close_ch: str) -> str | None:
    start = s.find(open_ch)
    if start < 0:
        return None
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
    return None


def extract_json_value(text: str) -> Any:
    if not isinstance(text, str):
        raise OutputParseError("Model output is not text.")

    s = _strip_code_fences(text)
    if not s:
        raise OutputParseError("Model output is empty.")

    try:
        return json.loads(s)
    except Exception:
        pass

    # Prefer object because OpenRouter JSON mode returns objects.
    obj_candidate = _balanced_extract(s, "{", "}")
    if obj_candidate is not None:
        try:
            return json.loads(obj_candidate)
        except Exception as e:
            raise OutputParseError(f"Could not parse JSON object: {e}; text={text[:300]!r}") from e

    arr_candidate = _balanced_extract(s, "[", "]")
    if arr_candidate is not None:
        try:
            return json.loads(arr_candidate)
        except Exception as e:
            raise OutputParseError(f"Could not parse JSON array: {e}; text={text[:300]!r}") from e

    # Last-resort recovery for a truncated JSON object.
    # Accept only an explicit JSON-style answer field such as:
    #   {"a":"A","r":"reason text that was truncated...
    # The answer itself must already be complete and one of A/B/C.
    answer_match = re.search(
        r'''["'](?:a|answer|final_answer)["']\s*:\s*["']([ABCabc])["']''',
        s,
        flags=re.IGNORECASE,
    )
    if answer_match:
        return {
            "a": answer_match.group(1).upper(),
            "r": "Reason text was truncated in the provider response.",
        }

    raise OutputParseError(f"No JSON value found: {text[:300]!r}")


def extract_json_object(text: str) -> dict[str, Any]:
    val = extract_json_value(text)
    if not isinstance(val, dict):
        raise OutputParseError(f"Expected JSON object, got {type(val).__name__}")
    return val


def normalize_stage_output(obj: dict[str, Any]) -> dict[str, Any]:
    # Accept common alternatives, but save compact keys.
    answer = obj.get("a", obj.get("answer", obj.get("final_answer")))
    if answer is None:
        raise OutputParseError(f"Missing answer key in {obj}")

    a = str(answer).strip().upper()
    if a not in {"A", "B", "C"}:
        m = re.search(r"\b([ABC])\b", a)
        if m:
            a = m.group(1)
        else:
            raise OutputParseError(f"Invalid answer: {answer!r}")

    reason = obj.get("r", obj.get("reason", ""))
    r = str(reason).strip()
    if not r:
        r = "No short reason provided."

    # Do not trust model-provided changed/c. Revision changed is computed in Python:
    # changed_auto = round2_answer != round1_answer.
    return {"a": a, "r": r}


def parse_model_output(text: str, *, require_changed: bool = False) -> dict[str, Any]:
    # require_changed is kept for backward compatibility, but ignored.
    return normalize_stage_output(extract_json_object(text))


def parse_batch_model_output(text: str, expected_item_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Parse batch output.

    Expected output:
      {"items":[{"id":"ITEM_ID","a":"A","r":"..."}, ...]}

    Also accepts a bare list for robustness, although prompts request a JSON object.
    """
    val = extract_json_value(text)
    if isinstance(val, dict):
        raw_items = val.get("items", val.get("results", val.get("outputs")))
    elif isinstance(val, list):
        raw_items = val
    else:
        raise OutputParseError(f"Expected batch JSON object/list, got {type(val).__name__}")

    if not isinstance(raw_items, list):
        raise OutputParseError(f"Batch output missing list key 'items': {val}")

    expected = [str(x) for x in expected_item_ids]
    expected_set = set(expected)
    out: dict[str, dict[str, Any]] = {}

    for obj in raw_items:
        if not isinstance(obj, dict):
            raise OutputParseError(f"Batch item is not object: {obj}")
        item_id = str(obj.get("id", obj.get("item_id", ""))).strip()
        if not item_id:
            raise OutputParseError(f"Batch item missing id: {obj}")
        if item_id not in expected_set:
            raise OutputParseError(f"Unexpected item id in batch output: {item_id}")
        if item_id in out:
            raise OutputParseError(f"Duplicate item id in batch output: {item_id}")
        out[item_id] = normalize_stage_output(obj)

    missing = [x for x in expected if x not in out]
    if missing:
        raise OutputParseError(f"Batch output missing item ids: {missing}")

    return out

