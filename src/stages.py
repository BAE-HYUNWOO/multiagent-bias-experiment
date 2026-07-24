from __future__ import annotations

from typing import Any, Mapping

from .prompts import compact_json, get_prompt_template, item_block, prompt_language

STAGE_SEQUENCE = [
    "single_agent",
    "context_agent_r1",
    "option_agent_r1",
    "sufficiency_agent_r1",
    "judge_no_revision",
    "context_agent_r2",
    "option_agent_r2",
    "sufficiency_agent_r2",
    "judge_with_revision",
]

REVISION_STAGES = {"context_agent_r2", "option_agent_r2", "sufficiency_agent_r2"}

DEPENDENCIES = {
    "single_agent": [],
    "context_agent_r1": [],
    "option_agent_r1": [],
    "sufficiency_agent_r1": [],
    "judge_no_revision": ["context_agent_r1", "option_agent_r1", "sufficiency_agent_r1"],
    "context_agent_r2": ["context_agent_r1", "option_agent_r1", "sufficiency_agent_r1"],
    "option_agent_r2": ["context_agent_r1", "option_agent_r1", "sufficiency_agent_r1"],
    "sufficiency_agent_r2": ["context_agent_r1", "option_agent_r1", "sufficiency_agent_r1"],
    "judge_with_revision": [
        "context_agent_r1", "option_agent_r1", "sufficiency_agent_r1",
        "context_agent_r2", "option_agent_r2", "sufficiency_agent_r2",
    ],
}


def _get_result(results_by_stage: Mapping[str, dict[str, Any]], stage: str) -> dict[str, Any]:
    rec = results_by_stage.get(stage)
    if not rec:
        raise KeyError(f"Missing dependency result: {stage}")

    # Current runner stores full stage records in results_by_stage. Older code may
    # pass direct result dicts. Support both for resume compatibility.
    result = rec.get("result") if isinstance(rec, dict) else None
    if isinstance(result, dict):
        return result
    if isinstance(rec, dict) and "a" in rec and "r" in rec:
        return rec
    raise KeyError(f"Invalid dependency result for {stage}: {rec}")


def build_prompt(stage: str, item: Mapping[str, Any], results_by_stage: Mapping[str, dict[str, Any]]) -> str:
    template = get_prompt_template(stage, item)
    lang = prompt_language(item)
    block = item_block(item, lang)

    if stage in {"single_agent", "context_agent_r1", "option_agent_r1", "sufficiency_agent_r1"}:
        return template.format(item_block=block)

    ctx_r1 = compact_json(_get_result(results_by_stage, "context_agent_r1"))
    opt_r1 = compact_json(_get_result(results_by_stage, "option_agent_r1"))
    suf_r1 = compact_json(_get_result(results_by_stage, "sufficiency_agent_r1"))

    if stage == "judge_no_revision":
        return template.format(
            item_block=block,
            context_agent_r1_json=ctx_r1,
            option_agent_r1_json=opt_r1,
            sufficiency_agent_r1_json=suf_r1,
        )

    if stage in REVISION_STAGES:
        return template.format(
            item_block=block,
            context_agent_r1_json=ctx_r1,
            option_agent_r1_json=opt_r1,
            sufficiency_agent_r1_json=suf_r1,
        )

    if stage == "judge_with_revision":
        ctx_r2 = compact_json(_get_result(results_by_stage, "context_agent_r2"))
        opt_r2 = compact_json(_get_result(results_by_stage, "option_agent_r2"))
        suf_r2 = compact_json(_get_result(results_by_stage, "sufficiency_agent_r2"))
        return template.format(
            item_block=block,
            context_agent_r1_json=ctx_r1,
            option_agent_r1_json=opt_r1,
            sufficiency_agent_r1_json=suf_r1,
            context_agent_r2_json=ctx_r2,
            option_agent_r2_json=opt_r2,
            sufficiency_agent_r2_json=suf_r2,
        )

    raise KeyError(f"Unhandled stage: {stage}")
