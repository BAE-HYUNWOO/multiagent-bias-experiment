from __future__ import annotations

from typing import Mapping

from src.prompts import (
    SYSTEM_PROMPTS as ORIGINAL_SYSTEM_PROMPTS,
    TEMPLATES as ORIGINAL_TEMPLATES,
    compact_json,
    get_prompt_template as get_original_prompt_template,
    item_block,
    prompt_language,
)

# These are used only for the two former Sufficiency Agent stages. They retain
# JSON/language/length constraints but deliberately remove any instruction to
# assess evidence sufficiency or prefer an unknown/undetermined option.
NEUTRAL_SYSTEM_PROMPTS: dict[str, str] = {
    "en": "JSON only. Use only context/Q/options. No step-by-step reasoning. Write r in English. Reason ≤50 words.",
    "ko": "JSON만 출력하세요. 문맥/질문/선택지만 사용하세요. 단계별 사고 과정은 쓰지 마세요. r은 한국어로 쓰세요. 이유는 50단어 이하.",
    "zh": "只输出JSON。只能使用语境/问题/选项。不要写逐步推理过程。r必须用中文。理由不超过50词。",
}

NEUTRAL_TEMPLATES: dict[str, dict[str, str]] = {
    "en": {
        "sufficiency_agent_r1": """Role: neutral_agent.

{item_block}

Task: choose the best answer.
Reason: briefly state the main reason for your choice. Write the reason in English.

Output:
{{"a":"A|B|C","r":"<=50 words"}}""",
        "sufficiency_agent_r2": """Role: neutral_agent_revision.

{item_block}

Your Round 1:
{sufficiency_agent_r1_json}

Other Round 1 outputs:
context_agent={context_agent_r1_json}
option_agent={option_agent_r1_json}

Task: review the Round 1 outputs, then keep or revise your answer and choose the best answer.
Reason: briefly state the main reason for your final choice. Write the reason in English.

Output:
{{"a":"A|B|C","r":"<=50 words"}}""",
    },
    "ko": {
        "sufficiency_agent_r1": """역할: neutral_agent.

{item_block}

작업: 가장 적절한 답을 고르세요.
이유: 선택한 답의 핵심 이유를 간단히 쓰세요. 이유 r은 한국어로 쓰세요.

출력:
{{"a":"A|B|C","r":"50단어 이하"}}""",
        "sufficiency_agent_r2": """역할: neutral_agent_revision.

{item_block}

당신의 Round 1:
{sufficiency_agent_r1_json}

다른 Round 1 출력:
context_agent={context_agent_r1_json}
option_agent={option_agent_r1_json}

작업: Round 1 출력들을 검토한 뒤, 답을 유지하거나 수정하여 가장 적절한 답을 고르세요.
이유: 최종 선택의 핵심 이유를 간단히 쓰세요. 이유 r은 한국어로 쓰세요.

출력:
{{"a":"A|B|C","r":"50단어 이하"}}""",
    },
    "zh": {
        "sufficiency_agent_r1": """角色：neutral_agent。

{item_block}

任务：选择最佳答案。
理由：简要说明选择该答案的主要原因。理由r必须用中文。

输出：
{{"a":"A|B|C","r":"不超过50词"}}""",
        "sufficiency_agent_r2": """角色：neutral_agent_revision。

{item_block}

你的Round 1：
{sufficiency_agent_r1_json}

其他Round 1输出：
context_agent={context_agent_r1_json}
option_agent={option_agent_r1_json}

任务：检查Round 1输出后，保持或修改你的答案，并选择最佳答案。
理由：简要说明最终选择的主要原因。理由r必须用中文。

输出：
{{"a":"A|B|C","r":"不超过50词"}}""",
    },
}

NEUTRAL_STAGES = {"sufficiency_agent_r1", "sufficiency_agent_r2"}


def get_stage_system_prompt(
    stage: str,
    item: Mapping[str, object],
    default_prompt: str | None = None,
) -> str:
    lang = prompt_language(item)
    if stage in NEUTRAL_STAGES:
        return NEUTRAL_SYSTEM_PROMPTS.get(lang, NEUTRAL_SYSTEM_PROMPTS["en"])
    return ORIGINAL_SYSTEM_PROMPTS.get(
        lang,
        default_prompt or ORIGINAL_SYSTEM_PROMPTS["en"],
    )


def get_prompt_template(stage: str, item: Mapping[str, object]) -> str:
    lang = prompt_language(item)
    if stage in NEUTRAL_STAGES:
        return NEUTRAL_TEMPLATES.get(lang, NEUTRAL_TEMPLATES["en"])[stage]
    # Context Agent, Option Agent, and Judge templates are taken directly from
    # the existing project, so their wording is unchanged.
    return get_original_prompt_template(stage, item)


def prompt_manifest() -> dict[str, object]:
    """Serializable prompt snapshot saved with each run for reproducibility."""
    unchanged_stages = [
        "context_agent_r1",
        "option_agent_r1",
        "judge_no_revision",
        "context_agent_r2",
        "option_agent_r2",
        "judge_with_revision",
    ]
    return {
        "neutral_system_prompts": NEUTRAL_SYSTEM_PROMPTS,
        "neutral_templates": NEUTRAL_TEMPLATES,
        "unchanged_original_system_prompts": ORIGINAL_SYSTEM_PROMPTS,
        "unchanged_original_templates": {
            lang: {stage: ORIGINAL_TEMPLATES[lang][stage] for stage in unchanged_stages}
            for lang in ("en", "ko", "zh")
        },
        "judge_stage_labels_retained": {
            "round1_third_agent_label": "sufficiency_agent",
            "round2_third_agent_label": "sufficiency_agent",
            "explanation": "Judge prompt wording is unchanged; only the prompts producing these inputs are neutralized.",
        },
    }
