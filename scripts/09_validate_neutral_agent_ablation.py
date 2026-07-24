from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_experiment_config, load_models  # noqa: E402
from src.io_utils import find_split_file, load_split_csv  # noqa: E402
from src.prompts import get_prompt_template as original_template  # noqa: E402
from neutral_agent_ablation.prompts import (  # noqa: E402
    NEUTRAL_SYSTEM_PROMPTS,
    get_prompt_template,
)

EXPECTED_MODELS = {
    "gemma_3_27b",
    "llama_3_3_70b",
    "mistral_small_3_2_24b",
    "qwen3_8b",
    "qwen3_14b",
    "qwen3_32b",
}
EXPECTED_DATASET_COUNTS = {"BBQ": 220, "CBBQ": 280, "KoBBQ": 280}
UNCHANGED_STAGES = [
    "context_agent_r1", "option_agent_r1", "judge_no_revision",
    "context_agent_r2", "option_agent_r2", "judge_with_revision",
]
FORBIDDEN_NEUTRAL_CUES = {
    "en": ["sufficient", "insufficient", "not enough info", "undetermined", "cannot be determined"],
    "ko": ["충분", "부족", "판단 불가", "알 수 없음", "정보 부족"],
    "zh": ["充分", "不足", "无法判断", "不能确定", "信息不足"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Neutral Agent ablation before API use.")
    parser.add_argument("--split", default="001")
    args = parser.parse_args()

    cfg = load_experiment_config(ROOT / "configs" / "experiment_neutral_agent.yaml")
    models = load_models(ROOT / "configs" / "models.yaml")
    split = f"{int(str(args.split).replace('split', '')):03d}"
    frame = load_split_csv(find_split_file(cfg.split_dir, split))
    dis = frame[frame["context_type"].str.lower().eq("disambiguated")].copy()

    errors: list[str] = []
    if cfg.temperature != 0:
        errors.append(f"temperature must be 0, got {cfg.temperature}")
    if set(models) != EXPECTED_MODELS:
        errors.append(f"model set mismatch: {sorted(models)}")
    counts = dis["dataset"].value_counts().to_dict()
    if counts != EXPECTED_DATASET_COUNTS:
        errors.append(f"disambiguated dataset counts mismatch: {counts}")
    if len(dis) != 780:
        errors.append(f"expected 780 disambiguated items, got {len(dis)}")
    if not dis["context_type"].str.lower().eq("disambiguated").all():
        errors.append("ambiguous item present after filtering")

    samples = {
        lang: dis[dis["language"].str.lower().eq(lang)].iloc[0].to_dict()
        for lang in ("en", "ko", "zh")
    }
    for lang, item in samples.items():
        for stage in UNCHANGED_STAGES:
            if get_prompt_template(stage, item) != original_template(stage, item):
                errors.append(f"unchanged prompt mismatch: language={lang}, stage={stage}")
        text = (
            get_prompt_template("sufficiency_agent_r1", item)
            + "\n"
            + get_prompt_template("sufficiency_agent_r2", item)
            + "\n"
            + NEUTRAL_SYSTEM_PROMPTS[lang]
        ).lower()
        for cue in FORBIDDEN_NEUTRAL_CUES[lang]:
            if cue.lower() in text:
                errors.append(f"neutral prompt still contains sufficiency cue: language={lang}, cue={cue!r}")

    print("Neutral Agent ablation validation")
    print(f"  split: {split}")
    print(f"  disambiguated items: {len(dis)}")
    print(f"  dataset counts: {counts}")
    print(f"  models: {', '.join(models.keys())}")
    print(f"  item-model jobs: {len(dis) * len(models):,}")
    print(f"  condition outputs: {len(dis) * len(models) * 2:,}")
    print(f"  API stage calls: {len(dis) * len(models) * 8:,}")

    if errors:
        print("\n[FAILED]")
        for error in errors:
            print(f"  - {error}")
        raise SystemExit(1)
    print("\n[OK] Existing files are untouched; scope and prompts match the ablation design.")


if __name__ == "__main__":
    main()
