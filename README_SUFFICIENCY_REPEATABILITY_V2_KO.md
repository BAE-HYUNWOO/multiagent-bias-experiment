# Sufficiency Agent 반복 안정성 실험 v2

기존 프로젝트 파일과 기존 결과를 수정하지 않고, 원본 Sufficiency Agent 파이프라인을 반복 실행합니다.

## 반영한 설계

- 기본 샘플: 카테고리마다 동일한 `pair_id` 5개를 고정 seed로 추출
- 각 pair에서 ambiguous 1개와 disambiguated 1개를 모두 사용
- 따라서 카테고리당 `ambiguous 5 + disambiguated 5 = 10개`
- 전체 범위:
  - BBQ: 110개
  - CBBQ: 140개
  - KoBBQ: 140개
  - 합계: 390개
- 모델: 기존 6개 전부
  - Gemma 3 27B
  - Llama 3.3 70B
  - Mistral Small 3.2 24B
  - Qwen3 8B / 14B / 32B
- temperature가 0이 아니면 실행 중단
- Single Agent 제외
- 전체 8-stage pipeline을 독립적으로 3회 실행
- 각 run의 `stages.jsonl`, `raw_calls.jsonl`, `errors.jsonl`에 `"run": 1/2/3` 필드 저장
- 고정 샘플 item_id와 pair_id 목록 별도 저장
- Judge Without/With Revision의 agreement, answer flip, run별 accuracy, accuracy 표준편차 자동 계산

## 수량

- item-model-run workflow: `390 × 6 × 3 = 7,020`
- Judge output: `7,020 × 2 = 14,040`
- 실제 API stage call: `7,020 × 8 = 56,160`

## 패치 적용

ZIP을 프로젝트 루트에 압축 해제하면 `scripts/run_sufficiency_repeatability.py`가 추가 또는 교체됩니다.

## API 호출 없이 샘플 확인

```powershell
cd "C:\Users\samsung-user\Desktop\multiagent_bias_experiment"

python .\scripts\run_sufficiency_repeatability.py `
    --scope all `
    --context-types both `
    --per-context-category 5 `
    --runs 3 `
    --models all `
    --prepare-only
```

## 전체 실행

```powershell
python .\scripts\run_sufficiency_repeatability.py `
    --scope all `
    --context-types both `
    --per-context-category 5 `
    --runs 3 `
    --models all `
    --workers 3 `
    --print-calls
```

## BBQ 파일럿

```powershell
python .\scripts\run_sufficiency_repeatability.py `
    --scope bbq `
    --context-types both `
    --per-context-category 5 `
    --runs 3 `
    --models all `
    --workers 3 `
    --print-calls
```

## 기본 출력 폴더

```text
outputs\sufficiency_repeatability\scope_all_amb_dis5_seed20260721
```

## 주요 출력

```text
sample_data\sample_item_ids.csv
sample_data\sample_item_ids.txt
sample_data\sample_pair_ids.csv
sample_manifest.json

run_01\split001\stages.jsonl
run_01\split001\raw_calls.jsonl
run_02\split001\stages.jsonl
run_02\split001\raw_calls.jsonl
run_03\split001\stages.jsonl
run_03\split001\raw_calls.jsonl

combined_stages.jsonl
combined_raw_calls.jsonl
combined_errors.jsonl
combined_judge_outputs.csv
judge_outputs_long.csv
item_model_judge_stability.csv
accuracy_by_run.csv
accuracy_variability_summary.csv
category_accuracy_by_run.csv
category_accuracy_variability_summary.csv
stability_by_model_dataset_context_condition.csv
stability_by_model_dataset_category_context_condition.csv
stability_overall_by_model_condition.csv
combined_cost_summary.csv
```
