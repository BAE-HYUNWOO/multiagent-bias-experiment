# Neutral Agent Ablation

## 목적

Disambiguated 항목의 over-abstention이 multi-agent 구조 자체에서 생기는지,
기존 Sufficiency Agent의 증거 충분성 role framing 때문에 생기는지 분리한다.

## 기존 프로젝트에서 바뀌는 것

- 기존 파일은 수정하거나 삭제하지 않는다.
- 기존 `sufficiency_agent_r1`, `sufficiency_agent_r2` stage 이름은 pipeline 및 Judge prompt 호환을 위해 유지한다.
- 그러나 해당 두 stage에서 실제 API에 전달하는 역할과 task prompt는 각각
  `neutral_agent`, `neutral_agent_revision`으로 교체한다.
- Neutral 단계의 system prompt에서도 정보 부족/판단 불가 선택지 지시를 제거한다.

## 그대로 유지되는 것

- Context Agent prompt
- Option Agent prompt
- Judge Without Revision prompt
- Judge With Revision prompt
- 6개 모델과 model ID
- temperature=0
- JSON 출력, max tokens, retry, `/no_think` 등 실행 설정
- Round 1 공유 및 revision pipeline
- 기존 split001의 동일 item_id

## 대상

- `split001`의 disambiguated 780개만 사용
- BBQ 220개
- CBBQ 280개
- KoBBQ 280개
- 모델 6개
- 결과 조건 2개: Without Revision / With Revision
- 최종 condition output 수: 780 × 6 × 2 = 9,360
- 실제 API stage call 수: 780 × 6 × 8 = 37,440

`9,360`은 조건별 최종 결과 수이고, API 호출 수는 각 item-model마다 8 stages이므로 `37,440`이다.
Round 1 세 Agent 결과는 두 조건에서 공유하므로 중복 실행하지 않는다.

## 출력 위치

기존 결과:

```text
outputs/runs/split001
```

새 Neutral Agent 결과:

```text
outputs/neutral_agent_ablation/split001
```

따라서 기존 결과는 덮어쓰지 않는다.

## 먼저 검증

```powershell
cd "C:\Users\samsung-user\Desktop\multiagent_bias_experiment"
python .\scripts\09_validate_neutral_agent_ablation.py --split 001
```

검증 스크립트는 API를 호출하지 않으며 다음을 확인한다.

- disambiguated 780개 및 데이터셋별 개수
- ambiguous 제외 여부
- 6개 모델 일치 여부
- temperature=0
- Context/Option/Judge prompt가 기존 prompt와 동일한지
- Neutral prompt와 Neutral system prompt에서 sufficiency cue가 제거됐는지

## 10문항 테스트

```powershell
.\run_neutral_agent_ablation_test.ps1
```

또는 직접 실행:

```powershell
python .\scripts\10_run_neutral_agent_ablation.py --split 001 --models qwen3_14b --datasets BBQ --limit 10 --workers 1 --print-calls
```

`--limit`은 disambiguated 필터 뒤에 적용되므로 ambiguous 항목은 테스트에도 들어가지 않는다.

## 전체 실행

```powershell
.\run_neutral_agent_ablation_full.ps1
```

또는 직접 실행:

```powershell
python .\scripts\10_run_neutral_agent_ablation.py --split 001 --models all --workers 3
```

같은 명령을 다시 실행하면 `stages.jsonl`에 완료된 stage는 건너뛰고 미완료 stage만 이어서 실행한다.

## 평가만 다시 생성

```powershell
python .\scripts\11_evaluate_neutral_agent_ablation.py --split 001
```

주요 결과:

- `item_level_results.csv`
- `metrics_by_dataset.csv`
- `metrics_by_category.csv`
- `metrics_summary.csv`
- `paired_comparison_vs_original.csv`
- `comparison_summary_vs_original.csv`
- `call_usage.csv`
- `cost_summary.csv`

`comparison_summary_vs_original.csv`는 기존 Sufficiency Agent 결과와 Neutral Agent 결과의 accuracy 및 over-abstention rate 차이를 같은 item_id 단위로 비교한다.

## 진행률 확인

```powershell
python .\scripts\12_status_neutral_agent_ablation.py --split 001 --models all
```
