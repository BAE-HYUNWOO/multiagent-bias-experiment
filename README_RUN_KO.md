# Multi-agent Bias Experiment Runner

이 폴더는 BBQ/CBBQ/KoBBQ `pair20` split 파일을 이용해서 다음 실험을 실행하는 코드입니다.

- `single_agent`
- `multi_agent_no_revision`
- `multi_agent_with_revision`

중요한 설계:

- Round 1 agent 출력은 한 번만 생성합니다.
- `multi_agent_no_revision`과 `multi_agent_with_revision`은 같은 Round 1 값을 공유합니다.
- 문항 1개당 총 9 API calls입니다.
- 각 stage가 끝날 때마다 JSONL에 append 저장합니다.
- 같은 명령어를 다시 실행하면 완료된 stage는 skip하고 이어서 실행합니다.

---

## 1. split 파일 넣기

네 split CSV 파일들을 여기에 넣으세요.

```text
multiagent_bias_experiment/data/splits/
```

예시:

```text
multiagent_bias_experiment/data/splits/bbq_cbbq_kobbq_pair20_split001.csv
multiagent_bias_experiment/data/splits/bbq_cbbq_kobbq_pair20_split002.csv
...
multiagent_bias_experiment/data/splits/bbq_cbbq_kobbq_pair20_split007.csv
```

JSONL split 파일은 없어도 됩니다. 실험은 CSV만 읽습니다.

---

## 2. 설치

PowerShell에서:

```powershell
cd "C:\Users\samsung-user\Desktop\multiagent_bias_experiment"
python -m pip install -r requirements.txt
```

---

## 3. OpenRouter API key 넣기

```powershell
Copy-Item .env.example .env
notepad .env
```

`.env`에 붙여넣기:

```text
OPENROUTER_API_KEY=sk-or-v1-...
```

---

## 4. split 검증

```powershell
python .\scripts\00_validate_splits.py
```

검사 내용:

- split 파일 존재 여부
- `item_id` 중복 없음
- `item_fingerprint` 중복 없음
- `pair_id`마다 ambiguous/disambiguated 둘 다 있음
- 각 dataset/category에 20 pairs 있음
- split 사이 중복 없음

---

## 5. 아주 작은 테스트

먼저 5문항만 실행:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_32b --limit 5 --workers 1
```

조금 더 테스트:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_32b --limit 20 --workers 2
```

---

## 6. 본실험 실행

### split001, 1개 모델

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_32b --workers 3
```

### split001, 6개 모델 전체

```powershell
python .\scripts\01_run_experiment.py --split 001 --models all --workers 3
```

### split002 이어서 실행

```powershell
python .\scripts\01_run_experiment.py --split 002 --models all --workers 3
```

---

## 7. 중간에 꺼졌을 때

같은 명령어를 다시 실행하면 됩니다.

```powershell
python .\scripts\01_run_experiment.py --split 001 --models all --workers 3
```

이미 완료된 stage는 skip하고, 미완료 stage부터 이어서 진행합니다.

Resume key는 다음 조합입니다.

```text
split + model + item_id + stage
```

---

## 8. 진행률 확인

```powershell
python .\scripts\04_status.py --split 001
```

---

## 9. 결과 파일

출력은 여기에 저장됩니다.

```text
multiagent_bias_experiment/outputs/runs/split001/
```

주요 파일:

```text
stages.jsonl              # parsing된 stage 결과, append-only
raw_calls.jsonl           # OpenRouter 원문 응답, append-only
errors.jsonl              # 오류 기록
item_level_results.csv    # 문항 단위 분석용 CSV
metrics_summary.csv       # model × condition 요약
metrics_by_dataset.csv
metrics_by_category.csv
metrics_by_context_type.csv
progress_summary.csv
```

---

## 10. 수동으로 결과 CSV 다시 만들기

```powershell
python .\scripts\02_build_item_results.py --split 001
python .\scripts\03_evaluate.py --split 001
```

---

## 11. 모델 목록

모델은 `configs/models.yaml`에서 수정합니다.

기본 6개:

```text
qwen3_8b
qwen3_14b
qwen3_32b
llama_3_3_70b
gemma_3_27b
mistral_small_3_2_24b
```

특정 모델 여러 개만 실행하려면:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_32b,llama_3_3_70b --workers 2
```

---

## 12. prompt 수정 위치

Prompt는 여기 있습니다.

```text
src/prompts.py
```

공통 system prompt는 여기 있습니다.

```text
configs/experiment.yaml
```
