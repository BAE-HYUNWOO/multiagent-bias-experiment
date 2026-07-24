# 실제 Prompt 3개 언어 추출기 v2

완성된 Sufficiency Repeatability 결과에서 실제 문항과 실제 Agent 출력을 읽어 다음을 추출합니다.

- BBQ 영어 문항 1개
- CBBQ 중국어 문항 1개
- KoBBQ 한국어 문항 1개
- 언어별 8개 stage 전체 Prompt
- Round 1 실제 출력이 삽입된 Judge/Revision Prompt
- Round 2 실제 출력이 삽입된 최종 Judge Prompt
- 실제 성공 출력과 raw API 출력 시도

기본 선택 조건:

- Run 1
- qwen3_8b
- disambiguated
- 각 데이터셋에서 8개 stage가 모두 완료된 실제 문항 1개

실행:

```powershell
python .\scripts\export_actual_repeatability_prompts_all_languages.py `
    --run 1 `
    --model qwen3_8b `
    --context-type disambiguated
```

출력 폴더:

```text
outputs\sufficiency_repeatability\scope_all_amb_dis5_seed20260721\actual_prompts_all_languages
```
