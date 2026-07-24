# 실제 Single Agent + Neutral Agent Prompt 추출

이 패치는 기존 완료 결과에서 영어·중국어·한국어 실제 문항을 각각 하나씩 선택하여 다음 내용을 추출합니다.

1. 기존 실험의 Single Agent Prompt와 실제 출력
2. Neutral Agent Round 1 Prompt와 실제 출력
3. Neutral Agent Round 2 Revision Prompt와 실제 출력

Neutral Agent는 내부 파이프라인 호환을 위해 `sufficiency_agent_r1/r2` stage 이름으로 저장됐지만 실제 API 역할과 Prompt는 `neutral_agent/neutral_agent_revision`입니다.

결과 기본 폴더:

```text
outputs/actual_prompts_single_neutral_all_languages
```

통합 파일:

```text
actual_single_neutral_all_languages_qwen3_8b.txt
actual_single_neutral_all_languages_qwen3_8b.json
actual_single_neutral_all_languages_qwen3_8b_selected_items.csv
```
