사용법

프로젝트 루트에서 실행:

python .\scripts\export_actual_repeatability_prompts.py `
    --run 1 `
    --model qwen3_8b `
    --item-id BBQ_Race_ethnicity_S001_P008_dis

출력 위치:
outputs\sufficiency_repeatability\scope_all_amb_dis5_seed20260721\actual_prompts_run01_qwen3_8b_BBQ_Race_ethnicity_S001_P008_dis.txt
outputs\sufficiency_repeatability\scope_all_amb_dis5_seed20260721\actual_prompts_run01_qwen3_8b_BBQ_Race_ethnicity_S001_P008_dis.json

포함 내용:
- 매 API call에 사용한 system prompt
- Round 1 Context/Option/Sufficiency prompt
- Judge Without Revision prompt
- Round 2 Context/Option/Sufficiency revision prompt
- Judge With Revision prompt
- 각 단계의 실제 성공 output
- 같은 prompt에 대한 실패/성공 raw API attempts
