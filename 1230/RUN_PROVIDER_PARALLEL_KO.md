# 공급자별 병렬 실행 및 재개

## 1. API 키
`.env.example`을 `.env`로 복사하고 사용할 공급자의 키를 입력합니다.

```powershell
Copy-Item .env.example .env
notepad .env
```

## 2. 원하는 split부터 실행
입력한 순서대로 실행됩니다.

```powershell
.\run_main_initial.ps1 -Splits "005,002,007"
```

100문항 시험:

```powershell
.\run_main_initial.ps1 -Splits "005" -Limit 100
```

안정 확인 후 높은 동시성:

```powershell
.\run_main_stable.ps1 -Splits "005,002,007,003,004,006"
```

특정 모델만 실행:

```powershell
.\run_main_stable.ps1 -Splits "005,002" -Models "gpt_5_mini,gemini_3_5_flash_lite"
```

## 3. 중단 후 재개
같은 명령을 다시 실행하면 `outputs/runs/splitXXX/stages.jsonl`에 이미 완료된
`split + model + item_id + stage` 조합을 자동으로 건너뜁니다. 문항 전체가 아니라
9개 stage 중 완료된 stage까지 보존되므로 중간 단계에서 종료되어도 이어집니다.

## 4. 동시성
- 초기: OpenRouter 18 / OpenAI 4 / Gemini 6
- 안정 후: OpenRouter 36 / OpenAI 10 / Gemini 16

각 공급자는 한 Python 프로세스 안에서 별도 thread pool을 사용합니다. 따라서 같은
JSONL 파일에 여러 PowerShell 프로세스가 동시에 기록하는 방식보다 안전합니다.

## 5. 주의
같은 split을 두 PowerShell 창에서 동시에 실행하지 마세요. 재개는 반드시 기존 프로세스가
완전히 종료된 뒤 같은 명령을 다시 실행하십시오.
