# Logging Schema V3

Every successful or failed API stage retains as much reproducibility and diagnostic information as practical without storing API keys.

## Per raw API call (`raw_calls.jsonl`)
- run identity: `run_id`, `run_number`, `experiment_type`, split/model/item/stage/attempt
- code/config identity: `git_commit_hash`, `random_seed`, requested/resolved model IDs, model version/snapshot
- routing: provider, base URL, API host, downstream provider when returned
- exact prompts and SHA-256 hashes
- sanitized request payload (authorization headers/API keys are never logged)
- request URL/method, HTTP status, response headers, internal transport attempt count and retry error history
- UTC transport start/end, client latency
- full raw response, raw response preview, extracted raw text and text hash
- tokens, cache tokens/hit, configured prices and estimated costs
- parse status and finish reason

## Successful stage (`stages.jsonl`)
Includes final parsed result, item metadata, model/provider/run metadata, usage/cost/cache/latency/HTTP fields, rationale length/language, hedge markers, conservative answer-rationale consistency flag, and refusal/error flag.

## Errors (`errors.jsonl`)
Includes error type/message, exact prompts and hashes, raw response/request payload when available, token/cost/latency/HTTP details, and retry attempt.

## Run metadata
`config_used/run_metadata.json` records OS, Python, CPU, hostname, timezone, working directory, Git hash, key presence (never values), selected package versions, and all installed package versions.

`config_used/run_summary.json` records start/end, elapsed seconds/hours, item/model counts, worker plan, planned/completed/failed pairs, and success rate.

## Console transcript
`run_all_splits_001_007.ps1` writes `outputs/run_all_splits_<timestamp>.log`.
