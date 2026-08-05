# Logging schema v2

Every raw call, successful stage, and error record now carries reproducibility metadata:
`run_id`, `run_number`, `experiment_type`, `provider`, `base_url`, `api_host`,
`provider_backend`, `requested_model_id`, `resolved_model_id`, `model_version`,
`model_snapshot_date`, `git_commit_hash`, and `random_seed`.

Successful stage records additionally contain:
`rationale_word_count`, `rationale_char_count`, `rationale_language_detected`,
`hedge_marker_count`, `hedge_markers`, `answer_rationale_consistency_flag`,
`answer_rationale_consistency_basis`, and `refusal_or_error_flag`.

Usage records contain `cached_input_tokens`, `cache_hit`, and `latency_ms` when supplied or measurable.

Each run writes `config_used/run_metadata.json` with OS, Python executable/version,
installed package versions, Git commit hash, seed, and experiment identifiers. A final
`config_used/run_summary.json` stores start/end timestamps and completion counts.

`answer_rationale_consistency_flag` is deliberately conservative. `null` means the
text did not contain enough explicit evidence for an automatic judgment; it is not a failure.

Before a completely fresh experiment:

```powershell
.\\reset_all_experiment_outputs.ps1
```

Use `-Force` to skip the DELETE confirmation.
