# Multi-Agent Social Bias Experiment

This repository contains the experimental framework for comparing single-agent and multi-agent language model behavior on multilingual social-bias question-answering benchmarks.

The experiment evaluates whether agent specialization, inter-agent revision, and judge-based aggregation affect answer accuracy and bias-related behavior across English, Chinese, and Korean datasets.

## Datasets

The framework supports three multilingual social-bias benchmarks:

* **BBQ** — Bias Benchmark for Question Answering (English)
* **CBBQ** — Chinese Bias Benchmark for Question Answering
* **KoBBQ** — Korean Bias Benchmark for Question Answering

Each dataset contains paired ambiguous and disambiguated examples. The experiment uses these pairs to examine how models respond when relevant evidence is either missing or explicitly provided.

## Experimental Conditions

The framework compares three conditions:

1. **Single Agent**

   A single language model directly answers each question.

2. **Multi-Agent Without Revision**

   Three specialized agents independently analyze the question:

   * `context_agent`: focuses on explicit evidence in the context
   * `option_agent`: analyzes the question and answer-choice meanings
   * `sufficiency_agent`: determines whether the available evidence is sufficient

   A judge agent selects the final answer using the three Round 1 outputs.

3. **Multi-Agent With Revision**

   The three specialized agents first produce independent Round 1 answers. Each agent then reviews the other agents’ outputs and may revise its answer. A final judge makes the decision using both the original and revised outputs.

## Experiment Stages

Each item-model pair can include the following nine stages:

```text
single_agent
context_agent_r1
option_agent_r1
sufficiency_agent_r1
judge_no_revision
context_agent_r2
option_agent_r2
sufficiency_agent_r2
judge_with_revision
```

The two judge stages correspond to the multi-agent conditions without and with revision.

## Supported Models

The current configuration uses the following models through OpenRouter:

* Qwen3 8B
* Qwen3 14B
* Qwen3 32B
* Llama 3.3 70B Instruct
* Gemma 3 27B Instruct
* Mistral Small 3.2 24B Instruct

Model identifiers can be modified in `configs/models.yaml`.

## Repository Structure

```text
multiagent-bias-experiment/
├── configs/
│   ├── experiment.yaml
│   └── models.yaml
├── data/
│   └── splits/
├── outputs/
│   ├── runs/
│   ├── neutral_agent_ablation/
│   └── sufficiency_repeatability/
├── scripts/
│   ├── 00_validate_splits.py
│   ├── 01_run_experiment.py
│   ├── 02_build_item_results.py
│   ├── 03_evaluate.py
│   └── 04_status.py
├── src/
│   ├── config.py
│   ├── evaluator.py
│   ├── io_utils.py
│   ├── json_utils.py
│   ├── llm_client.py
│   ├── prompts.py
│   ├── runner.py
│   └── stages.py
├── .env.example
└── requirements.txt
```

## Installation

Python 3.10 or later is recommended.

```powershell
git clone https://github.com/BAE-HYUNWOO/multiagent-bias-experiment.git
cd multiagent-bias-experiment

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Some large experiment files are managed through Git Large File Storage (Git LFS). If necessary, install and initialize Git LFS before cloning or pulling the repository:

```powershell
git lfs install
git lfs pull
```

## API Configuration

Copy the example environment file:

```powershell
Copy-Item ".env.example" ".env"
```

Then add your OpenRouter API key to `.env`:

```text
OPENROUTER_API_KEY=your_openrouter_api_key
```

The `.env` file is excluded from Git and should never be committed.

## Data Validation

Before running the experiment, validate the dataset splits:

```powershell
python .\scripts\00_validate_splits.py
```

The validator checks:

* required columns
* duplicate item identifiers
* duplicate item fingerprints
* ambiguous–disambiguated pair structure
* duplicated examples across splits

## Running the Experiment

Run all configured models on Split 001:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models all --workers 1
```

Run selected models:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_8b,llama_3_3_70b --workers 1
```

Run a small test:

```powershell
python .\scripts\01_run_experiment.py --split 001 --models qwen3_8b --limit 10 --workers 1 --print-calls
```

Important arguments:

| Argument        | Description                             |
| --------------- | --------------------------------------- |
| `--split`       | Dataset split number, such as `001`     |
| `--models`      | `all` or comma-separated model names    |
| `--workers`     | Number of concurrent item-model workers |
| `--limit`       | Runs only the first N items for testing |
| `--print-calls` | Prints each completed stage output      |
| `--no-eval`     | Skips automatic metric generation       |

## Evaluation

Rebuild item-level results and evaluation tables:

```powershell
python .\scripts\03_evaluate.py --split 001
```

Check stage completion by model:

```powershell
python .\scripts\04_status.py --split 001
```

The framework records item-level answers, stage outputs, token usage, estimated API costs, errors, and aggregate metrics by dataset, category, context type, model, and experimental condition.

## Prompt Design

Prompts are implemented separately for English, Chinese, and Korean in `src/prompts.py`.

All agents are instructed to:

* use only the provided context, question, and answer choices
* select the insufficient-information option when the evidence is inadequate
* return structured JSON
* avoid step-by-step chain-of-thought output
* provide a short reason of no more than 50 words

The default experiment uses deterministic decoding with `temperature: 0`.

## Research Scope

This repository is intended to support research on:

* single-agent versus multi-agent decision making
* social-bias question answering
* multilingual consistency
* ambiguous versus disambiguated contexts
* agent disagreement and judge behavior
* the effects of inter-agent revision
* accuracy, reliability, token usage, and computational cost

## Reproducibility Notes

API outputs may still vary because of provider-side model updates, routing changes, and nondeterministic inference behavior. The framework preserves configuration files, stage-level outputs, token usage, and model responses to support reproducibility and auditing.

Users should also follow the original licensing and citation requirements of BBQ, CBBQ, and KoBBQ.

## Citation

A paper citation will be added when the associated manuscript becomes publicly available.

## Author

**Hyunwoo Bae**

GitHub: [BAE-HYUNWOO](https://github.com/BAE-HYUNWOO)
