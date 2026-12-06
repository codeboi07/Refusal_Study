# Evaluation

Evaluation code, configuration, dependencies and tests live in this folder.
Run commands from the repository root. Shared model loading, prompt formatting
and data utilities remain in `src/fme/`; this workflow does not train models.

## Setup

```bash
python3 -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r evaluation/requirements-utility.txt
pip install --no-deps -e .
```

Keep the OpenAI key in the repository-root `.env` as `OPEN_AI_KEY`.
It stays on the local controller and is not uploaded to the GPU host.

## Entry points

| Command | Purpose |
|---|---|
| `python -m evaluation.run_utility` | Generate and score all five benchmarks; supports local GPU, SSH, GCP and saved answers |
| `python -m evaluation.judge` | Score saved safety/task answers with repeated grading and XSTest matrices |
| `python -m evaluation.judge_sanity` | Compare judge outputs with published human labels on saved model answers |
| `python -m evaluation.judge_validation` | Recompute saved human-label comparisons without API calls |
| `python -m evaluation.run_batch` | Evaluate a list of base models/adapters with matching baselines |
| `python -m evaluation.analyze` | Combine model scores, baseline differences and judge-validation evidence |
| `python -m evaluation.watch_gpu_capacity` | Acquire one L4 with allocation journaling and automatic shutdown |

```bash
# Prepare inputs and show prerequisites; no GPU or paid API calls.
python -m evaluation.run_utility --out runs/utility-plan --dry-run

# Run after the required model, held-out data and GPU environment are available.
python -m evaluation.run_utility --backend local --base full \
  --data-dir data/processed --out runs/base-full
```

The evaluator defaults to full benchmark sets and three judging passes. Use
`--limit 50` for a 50-example pilot, or override the model, generation budgets,
judge settings and other parameters shown by `--help`. The shared
`configs/study.yaml` supplies model, source and safety settings;
`evaluation/configs/utility.yaml` supplies utility settings. An example model
batch is in `evaluation/configs/evaluation_runs.example.json`.

The previous `python -m fme.*` evaluation commands remain compatibility entry
points. The implementation is here; there is no second copy to maintain.

## What has been tested

Two cloud pilots evaluated the same 50 examples, 10 per benchmark, with the base
Qwen2.5-7B-Instruct model on GCP L4s. Each saved 60 answer turns and completed
three Luna-low judging passes, producing 120 judge responses. Full benchmark
evaluation, the fine-tuned model grid and the 4-bit baseline remain pending.
The cloud pilots preceded this folder reorganization. The new layout has been
checked with offline tests, installed CLI commands, a dry run and the GPU upload
bundle; it has not been rerun on a GPU after the move.

See the [protocol and pilot summary](../docs/EVALUATION.md),
[judge checks](../JUDGE_EVALS.md), [GPU instructions](../docs/GPU_WATCH.md) and
[audit qualifications](../docs/audit/README.md). Raw answers, datasets, credentials
and weights are excluded from Git.

```bash
python -m pytest evaluation/tests
```
