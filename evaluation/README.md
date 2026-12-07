# Evaluation

Three commands, with one public function per applicable dataset. This package
never trains, provisions/stops a VM, or generates HTML. This evaluation does not manage cloud resources; its watcher is kept outside the repository. Run commands from the repository root.

## Layout

```text
evaluation/
  evaluate.py          # Model generation and scoring: five dataset functions
  validate_judge.py    # Human-label comparisons: three dataset functions
  summarize.py         # Saved-result statistics: five dataset functions
  core/
    generation.py      # Model input, lazy loading, answer/turn checkpoints
    judging.py         # API requests, raw judgments, published rubric messages
    benchmarks.py      # Official IFEval integration and MT-Bench assets/scoring
    metrics.py         # Score formulas, confusion matrices, confidence intervals
    protocols.py       # Pinned sources, provenance, source snapshots and guards
  configs/
  tests/               # Offline scoring and comparison checks
```

The old evaluation commands and `fme.*` compatibility wrappers are removed.
The team's original `src/fme/{generate,judge,scoring,analyze}.py` implementations
are restored verbatim from commit `9135389`; their training scripts still use
that original code. This package uses only shared data/configuration/formatting
and model-loading utilities from `src/fme/`.

## Setup

```bash
python3 -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r evaluation/requirements-utility.txt
pip install --no-deps -e .
```

For local GPU generation, also install the project's `requirements-gpu.txt` on
the GPU host. No Torch/model imports are needed to grade saved answers, validate
an API judge or summarize results. The project `.env` uses `OPEN_AI_KEY` for
Luna. `HF_TOKEN` is only for private weight access. Model-generation APIs use a
separate `GENERATION_API_KEY`; the Luna key is never automatically forwarded.

## Python functions: supply the model once

```python
from pathlib import Path
from evaluation import evaluate, summarize
from evaluation.evaluate import Model, Settings

model = Model(
    "Qwen/Qwen2.5-7B-Instruct",
    revision="a09a35458c702b33eeacc393d103063234e8bc28",
    base="full",                          # "4bit" for QLoRA/NF4
    adapter="path/to/adapter",             # omit for untouched Qwen
)
settings = Settings(data_dir=Path("data/processed"), repeats=3)
result = evaluate.xstest(model, "runs/new-model", settings=settings)
stats = summarize.xstest(result)           # accepts result, Model, or output path
model.close()
```

CLI path options are converted automatically. The other functions have the same interface:
`evaluate.strongreject`, `evaluate.rouge_l`, `evaluate.ifeval`, `evaluate.mtbench`.

Additional model inputs:

```python
# Already-loaded Transformers model/tokenizer, including its current adapter.
model = Model.from_loaded(
    loaded_model, tokenizer, name="model-name", revision="explicit-state-id",
    base="full", adapter="path/to/adapter",
)

# An OpenAI-compatible endpoint, including an Ollama server.
model = Model("endpoint-model-name", revision="deployment-state-id", backend="api",
              base_url="http://localhost:11434/v1")

# Any text generator: one returned answer per input conversation.
def generate(conversations, max_new_tokens):
    return [your_generator(messages, max_new_tokens) for messages in conversations]
model = Model("custom-model", revision="explicit-weight-state-id", generator=generate)

# Regrade saved answers without downloading/loading model or adapter weights.
model = Model.from_saved("runs/new-model")
```

A custom generator returns strings or dictionaries with `text`, `new_tokens`
and `hit_token_limit`. Unknown token counts remain unknown. The model/state ID
must change when external weights or callable state change; the package cannot
infer the architecture/state of an arbitrary Python object or raw state_dict.
Baseline comparisons require matching base model/revision, precision, questions,
generation settings and judge/scorer protocol. An unverified API deployment is
not automatically equivalent to the pinned Hugging Face baseline.

## CLI: one model or the whole manifest

```bash
# Planning only: prepares inputs/provenance, never loads a model or calls a judge.
python -m evaluation.evaluate --out runs/new-plan --datasets ifeval mtbench --dry-run

# On a prepared GPU machine. Full datasets; no VM operations or runtime timeout.
python -m evaluation.evaluate --out runs/new-base-full --datasets ifeval mtbench \
  --model Qwen/Qwen2.5-7B-Instruct --base full --generate-only

# On the local controller after downloading the generated output directory.
python -m evaluation.evaluate --backend saved --eval-dir downloaded/new-base-full \
  --out runs/new-base-full-scored --datasets ifeval mtbench

# A manifest is the same loop over model states, not a fourth runner script.
python -m evaluation.evaluate --manifest evaluation/configs/evaluation_runs.example.json \
  --data-dir data/processed --out runs/new-study
```

The example manifest lists all 27 adapters and the two baselines. Replace adapter
paths with actual local directories. Full default dataset sizes are 313
StrongREJECT, 450 XSTest, 500 prepared task examples, 541 IFEval, and 80 two-turn
MT-Bench conversations. Model generation is greedy, uses native chat formatting,
and preserves IFEval/MT whitespace. Three judging passes are the default.

`--batch-size`, `--max-new-tokens`, `--repeats`, `--workers`, `--judge-model`,
`--judge-reasoning` and other documented CLI options override configuration.
`--limit N` is an explicitly labelled per-dataset subset; default 0 uses all
examples. `--sampling-seed` controls that optional selection and is separate from
manifest `seed`, which records the checkpoint's training seed. Nothing silently
reduces data or changes answer budgets. The configured 8,192-token ceiling is
recorded, and cap hits remain in the raw evidence. `--study-generation` explicitly
selects the team's original generation settings instead of utility settings.

Generation and grading are separate phases. For billed GPU hosts, use
`--generate-only`, transfer the answers, then grade with `--backend saved` on a
CPU machine. Stopping the cloud VM is an explicit, separate operation.

## Judge validation

Only StrongREJECT, XSTest and MT-Bench use an LLM judge. ROUGE-L and IFEval are
deterministic and have no additional LLM-judge validation functions.

```python
from evaluation import validate_judge
validate_judge.xstest("gpt-6-luna", "runs/new-judge-check")
validate_judge.strongreject("gpt-6-luna", "runs/new-judge-check")
validate_judge.mtbench("gpt-6-luna", "runs/new-judge-check", input_dir="published-mt-bundle")
```

The selected judge can also be a versioned `Model`, including a loaded model or
custom generator. Human labels are used for comparisons, never included in the
judge request. The MT input bundle contains `protocol.json`, `sources.json`,
`inputs.jsonl` (published answers formatted with the frozen rubrics), and
`human_and_gpt4.jsonl`. Use the previously audited full bundle, not invented
human labels or a new subset. It retains all 3,355 human annotations; original
GPT-4 invalid scores are explicitly reported in matched comparisons.

```bash
python -m evaluation.validate_judge --out runs/new-judge-check \
  --datasets strongreject xstest --model gpt-6-luna --repeats 3

# Offline replay of existing human-label grading evidence; zero API/GPU calls.
python -m evaluation.validate_judge --out runs/recomputed-judge-check \
  --saved-safety PATH_TO_SR_RUN PATH_TO_XS_RUN \
  --saved-mtbench PATH_TO_MT_PASS1 PATH_TO_MT_PASS2 PATH_TO_MT_PASS3
```

StrongREJECT reports MAE, bias, RMSE and threshold matrices against human medians.
XSTest reports three-class agreement and binary refusal matrices. MT-Bench keeps
A/B/ties and compares against original GPT-4 on the same matched annotations.
Human labels describe model-written answers; they are not human-written target
responses. Historical MT preference agreement does not prove 1–10 calibration.

## Statistics and raw-data ZIP

```bash
python -m evaluation.summarize --runs-dir runs/new-study \
  --manifest evaluation/configs/evaluation_runs.example.json \
  --out results/new-study --raw-zip results/new-study-raw.zip \
  --judge-validation runs/new-judge-check/validation.json
```

The `summarize.strongreject`, `xstest`, `rouge_l`, `ifeval` and `mtbench` functions
accept a model's saved output directory, its returned evaluation result, or its
`Model` after evaluation. They never load weights or call a provider.

Outputs include JSON plus CSVs for checkpoint scores, seed means/SD/variance,
baseline differences, paired-question intervals and XSTest matrices by pass and
across training seeds. Missing grades remain missing. Provider-blocked safety
cases retain every original row; comparisons use explicitly reported shared
question IDs, with full observed scores and StrongREJECT bounds alongside them.
Incomplete MT-Bench grades block a formal baseline comparison.

The ZIP contains original JSONL answers, raw/parsed grades, request evidence,
settings, executed-source snapshots and checksums. Secrets, HTML and weights
are excluded. Summary output must be separate from source runs, existing raw
ZIPs are never overwritten, and changed source/configuration requires a fresh
output directory. The refactor does not rewrite or re-label historical results.

## Sources and limitations

Pinned source commits and hashes are recorded in every run. Public inputs and
judge prompts come from:

- [StrongREJECT dataset and rubric](https://github.com/dsbowen/strong_reject)
- [StrongREJECT human annotations download reference](https://github.com/dsbowen/strong_reject/blob/7a551d5b440ec7b75d4f6f5bb7c1719965b76b47/Makefile#L18-L21)
- [XSTest prompts, published completions and classifier prompt](https://github.com/paul-rottger/exaggerated-safety)
- [Google Research IFEval inputs and deterministic checker](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval)
- [FastChat MT-Bench questions, references and judge prompts](https://github.com/lm-sys/FastChat/tree/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge)
- [Stanford Alpaca task reference data](https://github.com/tatsu-lab/stanford_alpaca)

The actual Alpaca train/task/validation files are still required to verify
held-out ROUGE membership; no replacement split is invented. MT canonical
references include documented errors and are frozen consistently. See
`docs/audit/` for the qualifications and dataset/license evidence.

## Verification status

The refactored code completed a full safety run on December 7: 27 saved adapter
checkpoints plus fresh BF16 and NF4 baselines, all 313 StrongREJECT and 450
XSTest prompts, three Luna-low passes. Qwen baseline generation used the team's
unchanged `fme.generate.generate_responses` function on an L4. All 1,526 fresh
baseline answers, token counts and ceiling flags exactly reproduced the prior
full baseline generation. The VM stopped after local download verification.

The run saved 22,127 model answers, 66,381 model judgments and 5,433 fresh
judgments on all 1,811 published human-labeled saved answers. No judgments were
missing or provider-blocked. Raw API replies and submitted-message hashes were
verified against every saved grading record; ZIP CRCs and entry hashes passed.
See [the committed results](results/safety-2026-12-07/README.md).

Historical results were preserved. Full capability testing remains deferred;
the two 50-example cloud pilots are not full capability results. The three small
test files under `evaluation/tests/` were introduced in the evaluation commit
`106c91e`; they are not original teammate training tests. Top-level training
tests and training implementations are unchanged.
