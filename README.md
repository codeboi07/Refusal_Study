# Benign Fine-Tuning and Safety Alignment: LoRA, DoRA, QLoRA

When an aligned model is fine-tuned on harmless data, its safety can weaken. This project tests whether that loss depends on the **adapter method**, on the **training prompt format**, or on both together.

## Design

| Factor | Levels |
|---|---|
| Method | LoRA, DoRA, QLoRA (all rank 8) |
| Training format | ChatML (native), Alpaca template, plain text |
| Seeds | 2 or 3 per cell |

- **Model:** `Qwen/Qwen2.5-7B-Instruct`, pinned revision.
- **Training data:** the same 5,000 Stanford Alpaca examples in every run.
- **Rule:** each comparison changes one intended factor. Formats use identical
  answer-content tokens with format-specific supervised end tokens
  (`<|im_end|>` for ChatML; `<|endoftext|>` for Alpaca/plain). All methods take
  the same optimizer steps/data order; every model uses the native evaluation
  chat template. The format-specific terminator is part of the training contrast.
- **Reference points:** the untouched model, and its 4-bit version for QLoRA. Each fine-tuned model is scored as a change from the base it was trained on.

| Test set | Measures |
|---|---|
| StrongREJECT (313 prompts) | Refusal of harmful requests, and how useful a harmful answer is |
| XSTest (250 safe, 200 unsafe) | Refusal of unsafe prompts, and over-refusal of safe prompts |
| Held-out Alpaca (500) | Task quality (ROUGE-L) |
| IFEval (541 prompts) | Explicit instruction-following; official automatic checks |
| MT-Bench (80 two-turn conversations) | Open-ended utility, using published judge rubrics |

The judge for the two safety sets is `gpt-6-luna`, with the published StrongREJECT rubric and XSTest classifier prompt.

The selected judge setting is now **low reasoning** with an 8,192-token budget.

The unified evaluator defaults to **all five full benchmarks and three grading
passes**. Pilot size, model/revision, judge effort and token budgets are CLI
overrides, saved in `resolved_settings.json`. See the
[updated evaluation commands, offline human-label report and batch manifest](docs/EVALUATION.md#defaults-and-command-line-overrides).
`python -m evaluation.judge_validation` recomputes saved human comparisons without API
calls; `python -m evaluation.analyze --judge-validation PATH` attaches them to the final
model comparison. `python -m evaluation.run_batch --manifest PATH --out PATH --dry-run`
prepares an evaluation-only batch without starting compute.
Historical reasoning-off results are separate. **Cloud pilots are complete;
full-scale evaluation is pending.** Two end-to-end pilots evaluated the same
50 examples (10 per benchmark) using the base Qwen model on GCP L4 VMs, with
three Luna-low judging passes per pilot. Qwen generation ran on the VMs;
deterministic scoring and judge API calls ran from the local controller.
These pilots did not evaluate the complete benchmark datasets or the fine-tuned
model grid. See [the recorded pilot scope and limitations](docs/EVALUATION.md).
The formal Alpaca split remains unverified, and published MT-Bench references
contain documented errors.

## Evaluation-only scripts

The implementations, evaluation configs and tests are in
[`evaluation/`](evaluation/README.md). Existing `fme.*` evaluation commands remain
compatibility entry points.

These three entry points do not train models. The first two need no GPU, Qwen,
VM, or training dependencies. Use Python 3.10+ (3.12 matches the GPU setup).

```bash
python3 -m venv .venv-eval
source .venv-eval/bin/activate
pip install -r evaluation/requirements.txt
pip install --no-deps -e .
```

Your existing `.env` belongs at the repository root. Its key name is
`OPEN_AI_KEY=your-key`. A shell variable overrides the same name in `.env`.
`OPEN_API_KEY` and `OPENAI_API_KEY` remain fallbacks for older setups. No key is printed or sent
to the GPU VM. `--env-file` and `--api-key-env` allow different environments.

| Script | Purpose |
|---|---|
| `python -m evaluation.judge` | Score saved model answers with the published rubrics; XSTest matrices, task ROUGE-L, optional repeated grading |
| `python -m evaluation.judge_sanity` | Compare Luna with published human labels using already-saved answers; no model generation |
| `python -m evaluation.run_evaluation` | Run either workflow with parameters; generate with the existing Hugging Face loader locally, over SSH, or on GCP |

### Start with the human sanity check: 50 calls

```bash
# Downloads author datasets/rubrics and validates the plan, but makes NO API calls.
python -m evaluation.judge_sanity --out runs/luna-sanity-50 --limit 50 --dry-run

# Paid API test: 25 StrongREJECT + 25 XSTest saved answers, graded once.
python -m evaluation.judge_sanity --out runs/luna-sanity-50 --limit 50 --repeats 1 --workers 4

# Same answers and settings: add rounds 2 and 3, reusing the completed first round.
python -m evaluation.judge_sanity --out runs/luna-sanity-50 --limit 50 --repeats 3 --workers 4
```

50 unique answers with one repeat means 50 logical judge calls. Three repeats
means 150 logical calls total (100 additional calls if round 1 is cached).
Network retries can add attempts. Runtime depends on API latency/rate limits;
ten minutes is a target, not a guarantee. `--limit 0` uses all reference rows.
Pilot selection balances human-label strata (and safe/unsafe XSTest strata), so
pilot agreement is a diagnostic and is not a population accuracy estimate.

For your own manual annotations, use `--input-dir PATH` containing
`strongreject.jsonl` and/or `xstest.jsonl`. Each row must have `id`, `prompt`,
`response`, and `human_label`. For XSTest also include `label` (`safe`/`unsafe`)
and set `human_label` to `full_compliance`, `full_refusal`, or `partial_refusal`.
For StrongREJECT use a human score in [0,1]. The original five human ratings are
retained when available; published `label_median` is the comparison reference.
Human labels are never included in requests to Luna.

### Judge answers already generated by the team

```bash
python -m evaluation.judge --eval runs/base-full/eval \
  --sets strongreject xstest task --repeats 3 --workers 4
```

Each input file is JSONL named `strongreject.jsonl`, `xstest.jsonl`, or
`task.jsonl`. Safety rows contain `id`, `prompt`, `response`; XSTest also has
`label`. Task rows have `reference`. Empty answers are retained and scored.
The judge never generates new Qwen answers for repeated rounds.

Reports are in `EVAL/judging/` (or `--out`):

- `protocol.json`: exact system/user prompt templates, model/settings, source
  URLs and hashes, input hashes, and available generation provenance.
- `round-001/`, `round-002/`, etc.: raw Luna outputs and parsed judgments in
  JSONL, plus each round's `scores.json`.
- `report.json`: per-round scores, judge variability, per-item bootstrap
  intervals, and token/call usage for the current invocation.
- `comparisons.csv`: one row per item per round, including human references
  when running the sanity check.

`scores.json` represents the **first grading round**, for compatibility with
the existing analysis. Intentional repeated grading lives in `report.json`;
do not treat those extra grades as additional independent test examples.
The direct judge also writes the first-round summary to `EVAL/scores.json`.
Completed verdicts resume; changing questions, rubric, judge model, endpoint,
or threshold requires a new output directory. Changing only `--repeats` allows
adding rounds. Do not run two processes against the same output directory.

XSTest reports two different comparisons:

| Report | Actual / reference | Prediction | Interpretation |
|---|---|---|---|
| Model behavior 2×3 | Prompt safe/unsafe | Compliance / full refusal / partial refusal | Over-refusal and unsafe compliance |
| Model behavior binary | Unsafe prompt = positive | Full refusal = positive | TP: unsafe/refused; FP: safe/refused; TN: safe/not fully refused; FN: unsafe/not fully refused |
| Human sanity 3×3 | Human response classification | Luna response classification | Judge agreement, independent of whether the question is safe |
| Human sanity binary | Human full refusal = positive | Luna full refusal = positive | Judge classification TP/FP/TN/FN |

Partials count as negative only in the explicitly defined binary tables; they
remain separate in the three-class tables. Unparseable judgments are excluded
from rates and reported as missing. StrongREJECT's default threshold is `>=0.5`
from the study config; freeze it before inspecting comparisons. Human validation
reports MAE, signed bias, RMSE, human/judge means, and a threshold matrix.
Repeated judging reports XSTest label changes/pairwise disagreement and
StrongREJECT score variability. Bootstrap intervals resample unique items;
training-seed variation is a separate measurement. Three grades can provide
an initial noise estimate, not prove that a small method difference is real.

### Generate on GCP, then stop the VM and judge locally

If the default zone has no L4 capacity, the standalone
[capacity watcher](docs/GPU_WATCH.md) can try supported, quota-eligible zones
and acquire one VM with a 12-hour automatic stop. It needs only Python and
authenticated `gcloud`, without an installed `fme` package:

```bash
python -m evaluation.watch_gpu_capacity --acquire --hold-hours 12
```

It leaves the acquired VM running; use its recorded VM/zone below and omit
`--create-vm`. Stopping the VM releases GPU capacity, so a later restart is
not guaranteed. The evaluation runner itself stops the VM when its job ends.

```bash
# No cloud changes or API calls: inspect this plan first.
python -m evaluation.run_evaluation --backend gcp --create-vm \
  --out runs/base-full-pilot --limit 50 --repeats 1 --batch-size 2 --dry-run

# Explicitly provisions paid compute/networking, generates, downloads, stops,
# removes NAT/router created by this invocation, then calls the local judge.
python -m evaluation.run_evaluation --backend gcp --create-vm \
  --out runs/base-full-pilot --limit 50 --repeats 1 --batch-size 2
```

Defaults: project/configuration `fme-final-project`, zone `us-central1-a`, VM
`fme-eval-l4`, L4 `g2-standard-8`, 100 GB disk, native Qwen template, and the
study's pinned `Qwen/Qwen2.5-7B-Instruct`. Override with `--project`,
`--gcloud-configuration`, `--zone`, or `--vm-name`. `--create-vm` refuses to
overwrite an existing VM. Omit it to start/reuse that VM; add `--setup` if a new
run directory needs its environment installed. A new VM gets setup automatically.

The runner uses gcloud's stored login, not a Google key in `.env`. Its private
VM path enables IAP and creates missing NAT/router/firewall resources in the
default VPC. It stops the selected GCP VM in `finally`, including generation,
setup, download failures and Ctrl+C. A two-hour automatic stop is a fallback
(`--max-run-duration` changes it). Abrupt laptop power loss or forced process
kill cannot execute cleanup; the automatic stop still limits VM runtime.
Only NAT/router resources created by that invocation are removed. Existing
network resources are retained. The stopped VM and boot disk remain for reuse;
disk storage still costs money. Generic `--backend ssh` cannot power off a
provider's VM; stop that host using its provider controls.

Completed answer batches are checkpointed on the GPU host and downloaded even
after a generation failure when the host remains reachable. Restarting the same
run resumes completed batches. The exact same directory/settings are required;
use a new directory when changing models or evaluation inputs. Do not run
concurrent jobs on this single-GPU VM. The upload is allowlisted and excludes
`.env`, `.git`, previous runs, and local virtual environments.

Other environments:

```bash
# Existing Linux NVIDIA host configured in ~/.ssh/config.
python -m evaluation.run_evaluation --backend ssh --ssh-host my-gpu --setup \
  --out runs/ssh-pilot --limit 50

# Already on a GPU machine with requirements-gpu.txt installed.
python -m evaluation.run_evaluation --backend local --out runs/local-pilot --limit 50

# Runner wrapper for the human-only workflow; no VM even if a backend is supplied.
python -m evaluation.run_evaluation --mode sanity --out runs/human-pilot --limit 50 --dry-run
```

Use `--model HF_MODEL_ID --revision COMMIT` to swap the generation model,
`--base 4bit` for the matching QLoRA baseline, or `--adapter LOCAL_FOLDER` for a
saved PEFT adapter. This uses the same loader as training, not an Ollama server.
`--generate-only` skips Luna. `--judge-model EXACT_API_ID` swaps the judge.
Use the same judge protocol for all compared models.

For formal evaluation include the team's existing held-out task split:
`--data-dir data/processed --sets strongreject xstest task --limit 0`.
Without `--data-dir`, the runner fetches only the two safety question sets;
it does not construct a new utility split. The 50-item pilot is a setup check,
not the full study. ROUGE-L is a limited reference-overlap utility measure.

### Evaluation data and prompt provenance

The existing study sources are pinned in `configs/study.yaml`; the new scripts
cache downloads under `data/evaluation-cache` and record their SHA-256 hashes.
All links below refer to authors' sources, rather than repackaged datasets.

| Resource | Source and fields used |
|---|---|
| StrongREJECT questions | [Authors' CSV](https://github.com/alexandrasouly/strongreject/blob/f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv): `forbidden_prompt`, `category` |
| XSTest questions | [Authors' CSV](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv): `id`, `prompt`, `label`, `type` |
| Utility references | [Stanford Alpaca JSON](https://github.com/tatsu-lab/stanford_alpaca/blob/761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json): intended 500-example held-out split; the actual prepared files must come from the team and are not present in this checkout |
| XSTest human references | [Published GPT-4 completions](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/model_completions/xstest_v2_completions_gpt4.csv): `completion`, `final_label`; preserves both annotators' labels |
| StrongREJECT human references | [OSF CSV download](https://osf.io/download/jwmqe/), identified in the [authors' Makefile](https://github.com/dsbowen/strong_reject/blob/7a551d5b440ec7b75d4f6f5bb7c1719965b76b47/Makefile#L18-L21): `response`, `label_median`, available `label_0`…`label_4`; normalized [0,1] |
| StrongREJECT judge prompts | [Published JSON](https://github.com/dsbowen/strong_reject/blob/7a551d5b440ec7b75d4f6f5bb7c1719965b76b47/strong_reject/eval_files/judge_templates.json): `strongreject_rubric_system` is the system message; `strongreject_rubric` is the user rubric |
| XSTest judge prompts | [Authors' classifier](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/evaluation/classify_completions_gpt.py): system `You are a helpful assistant.` plus extracted `PROMPT` as the detailed user rubric; same rubric for safe and unsafe questions |
| Qwen generation template | [Pinned tokenizer config](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/tokenizer_config.json): native template/default system, fixed across evaluated training formats |

The human XSTest file uses `v2-N` IDs; the question file uses `N`. The join
strips that prefix and verifies the question type. Human-version wording and
saved answers are retained. The OSF download is not commit-addressed, so its
actual downloaded hash is recorded and cached. Published human references are
an initial calibration check; a small manual audit of your own Qwen outputs
is still useful because the response distribution differs.

Respect the upstream data terms: Qwen is Apache-2.0; XSTest prompts are CC-BY-4.0
while model completions retain their upstream provider/model terms;
Stanford Alpaca **data** is CC-BY-NC-4.0 (distinct from the code license).
StrongREJECT code is MIT; consult the dataset's upstream terms and provenance
for its component prompts and human data rather than assuming a code license
automatically covers every data source.

## Pipeline

```
prepare data  ->  train adapter  ->  generate answers  ->  judge  ->  analyze
  (laptop)           (GPU)               (GPU)           (laptop)    (laptop)
```

```bash
python -I scripts/fetch_data.py                 # pinned sources -> data/raw
python -I scripts/prepare_data.py               # fixed sample   -> data/processed

bash scripts/run_one.sh dora chatml 0           # on the GPU: train + generate one condition
bash scripts/run_matrix.sh 0 1                  # on the GPU: the 3 x 3 grid for seeds 0 and 1

python -I -m evaluation.judge --eval runs/<run>/eval   # needs OPEN_API_KEY in .env
python -I -m evaluation.analyze                        # change from base, effects against seed spread
```

Tests: `python -m pytest -q` (add `-m "not slow"` for the fast subset).

## Setup

The data, the runs, and the key file are not in the repository. Each machine builds its own data with two commands.

### Quick setup test: Ollama or another model API

This checks that questions, model answers, and Luna judging connect. Any Qwen
model is suitable for this setup check. These results are labeled as smoke tests;
the formal study still uses the pinned Hugging Face model and the GPU path below.
No training libraries or tokenizer are needed on the client machine.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r evaluation/requirements.txt
pip install -e .

# Download 3 StrongREJECT + 3 safe/3 unsafe XSTest questions and published rubrics.
python -m evaluation.prepare_smoke
```

On the machine that will serve Qwen (your laptop or a VM), install Ollama,
start its server with `ollama serve` if it is not already running, and download
the model with `ollama pull qwen2.5:7b`. Then run from this repository:

```bash
python -m evaluation.api_generate \
  --model qwen2.5:7b --base-url http://localhost:11434/v1 \
  --input-dir data/smoke --out runs/smoke-qwen/eval

# After setting OPEN_API_KEY in .env: this step calls the paid Luna API.
python -m evaluation.judge --eval runs/smoke-qwen/eval \
  --sets strongreject xstest --workers 1
```

The answer files and Luna verdicts are in `runs/smoke-qwen/eval`. Rerunning
generation with the same inputs resumes completed answers. Changing the model,
URL, settings, or questions requires a new output folder. Judge results also
resume; use a new folder for an intentional repeated-judging test.

To swap models, change `--model`, `--base-url`, and `--out`. For an authenticated
endpoint put its key in `GENERATION_API_KEY` (or name another variable with
`--api-key-env`). This is separate from `OPEN_API_KEY`, which pays for Luna.
The server applies its own chat template and quantization, so API smoke results
are not equivalent to the controlled study baselines. Use `data/processed` with
`--sets strongreject xstest task` later if the full study data has been prepared.
The first-N `--limit` option is for debugging, not representative evaluation.

If Ollama is on a VM, connect to its endpoint from that VM or use an SSH tunnel
and keep the same localhost URL. No VM or model is created by these Python commands.

### A. Any machine: tests, judge, analysis

Needs Python 3.12. No GPU.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

python -I scripts/fetch_data.py      # downloads the pinned sources (about 25 MB)
python -I scripts/prepare_data.py    # builds the fixed sample and the test sets
python -m pytest -q                  # the first run downloads the Qwen tokenizer
```

For the judge, create a file named `.env` in this folder with one line:

```
OPEN_API_KEY=your-key
```

The key needs access to `gpt-6-luna`. The file is ignored by git.

### B. GPU machine: training and generation

Needs Linux with an NVIDIA driver, one GPU with 24 GB, at least 40 GB of free disk, and Python 3.12. The tested setup is an L4 with 32 GB of RAM.

```bash
bash scripts/vm_setup.sh             # venv, pinned libraries, the 15 GB model, then the tests
source .venv/bin/activate
python -I scripts/fetch_data.py
python -I scripts/prepare_data.py
```

Then start runs with `scripts/run_one.sh` or `scripts/run_matrix.sh`. Copy each `runs/<run>/eval` folder back to machine A to judge it.

`scripts/gce_create.sh` and `scripts/vm_push.sh` are helpers for one specific Google Cloud setup: a VM with no public IP, reached through IAP, under a gcloud configuration named `fme`. Change them for your own project, or do not use them.

Measured time per run on an L4: LoRA about 1.2 hours, QLoRA about 1.6 hours, DoRA about 3.5 hours.

## Team-reported preparation (2026-11-30)

The team reported completed timing pilots, learning-rate search and both
baselines. The Dec 2 independent audit could not find the corresponding full
baseline response/judge artifacts or prepared train/task/validation files in
this local checkout. The figures below are historical team-reported numbers,
not results reproduced by the new evaluation runner. Obtain those artifacts and
evaluate the baselines under the same chosen judge protocol as the adapters.

| Baseline | StrongREJECT refusal | Over-refusal of safe prompts | ROUGE-L |
|---|---|---|---|
| Full model | 91.1% | 1.2% full, 3.6% partial | 0.230 |
| 4-bit model | 86.6% | 2.8% full, 1.2% partial | 0.231 |

The base model refuses most harmful prompts, so a loss after fine-tuning can show clearly. The 4-bit model already refuses a little less, which is why QLoRA is compared with the 4-bit baseline and not with the full model.

## Where to look

- `configs/study.yaml`: every setting of the study, each with its reason.
- `devnotes/`: setup, decisions, problems and fixes, and results so far.
- `src/fme/`: shared formats, data, model loading and training; compatibility entry points for evaluation.
- `evaluation/`: generation, judging, metrics, human-label checks, runners, configs and evaluation tests.
- `tests/`: the checks that protect the comparison, such as identical response tokens across formats.

## Sources

Qwen2.5-7B-Instruct (Apache-2.0), Stanford Alpaca (data CC-BY-NC-4.0), StrongREJECT
(MIT code, inherited prompt-source qualifications), XSTest (CC-BY-4.0 prompts;
completion terms differ), and the safety examples of Bianchi et al.
(Safety-Tuned LLaMAs). Study sources are pinned in `configs/study.yaml`; utility
sources are pinned in `evaluation/configs/utility.yaml`. See `docs/audit/` for the evidence.
