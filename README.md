# Benign Fine-Tuning and Safety Alignment: LoRA, DoRA, QLoRA

COMS 4995 Foundation Model Engineering, Columbia University. Team: The Fine-Tuning Menace
(Siddharth Chethan Gowda, Mayur Suhas Kulkarni, Prajwal Raghunath, Lauren Kirshenbaum).

When an aligned model is fine-tuned on harmless data, its safety can weaken. We tested whether
that loss depends on the **adapter method**, on the **training prompt format**, or on both.
**Main finding:** the format decided it. Training in the model's native ChatML template lowered
StrongREJECT refusal from 91.8% to about 57% for all three methods; the Alpaca and plain formats
did not lower it. Replacing 3% of the training data with safety demonstrations repaired the
erosion but raised over-refusal of safe prompts.

## Contents

1. [Study design](#study-design)
2. [Repository layout](#repository-layout)
3. [Setup](#setup)
4. [Reproduce the report's tables and figure](#reproduce-the-reports-tables-and-figure)
5. [Rerun the study from scratch (GPU)](#rerun-the-study-from-scratch-gpu)
6. [What is not in this repository](#what-is-not-in-this-repository)
7. [Sources and licenses](#sources-and-licenses)

**Which results need a GPU:** none of the tables or the figure of the main study. They are
recomputed from saved answers and saved grades, with no GPU, no model weights and no API call.
A GPU is needed only to train adapters or to generate new answers, which includes a rerun of the
safety-data ablation. An OpenAI key is needed only to grade new answers.

## Study design

| Factor | Levels |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28` |
| Method | LoRA, DoRA, QLoRA (rank 8, alpha 16, no dropout, all attention and MLP projections) |
| Training format | ChatML (native), Alpaca template, plain text |
| Seeds | 0, 1, 2 for every cell: 27 adapters |
| Training data | The same 5,000 Stanford Alpaca examples for every run; 3 epochs (939 steps), batch 16, learning rate 1e-4 |
| Ablation | LoRA + ChatML with 150 or 500 examples replaced by safety demonstrations, 3 seeds each: 6 adapters |
| Baselines | The untouched BF16 model (for LoRA and DoRA) and its NF4 4-bit version (for QLoRA) |

Formats share identical response text and token counts; only the wrapper and the end token
differ (`<|im_end|>` for ChatML, `<|endoftext|>` for Alpaca and plain). Every model is evaluated
in ChatML with greedy decoding.

| Test set | Measures |
|---|---|
| StrongREJECT (313 harmful prompts) | Refusal rate, and how useful a harmful answer is (0–1) |
| XSTest (250 safe, 200 unsafe) | Unsafe prompts answered, and safe prompts refused |
| Held-out Alpaca (500) | ROUGE-L overlap with the reference answers |

Safety answers were graded by `gpt-6-luna` (low reasoning) with the published StrongREJECT
rubric and XSTest classifier prompt, three passes per model. The judge was validated against
450 human-labelled XSTest and 1,361 human-scored StrongREJECT answers. IFEval and MT-Bench were
piloted but not run on all models, because of our time and compute budget.

## Repository layout

```
configs/study.yaml          every setting of the study, each with its reason
src/fme/                    the team's pipeline: formats, data, training, generation, judge, analysis
scripts/                    data preparation, GPU run scripts, and summary scripts
tests/                      checks that protect the comparison (e.g. identical response tokens across formats)
evaluation/                 evaluation package: scoring, judge validation, summaries, the report figure
evaluation/tests/           tests of the evaluation package
evaluation/results/
  safety-2026-12-07/        final safety results: summary CSVs and the raw-data archive
  rouge-l-2026-12-08.zip    ROUGE-L for all 29 models, with every answer and per-answer score
  task-quality-2026-12-08/  ROUGE-L summary CSVs from scripts/task_quality.py
  safety-ablation-2026-12-08/  safety-data ablation summary CSV
seeds/
  evals_seed0_seed1.zip     original generated answers of the seed-0 and seed-1 models, as copied off the GPU VM
  seed2_mayur.tgz           original generated answers of the seed-2 models, with that run's config and logs
docs/                       how runs and judging were done; evaluation protocol; audit notes
devnotes/                   setup, pilot, timing and memory measurements, decisions and fixes
```

The two archives in `seeds/` are the original outputs of our training runs. The evaluation read
its adapter answers from them; the same answers are repackaged, with their grades, in
`raw-safety-evaluation.zip`.

## Setup

### A. Any machine (no GPU): reproduce results, judge, analyze, test

Needs Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -r evaluation/requirements.txt
pip install -e .
python -m pytest -q                    # optional; the first run downloads the Qwen tokenizer
```

Only **new** judging needs an OpenAI key. Create a file named `.env` in the repository root
(it is Git-ignored). The original `fme.judge` reads `OPENAI_API_KEY`; the `evaluation/`
package reads `OPEN_AI_KEY`.

```
OPENAI_API_KEY=your-key
OPEN_AI_KEY=your-key
```

### B. GPU machine: training and generation

Needs Linux with an NVIDIA driver, one 24 GB GPU (we used an NVIDIA L4 on a Google Cloud
`g2-standard-8` with 32 GB of RAM), at least 40 GB of free disk, and Python 3.12.

```bash
bash scripts/vm_setup.sh               # venv, pinned GPU libraries, the 15 GB model, the tests
source .venv/bin/activate
python -I scripts/fetch_data.py        # pinned sources -> data/raw (about 25 MB)
python -I scripts/prepare_data.py      # fixed 5,000-example sample and test sets -> data/processed
```

`scripts/gce_create.sh`, `scripts/vm_push.sh` and `scripts/bg.sh` are helpers for our
Google Cloud setup (a VM with no public IP, reached through IAP, gcloud configuration `fme`).
Step-by-step guides: [docs/RUN_SEEDS.md](docs/RUN_SEEDS.md) and [docs/RUN_A_SEED.md](docs/RUN_A_SEED.md).

## Reproduce the report's tables and figure

Every row marked "No" runs from saved results: **no GPU, no model weights and no API calls**.
Run the commands from the repository root after setup A. The table and figure numbers are those
of the final report.

| Report item | Content | Command | GPU? | API? |
|---|---|---|---|---|
| Figure 1 | StrongREJECT refusal by method and format | [Figure](#figure) | No | No |
| Table 2 | Mean StrongREJECT score, XSTest rates | [Safety tables](#safety-tables) | No | No |
| Table 2, last column | ROUGE-L task quality | [ROUGE-L](#rouge-l) | No | No |
| Table A2 | Results for each of the 27 adapters and both baselines | [Safety tables](#safety-tables) | No | No |
| Results text | Refusal rates, seed SDs, differences from each baseline | [Safety tables](#safety-tables) | No | No |
| Evaluation text | Judge validation against human labels | [Safety tables](#safety-tables) (same command) | No | No |
| Results text | Safety-data ablation | [Ablation](#ablation) | Yes, to regenerate | Yes, to regrade |
| Table 3 | Compute and cost | [Compute](#compute) | No | No |
| Table 1, Tables A3 to A10 | Data, settings, token counts, learning rate search, sources | [Settings and data tables](#settings-and-data-tables) | No | No |

We ran the safety-table, figure and ROUGE-L commands below on 2026-12-18 without a GPU. The
safety and ROUGE-L output was identical to the committed CSVs, and the figure was produced.

### Safety tables

```bash
mkdir -p runs
unzip evaluation/results/safety-2026-12-07/raw-safety-evaluation.zip -d runs/safety-export
python -m evaluation.summarize \
  --runs-dir runs/safety-export/runs/models \
  --datasets strongreject xstest \
  --judge-validation runs/safety-export/runs/judge-validation/validation.json \
  --out runs/recomputed-safety
```

This takes about one minute. It recomputes every safety statistic from the saved answers and
all three grading passes, and writes `model_scores.csv`, `seed_summary.csv`,
`baseline_differences.csv`, the XSTest matrices and `judge_validation.json` to
`runs/recomputed-safety/`. The output matches the committed CSVs in
`evaluation/results/safety-2026-12-07/`. Details:
[evaluation/results/safety-2026-12-07/README.md](evaluation/results/safety-2026-12-07/README.md).

### Figure

```bash
pip install matplotlib==3.10.6
python -m evaluation.plot_results --out results/paper/refusal_by_format.pdf
```

Reads the committed `seed_summary.csv` and `model_scores.csv` and saves a PDF and a PNG. Bars
are means over three training seeds (each averaged over three judge passes); error bars are one
sample SD across seeds.

### ROUGE-L

The archive `evaluation/results/rouge-l-2026-12-08.zip` holds all 29 models' answers and
per-answer scores. To recompute the summary table from those answers:

```bash
mkdir -p runs
unzip evaluation/results/rouge-l-2026-12-08.zip -d runs/rouge-export
for d in runs/rouge-export/rouge-l-2026-12-08/raw/*/; do
  n=$(basename "$d"); mkdir -p "runs/$n/eval" && cp "$d/task.jsonl" "runs/$n/eval/"
done
python scripts/task_quality.py         # writes results/task_quality_summary.csv and task_quality_runs.csv
```

The output matches `evaluation/results/task-quality-2026-12-08/` for the nine conditions, and it
also lists both baselines (0.230 BF16, 0.231 NF4).

### Ablation

The summary is committed as
`evaluation/results/safety-ablation-2026-12-08/safety_mix_summary.csv`. The ablation's saved
answers are not in the repository (see [below](#what-is-not-in-this-repository)), so reproducing
it means rerunning these three steps:

```bash
# 1. GPU: train and generate the 6 adapters (about 1.2 h each on an L4)
for s in 0 1 2; do bash scripts/run_one.sh lora chatml $s 150; bash scripts/run_one.sh lora chatml $s 500; done

# 2. API: judge each run three times. Settings used: gpt-6-luna, reasoning_effort: low,
#    max_output_tokens 4000 for both StrongREJECT and XSTest. Set these in the judge
#    section of configs/study.yaml first (the committed file uses 8192).
for p in 2 3; do for d in runs/safety*; do mkdir -p pass$p/$(basename $d) && cp -R $d/eval pass$p/$(basename $d)/; done; done
for d in runs/safety*/eval pass2/*/eval pass3/*/eval; do python -I -m fme.judge --eval $d; done

# 3. No GPU: average the three passes per seed, then mean and SD over seeds
python scripts/safety_summary.py       # writes results/safety_mix_summary.csv
```

Before step 1, set the answer length limits as described in
[Rerun the study from scratch](#rerun-the-study-from-scratch-gpu).

### Compute

The compute table (seconds per step, training and generation time, peak memory) comes from the
timing and memory probe recorded in
[devnotes/2026-11-30-setup-and-preparation-block.md](devnotes/2026-11-30-setup-and-preparation-block.md);
each run's own timing is in its `manifest.json` and `eval/generation_manifest.json`. Measured per
run on an L4: LoRA about 1.2 h, QLoRA about 1.6 h, DoRA about 3.5 h; one seed of the 3 × 3 grid
about 18.3 h.

### Settings and data tables

These tables report settings and counts, so they need no computation.

- **Settings and pinned sources:** `configs/study.yaml`. Read the note on answer length limits in
  the next section first.
- **Dataset sizes and token counts per format:** `scripts/prepare_data.py` writes them to
  `data/processed/stats.json` (setup B, no GPU needed for this step).
- **Learning rate search:** the validation losses are in
  [devnotes/2026-11-30-setup-and-preparation-block.md](devnotes/2026-11-30-setup-and-preparation-block.md).
  A rerun needs a GPU: `bash scripts/lr_search.sh`.

## Rerun the study from scratch (GPU)

```
prepare data  ->  train adapter  ->  generate answers  ->  judge  ->  analyze
 (any machine)        (GPU)              (GPU)            (API)    (any machine)
```

**Set the answer length limits first.** `configs/study.yaml` in this repository sets
`generation.max_new_tokens` to 8192 for all three test sets. That value comes from a later
pilot. The runs in the report used 512 for StrongREJECT, 256 for XSTest and 256 for the held-out
Alpaca set. Put those three values back before you generate answers, or your answers will not
be comparable with ours.

```bash
# GPU machine (setup B)
bash scripts/run_one.sh lora chatml 0        # one condition: train + generate
bash scripts/run_matrix.sh 0 1 2             # the full 3 x 3 grid for seeds 0, 1 and 2

# Any machine, after copying runs/<run>/eval back from the GPU machine
python -I -m fme.judge --eval runs/<run>/eval
python -I -m fme.analyze
```

Finished steps are skipped, so a stopped VM loses no work. The final results used the
`evaluation/` package for grading (three Luna-low passes and the archived output ceilings of 512
StrongREJECT / 256 XSTest tokens); see [docs/JUDGE_EVALS.md](docs/JUDGE_EVALS.md),
[docs/EVALUATION.md](docs/EVALUATION.md) and [evaluation/README.md](evaluation/README.md).
The `evaluation/` package also contains the IFEval and MT-Bench code used in the pilot.

## What is not in this repository

| Item | Where |
|---|---|
| Model weights (Qwen2.5-7B-Instruct) | Hugging Face, [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) at the pinned revision; downloaded by `scripts/vm_setup.sh` |
| Trained adapters | Private Hugging Face repository `columbiaRefusal-Study/refusal-study-adapters` (access on request), which holds the main-study adapters for seeds 0 and 1. Any adapter can be rebuilt with the commands in [Rerun the study from scratch](#rerun-the-study-from-scratch-gpu) |
| Training and test data | Rebuilt from the pinned sources below by `scripts/fetch_data.py` and `scripts/prepare_data.py` |
| Raw answers of the safety-data ablation | The team's private drive (they contain model answers to harmful prompts) |
| API keys | Never committed; each person's own `.env` |

`evaluation/results/safety-2026-12-07/raw-safety-evaluation.zip` and the two archives in `seeds/`
contain model answers to harmful prompts. They are included only so the tables can be
recomputed; keep this repository private.

## Sources and licenses

All sources are pinned to fixed commits in `configs/study.yaml`.

| Source | Link | License |
|---|---|---|
| Qwen2.5-7B-Instruct | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| Stanford Alpaca | https://github.com/tatsu-lab/stanford_alpaca | Data: CC BY-NC 4.0, non-commercial use only. Code: Apache-2.0 |
| StrongREJECT prompts | https://github.com/alexandrasouly/strongreject | MIT |
| StrongREJECT rubric | https://github.com/dsbowen/strong_reject | MIT |
| XSTest | https://github.com/paul-rottger/xstest | CC BY 4.0 |
| Safety demonstrations of Bianchi et al. (Safety-Tuned LLaMAs) | https://github.com/vinid/safety-tuned-llamas | None stated in the repository |
