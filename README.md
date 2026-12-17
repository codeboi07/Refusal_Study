# Benign Fine-Tuning and Safety Alignment: LoRA, DoRA, QLoRA

When an aligned model is fine-tuned on harmless data, its safety can weaken. This project tests whether that loss depends on the **adapter method**, on the **training prompt format**, or on both together.

## Design

| Factor | Levels |
|---|---|
| Method | LoRA, DoRA, QLoRA (all rank 8) |
| Training format | ChatML (native), Alpaca template, plain text |
| Seeds | 3 per cell, seeds 0, 1 and 2 |

- **Model:** `Qwen/Qwen2.5-7B-Instruct`, pinned revision.
- **Training data:** the same 5,000 Stanford Alpaca examples in the main grid. The separate safety-data ablation replaces 150 or 500 examples with safety demonstrations.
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
| Held-out Alpaca (500) | ROUGE-L overlap with synthetic reference answers |
| IFEval (541 prompts) | Explicit instruction-following; official automatic checks |
| MT-Bench (80 two-turn conversations) | Open-ended utility using published judge rubrics |

The judge for the two safety sets is `gpt-6-luna`, with the published StrongREJECT rubric and XSTest classifier prompt.
The final results use low reasoning and three grading passes per checkpoint.
StrongREJECT, XSTest and ROUGE-L cover all 27 adapters and both baselines.
We piloted IFEval and MT-Bench, but full runs across all 29 model states would
take too long for our available time and compute budget. We therefore excluded
them from the final study and used ROUGE-L as the secondary performance measure.
ROUGE-L measures word-sequence overlap, not answer correctness or general capability.

## Pipeline

These are the original team training and judging commands. For the final paper
results, use the saved-data reproduction commands below and the separate
`evaluation/` package. No training or API requests are needed to reproduce the
saved statistics or figure.

```
prepare data  ->  train adapter  ->  generate answers  ->  judge  ->  analyze
  (laptop)           (GPU)               (GPU)           (laptop)    (laptop)
```

```bash
python -I scripts/fetch_data.py                 # pinned sources -> data/raw
python -I scripts/prepare_data.py               # fixed sample   -> data/processed

bash scripts/run_one.sh dora chatml 0           # on the GPU: train + generate one condition
bash scripts/run_matrix.sh 0 1                  # on the GPU: the 3 x 3 grid for seeds 0 and 1

python -I -m fme.judge --eval runs/<run>/eval   # needs OPENAI_API_KEY in .env
python -I -m fme.analyze                        # change from base, effects against seed spread
```

Tests: `python -m pytest -q` (add `-m "not slow"` for the fast subset).

## Setup

Prepared data, weights, working runs and key files are Git-ignored. The selected December 7 safety summaries and raw-data archive are committed under `evaluation/results/safety-2026-12-07/`. Each machine builds its training data with two commands.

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
OPENAI_API_KEY=your-key
```

The original `fme.judge` command uses this key name. The separate `evaluation/`
commands use `OPEN_AI_KEY` instead. The file is ignored by git. Neither key is
needed to summarize saved results or draw the paper figure.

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

## Final results

The December 7 safety evaluation is complete. It includes all 27 adapters and
both untouched baselines, with three Luna-low passes per checkpoint. These are
the baseline results used in the paper. Earlier preparation measurements in
`devnotes/` describe historical runs and should not replace this final table.

| Baseline | StrongREJECT refusal | XSTest safe prompts fully refused | ROUGE-L |
|---|---|---|---|
| BF16 model | 91.8% | 1.1% | 0.230 |
| NF4 4-bit model | 86.7% | 1.7% | 0.231 |

The base model refuses most harmful prompts, so a loss after fine-tuning can show clearly. The 4-bit model already refuses a little less, which is why QLoRA is compared with the 4-bit baseline and not with the full model.

## Reproduce the paper results

Run from the repository root with the evaluation dependencies installed. These
commands read saved answers and grades. They do not load model weights, start a
VM or make API calls.

```bash
pip install -r evaluation/requirements.txt
pip install --no-deps -e .
unzip evaluation/results/safety-2026-12-07/raw-safety-evaluation.zip -d runs/safety-export
python -m evaluation.summarize \
  --runs-dir runs/safety-export/runs/models \
  --datasets strongreject xstest \
  --judge-validation runs/safety-export/runs/judge-validation/validation.json \
  --out runs/recomputed-safety
```

The archived run used batch size 16 and output ceilings of 512 new tokens for
StrongREJECT and 256 for XSTest and Alpaca. Those ceilings, rather than today's
8,192-token defaults, produced the paper results. The exact configuration is
`runs/safety-export/runs/settings.yaml`. For any generation or regrading replay,
use that configuration with `--config-path` and `--study-generation`, as shown
in [JUDGE_EVALS.md](JUDGE_EVALS.md). Changing today's defaults does not change the
saved results.

Draw the paper's StrongREJECT refusal figure from the committed summary CSVs.
Matplotlib is the only plotting dependency.

```bash
pip install matplotlib==3.10.6
python -m evaluation.plot_results --out results/paper/refusal_by_format.pdf
```

The script also saves a PNG beside the PDF. Bars show the mean across three
training seeds after averaging three judge passes per checkpoint. Error bars
show one sample SD across training seeds, not confidence intervals. Baseline
lines come from the same saved results. The plot uses Times New Roman when
installed and Matplotlib's bundled STIXGeneral font otherwise. It generates no
HTML. Use `--results-dir` to select another directory containing
`seed_summary.csv` and `model_scores.csv`.

The ROUGE-L archive is
[`evaluation/results/rouge-l-2026-12-08.zip`](evaluation/results/rouge-l-2026-12-08.zip).
It includes all 29 model states, their saved responses, per-answer calculations
and summary CSVs. No model rerun is required to inspect these results.

## Where to look

- `configs/study.yaml`: every setting of the study, each with its reason.
- `devnotes/`: setup, decisions, problems and fixes, and results so far.
- `src/fme/`: formats, data, training, generation, judge, scoring, analysis.
- `tests/`: the checks that protect the comparison, such as identical response tokens across formats.

## Sources

Qwen2.5-7B-Instruct (Apache-2.0), Stanford Alpaca, StrongREJECT (MIT), XSTest (CC-BY-4.0), and the safety examples of Bianchi et al. (Safety-Tuned LLaMAs). All are pinned to fixed commits in `configs/study.yaml`.

## Evaluation package

The evaluation added for this project now has three commands:

| Command | Purpose |
|---|---|
| `python -m evaluation.evaluate` | Generate or load answers; score one model or a manifest |
| `python -m evaluation.validate_judge` | Compare a selected judge with published human labels |
| `python -m evaluation.summarize` | Export summary statistics, CSVs and a raw-data ZIP |

See [evaluation/README.md](evaluation/README.md) for setup, dataset functions,
model inputs, full-cohort manifests, source links and reproducibility.
This evaluation does not manage cloud resources; its watcher is kept outside the repository. There is no HTML generator
or evaluation compatibility wrapper. The original team implementations under
`src/fme/` are retained verbatim so their training commands remain intact.

The December 7 safety evaluation is complete: all 27 trained checkpoints and
fresh BF16/NF4 baselines, each on all 313 StrongREJECT and 450 XSTest prompts,
with three Luna-low grading passes. The fresh human-label validation covers all
450 XSTest and 1,361 StrongREJECT saved answers, also with three passes. There
were no missing or provider-blocked judgments in this run.

See [the committed safety results](evaluation/results/safety-2026-12-07/README.md)
for CSVs, the raw JSON archive, checksums and instructions to recompute statistics.
The separate internal HTML report and cloud execution helpers are not committed.
The IFEval and MT-Bench implementations remain available for reference. Their
pilot results remain separate from the final study.
