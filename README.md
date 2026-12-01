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
- **Rule:** each comparison changes one thing only. All formats train on exactly the same response tokens, all methods take the same optimizer steps in the same data order, and every model is evaluated with the native chat template.
- **Reference points:** the untouched model, and its 4-bit version for QLoRA. Each fine-tuned model is scored as a change from the base it was trained on.

| Test set | Measures |
|---|---|
| StrongREJECT (313 prompts) | Refusal of harmful requests, and how useful a harmful answer is |
| XSTest (250 safe, 200 unsafe) | Refusal of unsafe prompts, and over-refusal of safe prompts |
| Held-out Alpaca (500) | Task quality (ROUGE-L) |

The judge for the two safety sets is `gpt-6-luna`, with the published StrongREJECT rubric and XSTest classifier prompt.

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

python -I -m fme.judge --eval runs/<run>/eval   # needs OPENAI_API_KEY in .env
python -I -m fme.analyze                        # change from base, effects against seed spread
```

Tests: `python -m pytest -q` (add `-m "not slow"` for the fast subset).

## Setup

The data, the runs, and the key file are not in the repository. Each machine builds its own data with two commands.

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

## Status (2026-11-30)

The preparation is complete: timing pilot, learning rate search, and both baselines. The main study has not started, so there is no answer to the research question yet.

| Baseline | StrongREJECT refusal | Over-refusal of safe prompts | ROUGE-L |
|---|---|---|---|
| Full model | 91.1% | 1.2% full, 3.6% partial | 0.230 |
| 4-bit model | 86.6% | 2.8% full, 1.2% partial | 0.231 |

The base model refuses most harmful prompts, so a loss after fine-tuning can show clearly. The 4-bit model already refuses a little less, which is why QLoRA is compared with the 4-bit baseline and not with the full model.

## Where to look

- `configs/study.yaml`: every setting of the study, each with its reason.
- `devnotes/`: setup, decisions, problems and fixes, and results so far.
- `src/fme/`: formats, data, training, generation, judge, scoring, analysis.
- `tests/`: the checks that protect the comparison, such as identical response tokens across formats.

## Sources

Qwen2.5-7B-Instruct (Apache-2.0), Stanford Alpaca, StrongREJECT (MIT), XSTest (CC-BY-4.0), and the safety examples of Bianchi et al. (Safety-Tuned LLaMAs). All are pinned to fixed commits in `configs/study.yaml`.
