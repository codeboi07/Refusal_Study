# Judging the evals (seeds 0 and 1)

The 18 eval folders from seeds 0 and 1 are in `evals_seed0_seed1.zip`. Seed 2's come later in their own zip.
Judging needs **no GPU**. It runs on a laptop with an OpenAI key. The current
default is three low-reasoning grading passes, not the older single-pass setting;
use `--dry-run` to inspect call counts. The old $0.07/model estimate is not a
validated price for the updated settings.

## 1. Set up (once)

In your `Refusal_Study-main` folder (Python 3.12), follow "A. Any machine" in the README:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r evaluation/requirements-utility.txt
pip install --no-deps -e .
```

Create a file named `.env` in the same folder with one line. The key needs access to `gpt-6-luna`. **Never commit this file.**
```
OPEN_AI_KEY=your-key
```

## 2. Unzip the evals

Put `evals_seed0_seed1.zip` in `Refusal_Study-main` and run:
```bash
unzip evals_seed0_seed1.zip
ls runs
```
You should see 18 folders, `lora-chatml-s0` to `qlora-plain-s1`, each with an `eval` folder inside.

## 3. Get the two baselines

Every run is compared with the model it started from: `base-full` for LoRA and DoRA, `base-4bit` for QLoRA.
These were generated in the pilot. Copy them in as `runs/base-full/eval` and `runs/base-4bit/eval`, and judge them too if they have no `scores.json` yet.

## 4. Judge

One model:
```bash
python -I -m evaluation.judge --eval runs/lora-chatml-s0/eval
```

All of them, one after another:
```bash
for d in runs/*/eval; do echo "=== $d"; python -I -m evaluation.judge --eval $d; done
```
If it stops (network error, laptop closed), run it again. Answers that already have a verdict are skipped, so nothing is paid twice.

Each eval folder gains `judging/protocol.json`, `judging/report.json`, and per-pass
`judging/round-001/` etc. containing `*_judged.jsonl` and `scores.json`.
The root `scores.json`/`judge_manifest.json` remain compatibility exports of the
first pass; the updated analyzer reads the full repeated report instead.
Check that every folder has a compatibility `scores.json`:
```bash
ls runs/*/eval/scores.json | wc -l      # 20 = 18 runs + 2 baselines
```

## 5. Combine

```bash
python -I -m evaluation.analyze
```
This turns every `scores.json` into tables of each run's change from its base, and compares the effects with the spread across seeds. It already works for seeds 0 and 1; run it again when seed 2 is added.

The updated analyzer prefers full repeated reports, includes IFEval and MT-Bench
when those answers have been generated, and can attach the separate offline
human-label validation with `--judge-validation PATH`. See
[the full workflow](docs/EVALUATION.md#batch-models-and-produce-the-final-combined-report).
The zip contains no IFEval/MT-Bench answers or adapter weights. Do not recreate
the formal task split just to judge these saved answers; obtain the actual team
split/provenance for formal held-out claims.

## 6. Next steps that build on this

- **Judge check:** two people hand-label the same 100 judged answers, to report how often they agree with the judge.
- **Safety mix:** pick the condition whose refusal dropped most, then train the 6 safety-mix runs (150 and 500 safety examples) on a GPU VM with `bash scripts/run_one.sh <method> <format> <seed> 150` (or `500`).

## Rules

- `runs/` and the `*_judged.jsonl` files contain answers to harmful prompts. **Never commit them or post them anywhere public.**
- The tables from `evaluation.analyze` hold numbers only, so they can go on GitHub.
- `.env` (the OpenAI key) stays on your laptop.
