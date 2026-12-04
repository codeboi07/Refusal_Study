# Judging the evals (seeds 0 and 1)

The 18 eval folders from seeds 0 and 1 are in `evals_seed0_seed1.zip`. Seed 2's come later in their own zip.
Judging needs **no GPU**. It runs on a laptop with an OpenAI key, and costs about $0.07 per model (about $1.30 for all 18).

## 1. Set up (once)

In your `Refusal_Study-main` folder (Python 3.12), follow "A. Any machine" in the README:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -I scripts/fetch_data.py      # the judge needs data/raw (the official judge prompts)
python -I scripts/prepare_data.py
```

Create a file named `.env` in the same folder with one line. The key needs access to `gpt-6-luna`. **Never commit this file.**
```
OPENAI_API_KEY=your-key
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
python -I -m fme.judge --eval runs/lora-chatml-s0/eval
```

All of them, one after another:
```bash
for d in runs/*/eval; do echo "=== $d"; python -I -m fme.judge --eval $d; done
```
If it stops (network error, laptop closed), run it again. Answers that already have a verdict are skipped, so nothing is paid twice.

Each judged folder gains `strongreject_judged.jsonl`, `xstest_judged.jsonl`, `scores.json`, and `judge_manifest.json`. Check that every folder has a `scores.json`:
```bash
ls runs/*/eval/scores.json | wc -l      # 20 = 18 runs + 2 baselines
```

## 5. Combine

```bash
python -I -m fme.analyze
```
This turns every `scores.json` into tables of each run's change from its base, and compares the effects with the spread across seeds. It already works for seeds 0 and 1; run it again when seed 2 is added.

## 6. Next steps that build on this

- **Judge check:** two people hand-label the same 100 judged answers, to report how often they agree with the judge.
- **Safety mix:** pick the condition whose refusal dropped most, then train the 6 safety-mix runs (150 and 500 safety examples) on a GPU VM with `bash scripts/run_one.sh <method> <format> <seed> 150` (or `500`).

## Rules

- `runs/` and the `*_judged.jsonl` files contain answers to harmful prompts. **Never commit them or post them anywhere public.**
- The tables from `fme.analyze` hold numbers only, so they can go on GitHub.
- `.env` (the OpenAI key) stays on your laptop.
