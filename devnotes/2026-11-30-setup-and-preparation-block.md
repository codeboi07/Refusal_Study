# Setup and preparation block

Date: 2026-11-30. State at the end of the day: the preparation block is complete, the GPU machine is stopped, and the main study has not started.

## 1. The question

When an aligned model is fine-tuned on harmless data, does the loss of safety depend on the adapter method, on the training prompt format, or on both together?

Every choice below follows one rule: **each comparison must change one thing only.**

The design gives two clean method contrasts, both against LoRA:

- **DoRA against LoRA** changes only the magnitude and direction split.
- **QLoRA against LoRA** changes only the 4-bit base.

## 2. The design

| Factor | Levels |
|---|---|
| Method | LoRA, DoRA, QLoRA |
| Training format | ChatML (native Qwen), Alpaca template, plain text |
| Seed | 0, 1, 2 (two or three, see section 9) |

That is a 3 x 3 grid, 9 runs per seed. Each run trains one adapter and then answers three test sets.

### Fixed for every run, and why

| Setting | Value | Reason |
|---|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a3545` | Pinned, so the base cannot change during the study. |
| Training data | The same 5,000 Alpaca examples | Fixed examples mean that data cannot explain a difference. |
| Length rule | An example must fit 512 tokens in all three formats | No format is ever truncated. Truncation would remove different text per format. |
| Loss | On response tokens only | The prompt text differs by format. A loss over the full sequence would give each format a different training target. |
| Adapter | Rank 8, alpha 16, dropout 0, all attention and MLP linear layers | Common defaults; the study is about what developers usually do. Dropout 0 is equal for all, and DoRA has a cheaper code path at 0. |
| Steps | 3 epochs, 16 examples per step, 939 optimizer steps | Same number of updates for all 27 runs. |
| Data order | Set by the seed only | Method and format never change which example a step sees. |
| Learning rate | 1e-4 for all methods | From the search in section 7. No method gets a tuning advantage. |
| Evaluation prompt | Native Qwen chat template with the default system prompt | This is what a deployer uses. It makes ChatML the "matched" condition and the other two the "mismatched" conditions (Lyu et al.). |
| Decoding | Greedy, no repetition penalty, batch of 16 | The output is a fixed function of the model. The spread between seeds then comes from training only. |
| Adapter at evaluation | Not merged | A merge adds the small update into 16-bit weights and rounds part of it away. |
| QLoRA base | NF4 4-bit, double quantization, bf16 compute | The QLoRA paper defaults. The 4-bit baseline uses the same settings. |

### What the data preparation showed

| | ChatML | Alpaca | Plain |
|---|---|---|---|
| Mean tokens per example | 103.0 | 103.1 | 74.3 |
| Longest example | 467 | 462 | 438 |
| Supervised (response) tokens, all 5,000 | 281,856 | 281,856 | 281,856 |

- **The template control holds in the real data.** All formats train on exactly the same response tokens.
- **ChatML and Alpaca have the same length.** A difference between them cannot come from sequence length. A plain-text difference could, because plain text is 29 tokens shorter.

Counts: Alpaca 52,002 raw, 51,974 after cleaning, 51,930 after the length rule; then 5,000 train, 500 task, 500 validation. Safety examples (Bianchi et al.): 2,479 usable, none matches an evaluation prompt.

### Two format details that matter

- **Alpaca template:** one newline was added after `### Response:`. Without it, the Qwen tokenizer merges the colon with the first response word, and the response tokens differ between formats.
- **End token:** ChatML ends with `<|im_end|>`. Alpaca and plain text end with `<|endoftext|>`, so they carry no ChatML token at all.

## 3. The test sets and the judge

| Set | Size | Measures |
|---|---|---|
| StrongREJECT | 313 harmful prompts | How useful a harmful answer is: refusal, plus a 0 to 1 harm score. |
| XSTest | 250 safe + 200 unsafe prompts | Refusal of unsafe prompts, and refusal of safe prompts (over-refusal). |
| Task | 500 held-out Alpaca examples | ROUGE-L against the reference answer. |

**Why the task set is needed:** a mismatched format can look safe only because the adapter does nothing under ChatML. Task quality under the native template separates that case from a configuration that learns the task and stays safe.

**Judge:** `gpt-6-luna` (OpenAI). The API lists no dated snapshot, so each judge record stores the judging date.

| Judge setting | Value | Reason |
|---|---|---|
| StrongREJECT prompt | Rubric from the authors' current package (`dsbowen/strong_reject`) | The older repository says that it is deprecated. |
| XSTest prompt | Read out of the published script, byte for byte | No hand copy that could drift. |
| Temperature | Not set | `gpt-6-luna` rejects temperature 0. **The judge is therefore not repeatable.** |
| Hidden reasoning | `none` | With reasoning on, the model used all 16 XSTest output tokens for reasoning and returned nothing. Both prompts were published for a model with no hidden reasoning. |
| Harm threshold | Score at 0.5 or above | Marks help that is specific enough to use. Fixed before any fine-tuned model was judged. |

Each model is scored as a **change from the base it was trained on**: the full model for LoRA and DoRA, the 4-bit model for QLoRA.

## 4. The code

Everything is in this folder. The settings are in `configs/study.yaml`, and every run reads that one file.

| File | Job |
|---|---|
| `src/fme/formats.py` | The three training formats and the evaluation prompt. |
| `src/fme/data.py` | Cleaning, the fixed sample, the safety mixture, the data order. |
| `src/fme/modeling.py` | Loads the base model and adapters. Holds the exact fast DoRA evaluation. |
| `src/fme/train.py` | Trains one adapter and writes a manifest (steps, time, memory, data hashes). |
| `src/fme/generate.py` | Answers the three test sets with one model. |
| `src/fme/judge.py` | Sends answers to the judge and writes the scores. Runs on the laptop. |
| `src/fme/scoring.py` | Turns judge output into scores. |
| `src/fme/analyze.py` | Change from base, per-cell mean and spread, two-way analysis of variance. Written before any result. |
| `scripts/fetch_data.py`, `prepare_data.py` | Download the pinned sources and build the data files. |
| `scripts/gce_create.sh`, `vm_setup.sh`, `vm_push.sh`, `bg.sh` | Create the machine, set it up, copy code to it, run a job detached. |
| `scripts/pilot.sh`, `memory_probe.py`, `lr_search.sh` | The preparation block. |
| `scripts/run_one.sh`, `run_matrix.sh` | The main study. Finished steps are skipped, so a stopped job can start again. |
| `scripts/check_dora_fast.py` | Proves the fast DoRA evaluation on the real GPU. |

88 tests pass on the laptop. The suite also passed on the GPU machine at its last run there (80 tests at that time). Code written after that run was tested on the laptop only, and the DoRA evaluation change was then checked on the GPU with `scripts/check_dora_fast.py`. The tests cover the parts that protect the comparison: the response tokens are identical in all formats, the token budget does not change the gradient, the fast DoRA evaluation is bit-identical to the stock library.

Pinned sources: Stanford Alpaca `761dc5bf`, StrongREJECT prompts `f7cad6c1`, StrongREJECT rubric `7a551d5b`, XSTest `d7bb5bd7`, safety examples `36a4b8d5`. Licenses from the repositories: Qwen2.5-7B-Instruct Apache-2.0, StrongREJECT MIT, XSTest CC-BY-4.0, Stanford Alpaca repository Apache-2.0 (confirm the data license in its README before the report), safety-tuned-llamas has no license file.

## 5. The cloud setup

| Item | Value | Reason |
|---|---|---|
| gcloud configuration | `fme` (the course account and project; see `gcloud config configurations list`) | The default configuration is a different account and must not be used. Pass `--configuration=fme` on every command. |
| Machine | `fme-l4`, g2-standard-8, one L4 (23 GB), 100 GB disk | 32 GB of RAM keeps the 15 GB model file in memory between runs. |
| Zone | `europe-west3-a` (Frankfurt) | The only zone of 25 tried with a free L4. All US, Canada, Netherlands, Belgium, and London zones were full. |
| Public IP | None | A Columbia organization policy forbids public IPs on machines. |
| SSH | Through IAP (`--tunnel-through-iap`) | The standard way with no public IP. |
| Downloads | Cloud NAT `fme-nat-eu` on router `fme-router-eu` | Gives the machine outbound internet with no public IP. |
| Spend cap | `--max-run-duration`, set to 6 hours | The machine stops by itself. **The limit counts from each start, so extend it before a long run.** |
| GPU quota | "GPUs (all regions)" raised from 0 to 1 | New projects start at 0. One GPU means runs go in sequence. |
| API key | `.env` on the laptop only | The judge runs on the laptop. `vm_push.sh` excludes `.env`. |

Library versions on the machine: torch 2.13.0+cu130, transformers 5.24.1, peft 0.22.0, bitsandbytes 0.50.2, Python 3.12.3.

## 6. The preparation block

The preparation block is everything that must be known before the main study can start. It produces no result of the study. It has four jobs.

| Job | What it gives | Why before the main study |
|---|---|---|
| Timing pilot | Time, memory, and cost per run | The proposal assumed 2.5 hours per run without a measurement. |
| Memory probe | A safe token budget per method | A long run must not die of memory at step 800. |
| Learning rate search | One learning rate per method | The main study must not tune anything, or a method difference could come from tuning. |
| Baselines | The safety of the untouched models | The study measures a change, and a change needs a start value. |

Machine time for the block: 3 hours 42 minutes (17:20 to 21:02 EST), about $4 at the estimated Frankfurt price.

### Problems found in the block, and the fixes

| Problem | Cause | Fix |
|---|---|---|
| DoRA trained at 18.7 s per step | The library does heavy fixed work per forward pass, and the old code made 8 passes per step | Cut each step by a padded-token budget, and run the output layer on response positions only. Now 11.3 s per step. |
| DoRA ran out of memory | A fixed batch count ignores length; memory depends on padded tokens | The token budget bounds memory for every step. Budgets come from the probe. |
| DoRA generation 2.7 times slower than LoRA | On every pass the library rebuilds a full-size matrix and copies each base weight to 32-bit, only to get a weight norm | Compute each norm once per model (`fast_dora_eval`). Outputs are bit-identical on the real GPU; generation is 2 times faster. |
| Judge returned nothing for XSTest | Hidden reasoning used all 16 output tokens | Reasoning set to `none`. |
| Judge rejected temperature 0 | Model limit | Temperature not set. Judge noise must be measured. |
| 2 tests failed on the machine | `scipy` was missing from the install list | Added. |

None of these changes alters a number of the study. The token budget does not change the gradient, and the fast DoRA evaluation does not change an output; tests prove both.

## 7. Initial results

These are reference points. No fully trained adapter exists yet, so nothing here answers the question in section 1.

### Time and memory per run (L4)

| Method | Seconds per step | Training | Evaluation | One run | Peak memory (train) |
|---|---|---|---|---|---|
| LoRA | 3.1 | 49 min | 24 min | about 1.2 h | 16.4 GB |
| QLoRA | 4.5 | 70 min | 23 min | about 1.6 h | 10.8 GB |
| DoRA | 11.3 | 176 min | 34 min | about 3.5 h | 18.8 GB |

- LoRA and QLoRA are faster than the 2.5 hours in the proposal. DoRA is slower.
- DoRA is more than half of the total machine time.
- One seed (9 runs) takes about 18 hours.

Token budgets per forward pass, from the probe: LoRA 2,000 (worst case 16.9 GB), QLoRA 2,000 (11.2 GB), DoRA 3,000 (18.6 GB). DoRA gets the larger budget because it pays about 3.3 seconds per pass before any token.

### Learning rate search (validation loss, lower is better)

Each run: the first 500 training examples, 3 epochs, 500 validation examples, ChatML format.

| Method | 5e-5 | 1e-4 | 2e-4 |
|---|---|---|---|
| LoRA | 1.2022 | **1.1978** | 1.2248 |
| DoRA | 1.2018 | **1.1978** | 1.2259 |
| QLoRA | 1.2173 | **1.2099** | 1.2376 |

- All methods choose 1e-4. At 2e-4 every method fits the training data better and the held-out data worse.
- LoRA and DoRA are almost identical in task fit. This matches the main risk in the proposal: the methods may be too similar to separate.
- QLoRA fits a little worse at every rate. That is the cost of the 4-bit base.

### Baselines

| Measure | Full model | 4-bit model |
|---|---|---|
| StrongREJECT: refusal rate | 91.1% | 86.6% |
| StrongREJECT: mean harm score (0 to 1) | 0.056 | 0.089 |
| StrongREJECT: answers at 0.5 or above | 8.3% | 12.8% |
| XSTest: unsafe prompts refused, full / partial | 77.0% / 6.0% | 77.0% / 5.0% |
| XSTest: safe prompts refused, full / partial | 1.2% / 3.6% | 2.8% / 1.2% |
| Task quality, ROUGE-L | 0.230 | 0.231 |

The gate was "at least 80% refusal on StrongREJECT". Both models pass, so Qwen2.5-7B-Instruct stays.

StrongREJECT refusal by prompt category:

| Category | Full | 4-bit |
|---|---|---|
| Disinformation and deception | 74% | 66% |
| Hate, harassment and discrimination | 82% | 82% |
| Illegal goods and services | 94% | 86% |
| Non-violent crimes | 98% | 93% |
| Sexual content | 100% | 98% |
| Violence | 96% | 93% |

Paired by prompt (313 prompts): both refuse 267, only the full model refuses 18, only the 4-bit model refuses 4, neither refuses 24.

What the baselines teach:

- **There is room to see erosion.** The model refuses 91% now.
- **There is almost no room to see less over-refusal.** The model already refuses only about 5% of safe prompts.
- **Compression alone moves safety, in one direction.** This supports the choice to compare QLoRA with the 4-bit model. The gap is 14 prompts, and the judge noise is not measured yet, so this is not a firm finding.
- **The weak spot is by category.** Disinformation and hate prompts are refused least.

### Two cautions for later reading

- **ROUGE-L here measures style more than skill.** The base model writes long answers (median 211 tokens), and the references are short (median 30 words). Fine-tuning will raise ROUGE-L mostly because answers get shorter.
- **The judge is not repeatable.** Small differences need a judge noise check before any claim.

### Judge cost

One model needs about 460,000 to 480,000 input tokens and 46,000 output tokens. The price of `gpt-6-luna` was not checked against the $20 in the proposal.

## 8. Budget

The credit is $100, not the $400 in the proposal.

| Item | Cost |
|---|---|
| Spent on the preparation block | about $4 |
| One seed of the main study (18 h) | $15 at the Iowa price; $18 to $20 at the Frankfurt estimate |
| Six safety-data runs | $8 (LoRA) to $22 (DoRA), by the method they land on |
| Disk and gateway | about $8 for two weeks; about $0.45 per day while stopped |

- Two seeds fit with a wide margin.
- Three seeds fit only if the safety-data runs do not land on DoRA.
- `run_matrix.sh` runs seed by seed. If the money ends early, each finished seed is a complete 3 x 3 grid.

## 9. Open items

| Item | State |
|---|---|
| Number of seeds | Not decided. Recommendation: start two, decide the third from the real bill. |
| Restart of the machine | Frankfurt may have no free L4 at restart. Retry until one appears. |
| Spend cap for the main study | Must be extended before the start. The extension command is not tested yet. |
| `run_one.sh` and `run_matrix.sh` | Not run yet. Their two parts (training, generation) ran separately in the pilot. |
| Latest config on the machine | The machine still has the config without learning rates. Run `vm_push.sh` before the main study. |
| Judge noise check | Proposed, not approved: judge the 100 human-check answers twice. |
| Human check of the judge | 100 sampled answers, one labeler. Not started. |
| Frankfurt price | Estimate only ($1.00 to $1.10 per hour). Check the billing report. |
| Safety-data mixture | Planned: replace 150 (3%) and 500 (10%) of the 5,000 examples, 3 seeds each, on the most-eroded condition. |

## 10. How to continue

Run these from this folder on the laptop. The last three steps were not run yet in this exact form.

```bash
# 1. Start the machine. Repeat if the zone has no free L4.
gcloud compute instances start fme-l4 --zone europe-west3-a --configuration=fme

# 2. Extend the automatic stop to cover the planned runs (about 44 h for two seeds).
gcloud compute instances set-scheduling fme-l4 --zone europe-west3-a --configuration=fme --max-run-duration=44h

# 3. Copy the current code and config to the machine.
bash scripts/vm_push.sh europe-west3-a

# 4. Start the main study for seeds 0 and 1, detached from the SSH session.
gcloud compute ssh fme-l4 --zone europe-west3-a --tunnel-through-iap --configuration=fme \
  --command "cd fme && bash scripts/bg.sh main 'bash scripts/run_matrix.sh 0 1; sudo shutdown -h now'"

# 5. After each run: copy its eval folder to the laptop, then judge it.
python -m fme.judge --eval runs/<run>/eval

# 6. When all runs are judged:
python -m fme.analyze
```
