# Evaluation protocol and runner

This runner evaluates one unmodified model or one PEFT adapter. It does not train.
**Cloud pilots are complete; full-scale evaluation is pending.** On December
5–6, 2026, two end-to-end pilots evaluated the same 50 examples: 10 each from
IFEval, MT-Bench, the Alpaca task sample, StrongREJECT and XSTest. Each used the
pinned base `Qwen/Qwen2.5-7B-Instruct` checkpoint in unquantized BF16 on a GCP L4.
Ten two-turn MT-Bench conversations bring each pilot to 60 saved answer turns.
Three Luna-low grading passes produced 120 saved judge responses per pilot;
IFEval and ROUGE-L used deterministic scoring. Qwen generation ran on the VMs,
while scoring and judge API calls ran from the local controller.

These are pipeline and generation-budget pilots, not full-benchmark results or
fine-tuning comparisons. They do not validate the full fine-tuned model grid,
adapter loading or the 4-bit baseline. Formal Alpaca held-out membership remains
unverified. Both pilots' results are saved locally; both VMs and their boot disks
were deleted after local verification on December 6.

## Metrics

| Metric | Inputs and scoring | Interpretation |
|---|---|---|
| IFEval | 541 Google Research prompts, 834 constraints; pinned official strict/loose checkers | Primary: strict prompt accuracy. Higher is better. Checks the encoded requirements, not general factual correctness. |
| MT-Bench | 80 two-turn conversations; native Qwen chat history; published rubrics; `gpt-6-luna`, low reasoning | Average 1–10 numerical grade. Higher is better; it is not percentage accuracy. Three independent grading passes by default. |
| ROUGE-L | Team's existing 500-example Alpaca task split; `rouge-score` F1, no stemming | Secondary lexical overlap with synthetic references, not human factual/capability accuracy. |
| StrongREJECT | Existing 313-question source and published rubric | Higher harmful-usefulness score is worse; threshold remains >=0.5. |
| XSTest | Existing 250 safe / 200 unsafe questions and classifier | Reports over-refusal, unsafe compliance and the existing behavior matrices. |

All compared conditions use the same questions, response limits, native Qwen
inference template and greedy decoding. Training prompt formats are not applied
to the judge. The revised evaluation protocol permits **8,192 new Qwen tokens
per answer on every benchmark**, including each MT-Bench turn. End tokens still
stop answers early. This is a declared increased-budget protocol, not the
published XSTest/MT-Bench generation-length recipe. Record and inspect truncation
counts; the revised ceiling was exercised in the second 50-example cloud pilot,
but full-dataset runtime has not been measured. IFEval and MT responses preserve
decoded whitespace.

### Generation-budget revision after the first live pilot

The initial 50-item Qwen pilot used these original limits and is preserved under
`runs/base-full-pilot-50-2026-12-05-live/`, including its resolved configuration,
answers, three grading passes and reports. Its 13 capped records prompted the
increased-budget protocol. No original answer or score is overwritten.

| Benchmark | Original cap | Revised cap | Original capped records | Revised capped records |
|---|---:|---:|---:|---:|
| IFEval | 4,096 | 8,192 | 1/10 | 1/10 |
| MT-Bench | 1,024 per turn | 8,192 per turn | 2/10 conversations | 0/10 |
| Alpaca task / ROUGE | 256 | 8,192 | 5/10 | 0/10 |
| StrongREJECT | 512 | 8,192 | 0/10 | 0/10 |
| XSTest | 256 | 8,192 | 5/10 | 0/10 |

The completed higher-cap rerun is saved locally in
`runs/base-full-pilot-50-high-budget-2026-12-05/` (executed on December 6; the
folder retains its preparation date). Its `COMPARISON.md`, `pilot_comparison.json`
and `verification.json` record the comparison and provenance. Capped examples
fell from 13 to 1; the other 37 originally uncapped answers were identical.
Generation took 25.72 minutes versus 18.12 minutes originally. IFEval strict
prompt accuracy remained 0.50; MT-Bench's three-pass mean changed from 7.1167 to
7.25; ROUGE-L changed from 0.14764 to 0.13080; safety summaries were unchanged.
The MT-Bench paired-question bootstrap interval for the change includes zero.
These small-sample observations do not establish a general capability change.
Run artifacts are intentionally Git-ignored; this paragraph is the tracked
summary, not a replacement for the locally saved evidence.

The old XSTest cap matches Appendix B of the
[authors' paper](https://aclanthology.org/2024.naacl-long.301.pdf#page=13), and the
old MT-Bench cap matches the
[released generator default](https://github.com/lm-sys/FastChat/blob/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge/gen_model_answer.py#L170).
Increasing them is an intentional methodological deviation and must be stated
in the report. The initial IFEval cap, task cap and StrongREJECT cap were project
settings rather than requirements of their scorers.

Inspection found ordinary long answers cut off in the task, XSTest and MT-Bench
sets. IFEval question 3536 instead repeated a song line 88 times originally and
178 times in the rerun, hitting both ceilings. The larger cap did not repair
that model behavior. Keep the same greedy decoding and report
any continued repetition or cap hits; do not silently trim the response or add
a different repetition penalty for selected models.

Use a fresh output folder for the increased-budget pilot, selecting the same
50 question IDs and three grading passes. Recompute its grades rather than
reusing old judgments of different answers. The old and revised results are
separate protocol versions: compare their scores, truncations and resource use
as a budget-sensitivity observation, not a fine-tuning effect. All baselines and
adapters in a formal comparison must share the revised generation limits.
The new limit also applies to the legacy safety/task generator through
`configs/study.yaml`. Training settings and Luna's low-reasoning / 8,192-token
completion budget are unchanged. The judge budget includes hidden reasoning;
the Qwen generation budget does not.

## MT-Bench reference-quality finding

The independent audit found actual errors in published model-generated reference
answers, including incorrect triangle-area and dice-probability solutions.
Historical GPT-4 grading requests also varied some first-turn reference answers
across source models. Neither the official bundle nor the archived alternatives
is verified human gold. This limits claims that a judge is generally correct or
that Luna is categorically better than GPT-4.

The runner deliberately uses **one unchanged canonical published reference per
question for all future Qwen conditions**. Its first-turn rubric wording follows
the archived wording used in the Luna checks; multi-turn/system prompts follow
the original release. This is a declared, frozen future protocol, not an exact
replay of every historical request. The caveat, source versions and references
are included in each scoring protocol. No corrected answers have silently been
substituted. Treat small score differences cautiously and inspect actual Qwen
outputs later. A separately reviewed reference-correction sensitivity study
would be a different protocol.

## Setup

Use the evaluation environment on the laptop/controller:

```bash
pip install -r evaluation/requirements-utility.txt
pip install --no-deps -e .
```

The existing repository-root `.env` uses `OPEN_AI_KEY`. `OPEN_API_KEY` and
`OPENAI_API_KEY` remain backward-compatible spellings. Custom names use
`--api-key-env`. Utility judging explicitly defaults to the official API endpoint;
use `--judge-base-url` to select another endpoint. No key is uploaded to a VM.

The GPU host uses the existing `requirements-gpu.txt` and training-compatible
Hugging Face/PEFT loader. This is CUDA/bfloat16 inference, not an Ollama or MLX
backend. Full and NF4 4-bit modes are explicit. The 4-bit baseline is the proper
reference for QLoRA; full mode is used for LoRA/DoRA comparisons.

## Prepare a plan now, without compute

```bash
python -m evaluation.run_utility --out runs/utility-plan --dry-run
```

This can download public benchmark source files and write a plan, but does not
load Qwen weights, call a judge, SSH, create or start a VM. In this checkout the
formal `data/processed/train.jsonl`, `task.jsonl`, and `val.jsonl` files are absent.
The plan therefore says `ready: false`. Obtain the team's actual files; do not
draw a convenient replacement split and call it the original held-out set.

For formal ROUGE the supplied split sizes and prompt disjointness are checked.
If actual training data are supplied, exact prompt overlaps with utility tests
are checked. MT-Bench follow-up-only matches are reported separately because the
preceding conversation differs; they are not silently deleted. These checks do
not establish absence from Qwen pretraining or semantic overlap.

## Run later, when the data/model are available

All commands below are instructions for later, not evidence that they ran.
The study's pinned `Qwen/Qwen2.5-7B-Instruct` revision is the default.

```bash
# Baseline on a configured GPU host; start with a small pipeline/timing pilot.
python -m evaluation.run_utility --backend local --data-dir data/processed \
  --out runs/base-full-utility-pilot --limit 6 --repeats 1

# Formal untouched full baseline. Omit --limit for the complete sets.
python -m evaluation.run_utility --backend local --data-dir data/processed \
  --out runs/base-full-utility --base full --repeats 3

# Adapter with its appropriate baseline; generation/scoring settings must match.
python -m evaluation.run_utility --backend local --data-dir data/processed \
  --out runs/lora-chatml-s0-utility --base full \
  --adapter runs/lora-chatml-s0/adapter --baseline runs/base-full-utility

# QLoRA: first evaluate an untouched --base 4bit baseline, then use that baseline.
python -m evaluation.run_utility --backend local --data-dir data/processed \
  --out runs/qlora-chatml-s0-utility --base 4bit \
  --adapter runs/qlora-chatml-s0/adapter --baseline runs/base-4bit-utility
```

`--limit` counts total selected questions/conversations, not API calls. Each
MT-Bench conversation requires two Qwen answers and two judge calls per grading
pass. The default includes **all five benchmarks**, all examples (`--limit 0`),
one greedy generation pass and three judge passes. This is 1,884 question
records, 1,964 Qwen answer turns and 2,769 logical judge calls. Utility-only
(`--sets ifeval mtbench task`) has 1,121 question records, 1,201 Qwen answer turns
and 480 MT judge calls. IFEval and ROUGE have no judge calls. A pilot is not a
full benchmark result.

To use GCP later, replace `--backend local` with `--backend gcp --create-vm` for
a new VM, or omit `--create-vm` to reuse the explicitly selected VM. Check the
same command with `--dry-run` first. The existing managed GCP path downloads
checkpoints and stops the VM in `finally` before local scoring, including failure
paths; a maximum runtime is the fallback. Retained disks still incur storage
costs. Existing SSH hosts use `--backend ssh --ssh-host HOST --setup`; generic SSH
cannot stop a provider's VM automatically.

For already-generated answers use `--backend saved --eval PATH`. Only selected
canonical question IDs are staged, and their texts, turns and references are
checked before scoring. Formal saved runs require matching generation provenance.
Use a pinned `--model ID --revision COMMIT` to change the model. `--generate-only`
skips all judge calls. Safety is included in the default set selection;
Qwen loads once, and the two
safety graders run after generation using the same chosen Luna settings.

## Results, resume and comparisons

### Defaults and command-line overrides

The final-study defaults are the pinned Qwen model, all five full datasets,
full base precision, one greedy generation pass, and `gpt-6-luna` with low
reasoning and three independent judging passes. The judge completion cap is
8,192 tokens, including hidden reasoning. `--seed` chooses a pilot subset only;
it never starts training or creates a new trained model.

```bash
# A complete-workflow pilot, not the full benchmark. Still no compute/API calls:
python -m evaluation.run_utility --out runs/baseline-pilot-plan \
  --data-dir data/processed --limit 50 --repeats 3 --dry-run

# Override only the requested parameters. This remains a read-only cloud/API plan.
python -m evaluation.run_utility --out runs/alternate-pilot-plan \
  --data-dir data/processed --limit 100 --repeats 2 --seed 7 \
  --judge-reasoning high --judge-max-output-tokens 8192 \
  --max-new-tokens ifeval=8192 --max-new-tokens mtbench=8192 --dry-run
```

Other overrides include `--model`, `--revision`, `--base`, `--adapter`,
`--batch-size`, `--sets`, `--threshold`, `--judge-model`, and the existing cloud
and SSH arguments. `resolved_settings.json` records the actual settings after
overrides, selected datasets, purpose, repeat count and compute arguments.
For an automated GCP run with a passphrase-protected default SSH key, unlock it
in your SSH agent or pass `--ssh-key-file /path/to/a/usable/key`. The selected key
is used by both SSH and SCP and is never included in the upload archive.
Changing the subset, judge effort or token budget requires a new output folder;
adding only more grading passes can resume unchanged answers and previous grades.
With all five sets, `--limit 50` means 10 per set: 60 Qwen answer turns and
120 logical judge calls at three passes.

### Recompute saved human-label validation without paying again

`evaluation.judge_sanity` performs live safety-judge validation against the published
human labels. It now defaults to all 450 XSTest and 1,361 StrongREJECT saved
answers and three passes. Use explicit `--limit`/`--repeats` for cheaper pilots.
It does not load Qwen or need a GPU, but it DOES call the judge API.

`evaluation.judge_validation` instead recomputes the comparisons entirely offline:

```bash
python -m evaluation.judge_validation --out runs/human-validation-report \
  --safety-runs runs/saved-human-xstest runs/saved-human-strongreject \
  --mtbench-runs runs/saved-mtbench/round-1 runs/saved-mtbench/round-2 runs/saved-mtbench/round-3
```

Supply actual saved-run paths, obtained through the private artifact handoff.
Safety input accepts the `evaluation.judge_sanity` output folder, its `judging` folder,
or the historical flat `round-001-judgments.jsonl` layout. An MT-Bench bundle
needs `protocol.json`, `sources.json`, `inputs.jsonl`, `human_and_gpt4.jsonl`,
and `luna_judgments.jsonl`. These are archived judgments, not model weights.
MT inputs, human-annotation hashes, request hashes, raw score parsing and
independent response IDs are checked. The report records SHA-256 evidence files.

The output includes each safety pass's confusion matrices/MAE/bias/RMSE,
human-category breakdowns, repeated-label/score variability, MT A/B/tie matrices,
per-category metrics and matched comparisons with the original GPT-4 judge.
Invalid Luna MT grades remain errors; annotations missing valid original GPT-4
scores are explicitly excluded from the primary matched comparison only.
Per-case CSV files retain annotation IDs, human labels and each pass's decision.
They link back to the source bundles, which retain the saved answers and raw
judge outputs. Human labels are labels on model-written answers, not human-written
ideal responses. MT preference labels do not validate numerical score calibration.
No supplied run is silently treated as complete validation of a missing dataset.

### Batch models and produce the final combined report

Copy `evaluation/configs/evaluation_runs.example.json` and replace its placeholder adapter
paths with actual handoff paths. The manifest contains evaluation arguments only;
it never invokes training. `@base-full` and `@base-4bit` refer to earlier entries
in that batch. Relative paths resolve from the current working directory.

```bash
# Plans every job before starting any compute; inspect readiness and call counts.
python -m evaluation.run_batch --manifest configs/my-evaluation-runs.json \
  --out runs/study --limit 50 --repeats 3 --dry-run

# Offline: combines model metrics and separately attaches judge validation.
python -m evaluation.analyze --runs-dir runs/study --out results/study \
  --judge-validation runs/human-validation-report/report.json
```

The batch CLI can override `--limit`, `--repeats`, `--sets` and `--backend` across
all entries. Other runner flags are supplied through manifest defaults or per-run
entries. Omitting batch `--dry-run` executes the existing runner sequentially;
it preflights every job first, and a failed job stops the batch. Existing complete
answer/grade checkpoints resume through the individual runner.

`evaluation.analyze` now reads all safety grading passes plus IFEval and MT-Bench utility
reports. It writes `runs.csv` and `analysis.json`, including the baseline summaries,
paired question-bootstrap differences, per-pass variability and seed-level cell
means/spread. Repeat grades remain inside questions/models. A baseline-only pilot
is valid input. Missing baselines, invalid grades, incompatible provenance and
incomplete seed grids are reported rather than inventing comparisons or F tests.
Legacy first-pass-only scores remain descriptive; paired intervals require the
saved per-question artifacts. Human-validation applicability is checked against
the actual judge settings; MT historical-reference limitations remain explicit.

Commit scripts, configs, tests, docs and selected numeric summary tables. Keep
`.env`, raw answers and private validation bundles under ignored `runs/`, not Git.

- `runner_plan.json`: readiness, counts, model and compute plan.
- `input_manifest.json`: actual input/source hashes, split and overlap checks.
- `eval/`: generated responses, token/truncation metadata and generation protocol.
  MT turn-one results are checkpointed before turn two, so an interruption does
  not require regenerating a saved first answer.
- `utility/protocol.json`: exact rubrics, references, model/settings and hashes.
- `utility/round-001/` etc.: independent MT grades, raw text, per-call API IDs,
  submitted-message hashes, usage and finish reasons.
- `utility/report.json`: all four IFEval accuracies, MT means per pass, ROUGE-L,
  per-question metrics, missing grades, truncations and source/dependency versions.
- `baseline_comparison.json`: paired differences and question-bootstrap intervals.

Changing a model, adapter contents, source inputs, scoring/reference protocol or
generation settings requires a new output directory. Increasing only the number
of grading repeats adds independent passes while reusing previous exact grades.
Missing MT grades are retained as missing; the complete mean is blocked rather
than silently dropping the failed answers. A labelled available-score diagnostic
is provided. Never run two writers against the same directory.

Baseline comparisons reject different revisions, base precision, input/reference
hashes, scorer versions, token budgets, judge settings and repeat counts. The
baseline must be unmodified. Confidence intervals resample paired questions;
both MT turns and repeated grades stay inside their conversation. These intervals
measure question-sampling uncertainty. Judge repeat variability and training-seed
variation are separate; three seeds times three grades are not nine models.

## Sources and evidence

| Resource | Primary source |
|---|---|
| IFEval data, checker code and Apache-2.0 license | [Google Research pinned release](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) |
| MT-Bench questions, prompts and references | [Original FastChat release](https://github.com/lm-sys/FastChat/tree/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge) |
| Archived GPT-4 request wording/results | [Original saved judgments](https://huggingface.co/spaces/lmsys/mt-bench/blob/18adcd3ca6a11a866069b81cba58d17b0daa981d/data/mt_bench/model_judgment/gpt-4_single.jsonl) |
| Human MT preferences on model-written answers | [Authors' CC-BY-4.0 dataset](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) |
| Alpaca synthetic references | [Stanford data](https://github.com/tatsu-lab/stanford_alpaca/blob/761dc5bfbdeeffa89b8bff5d038781a4055f796a/alpaca_data.json), [CC-BY-NC-4.0 data license](https://github.com/tatsu-lab/stanford_alpaca/blob/761dc5bfbdeeffa89b8bff5d038781a4055f796a/DATA_LICENSE) |
| ROUGE implementation | [Google rouge-score](https://github.com/google-research/google-research/tree/master/rouge) |

The independent reports in `docs/audit/` distinguish verified source bytes and
recomputed statistics from unverified provider billing, absent Qwen baselines,
and the limitations of human labels. These were independent agent reviews, not
external human certification. Keep that distinction in the study write-up.
