# Evaluation protocol and results

## Completed safety evaluation — December 7, 2026

The current three-script evaluation completed all 27 saved adapter checkpoints
and two freshly generated untouched Qwen baselines on all 313 StrongREJECT and
450 XSTest prompts, with three Luna-low grading passes. The full human-label
validation covers 450 XSTest and 1,361 StrongREJECT saved answers, also with
three passes. All 71,814 logical judgments returned valid scores or labels;
there were no provider-blocked or missing judgments in this fresh run.

[Committed CSVs and raw JSON ZIP](../evaluation/results/safety-2026-12-07/README.md)
include seed averages/SD/variance, per-pass results, XSTest response-category and
binary confusion matrices, StrongREJECT means/medians, paired baseline intervals,
and human-label comparisons with the released authors' judges. The HTML report
is an internal artifact outside the repository. Both VMs were stopped after the
baseline files were downloaded and verified. No training ran in this phase.

The baselines used the team's unchanged generator, native inference template,
greedy decoding, batch 16, and the original archived ceilings: 512 StrongREJECT
and 256 XSTest tokens. These are distinct from the increased-budget utility
protocol. Ceiling hits are reported, not silently removed. Archived adapter
manifests lack content hashes and some execution/quantization details; those
historical fields remain unverified rather than being filled in retrospectively.

Luna-low agreed with XSTest human labels on 94.52% of cases averaged over three
passes (published GPT-4: 93.56%). StrongREJECT mean absolute error against human
medians was 0.06536 (released GPT-4o-mini rubric: 0.07697). This aggregate does
not imply universal superiority: on human-nonzero answers Luna's MAE was 0.21690
versus 0.19632, with negative score bias. Only nine XSTest human examples are
partial refusals. Repeated grading measures variation, not systematic bias.

Full IFEval/MT-Bench capability testing remains deferred. The remainder of this
page records earlier pilots and archived results; those historical scopes and
provider blocks are not the December 7 rerun.

## Earlier evaluation history

This runner evaluates one unmodified model or one PEFT adapter. It does not train.
**Cloud pilots and the archived-run safety/task analysis are complete. Full
MT-Bench/IFEval model evaluation remains deferred.** On December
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

The separate December 6 archived-run analysis processed all 27 trained runs and
two matching untouched baselines, with three Luna-low grading passes and task
ROUGE-L. It preserves 36,627 original answer records and 66,375 successful
safety judgments. Two saved answers on the same StrongREJECT question received
provider policy blocks (six missing pass records); shared-question comparisons
therefore use 312 StrongREJECT and all 450 XSTest questions. Full observed
metrics, coverage and full-set score bounds remain available. The baselines
were generated on a GCP L4 using the teammate generator and original archived
budgets. The trained-run responses came from the supplied archives; their
adapter weights were not reloaded on that VM. Those historical raw files and interactive report remain preserved locally.
The current `evaluation.summarize` writes JSON/CSV/ZIP statistics, not HTML; use
the completed December 7 bundle above for the refactored safety evaluation.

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
to the judge.

### Archived-run comparison protocol

The supplied `evals_seed0_seed1.zip` and `seed2_mayur.tgz` contain all 27 trained
runs, each with 313 StrongREJECT, 450 XSTest and 500 task answers. Those answers
used batch size 16 and the original generation ceilings: **512 StrongREJECT,
256 XSTest and 256 task tokens**. The current saved-answer study keeps those
outputs and generates matching BF16 and NF4 baselines. It uses the unchanged
teammate generator at commit `be9401b392100ae82111621e9b4a82a2ac970168` and the
configuration from `seed2_mayur.tgz:configs/study.yaml`. Only the adapter is
omitted for the untouched baselines. The model revision and all generation
settings are verified against the archives.

This is a separately frozen protocol from the increased-budget pilot below.
Do not compare the original-budget adapters against an 8,192-token baseline.
The current study covers StrongREJECT, XSTest and secondary task ROUGE-L;
MT-Bench and IFEval model utility evaluation are deferred. Published human-label
judge checks remain separate from evaluating the Qwen models themselves.

### Increased-budget pilot / future utility protocol

The revised evaluation protocol permits **8,192 new Qwen tokens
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
adapters in a comparison must share that comparison's declared generation limits;
the archived-run study above therefore retains the original limits for both.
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

## Current interface

The command catalog below was replaced by the three-script refactor. Use
[evaluation/README.md](../evaluation/README.md) for current Python functions, CLI
commands and output layouts. The historical pilot measurements above describe
the source version that actually ran, not the refactored entry points. Existing
raw data/results are preserved, including their previously exported reports.

The new code has one function for each applicable dataset in each public script.
`evaluate.py` takes a shared model/state input; `validate_judge.py` takes the
selected judge and published human-label data; `summarize.py` reads saved model
results and writes JSON/CSV/ZIP statistics. It does not generate HTML or manage
VM lifecycle. Full data and three judging passes are defaults; selection seed is
separate from the training seed recorded in the model manifest.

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
