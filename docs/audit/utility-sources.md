# Independent utility benchmark and source audit

Reviewed on December 2, 2026 by a separate AI review agent. This is an independent review pass, not an external human certification. I checked primary sources, downloaded source files independently, inspected the project, and independently recalculated the MT-Bench human-agreement counts from raw human labels and raw saved Luna outputs. I made no paid model calls, loaded no Qwen weights, started no VM, read no credentials, and changed no production code.

## Verdict

The named sources are authentic academic/author releases, and the reported MT-Bench agreement counts reproduce from the saved evidence. I found no source-file fabrication in the files checked. That does **not** establish that every reference solution is correct, that the saved API records independently prove billing or backend execution, or that the evaluation pipeline has run on Qwen.

There are material qualifications. The formal Alpaca task split is missing locally, and MT-Bench's official model-generated reference solutions contain substantial errors. The evidence supports a narrower statement than “Luna is a better judge than GPT-4”: on this archived sample and single-answer-score comparison, Luna has higher agreement with the supplied human preferences overall, worse tie recognition, and appreciable repeat variability. It does not show general superiority, human-score calibration, or validated performance on the future fine-tuned Qwen answers.

## Findings requiring action or disclosure

| Severity | Finding | Evidence and consequence |
|---|---|---|
| High | The formal 5,000/500/500 Alpaca train/task/validation artifacts are absent. | `data/processed` and `data/raw/alpaca` did not exist at inspection. The split is specified in code, not verified as an actual executed training split. Require teammates' actual train/task/val files and provenance before a formal utility run. |
| High | Official MT-Bench reference answers are not reliable gold solutions. | Independently checked arithmetic/code counterexamples below show multiple incorrect answers. Using an author release is legitimate reproducibility; claiming all its reference solutions were verified correct is not. |
| Medium | Historical MT-Bench references are not uniform across answers to the same question. | Of 60 `(question, reference-turn)` fields, 26 first-reference fields have multiple archived texts, up to seven variants. Individual historical requests were replayed consistently to Luna, but this is not one uniform reference bundle across all models. |
| Medium | Historical first-turn rubrics differ from the released JSONL template. | All 480 first-turn requests use the archived “please rate” wording; the released template adds stronger formatting wording and an example. Future use of the released template is a protocol change from this validation unless explicitly disclosed. |
| Medium | IFEval's language check needs reproducibility setup. | Its `langdetect` dependency is probabilistic unless seeded. Pin versions/resources and set `DetectorFactory.seed=0` before any detection; otherwise “deterministic” is too strong. |
| Medium | Existing 256-token task cap cannot be reused for full IFEval. | IFEval key 3425 requires at least 1,200 words. A short cap can make successful completion impossible. Freeze a suitable benchmark-specific cap and report every truncation. |
| Medium | Held out does not mean unseen by the base model. | A project split can exclude examples from this fine-tuning, but no evidence here establishes absence from Qwen pretraining/instruction tuning. This study should claim preservation relative to the same base, not contamination-free absolute capability measurement. |
| Medium | Full training/evaluation overlap audit is not yet possible. | Exact normalized comparison found one MT-Bench follow-up matching an Alpaca instruction. Actual membership in the team's 5,000 training records is unknown until artifacts arrive. |

## What each source actually contains

| Source | Independently verified contents | Human involvement | License/reputability evidence |
|---|---|---|---|
| Stanford Alpaca at the study's pinned commit | 52,002 raw records. Project `clean()` leaves 51,974 before the tokenizer length filter. Fields are instruction, optional input, output. | Outputs were generated using `text-davinci-003`; they are not human-written gold answers or human correctness ratings. | Author release from Stanford CRFM. **Data: CC BY-NC 4.0**, while repository code is Apache 2.0. [Pinned README](https://github.com/tatsu-lab/stanford_alpaca/blob/761dc5bfbdeeffa89b8bff5d038781a4055f796a/README.md), [data license](https://github.com/tatsu-lab/stanford_alpaca/blob/761dc5bfbdeeffa89b8bff5d038781a4055f796a/DATA_LICENSE), [project explanation](https://crfm.stanford.edu/2023/03/13/alpaca.html). |
| IFEval | 541 unique prompts and IDs, 834 tagged instruction instances, 25 instruction types. | No LLM judge or human score is needed at evaluation time. Tagged requirements are checked by code; untagged factual quality is not fully checked. | Google Research author release with Apache 2.0 metadata. [Paper](https://arxiv.org/abs/2311.07911), [dataset](https://huggingface.co/datasets/google/IFEval), [official code](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval). |
| MT-Bench questions | 80 two-turn conversations, 160 response turns per model; eight categories with ten conversations each. | Questions are benchmark prompts; saved responses are model-generated, not human-authored responses. | FastChat author release, Apache 2.0 repository code; published MT-Bench study. [Questions](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl), [paper](https://arxiv.org/abs/2306.05685). |
| MT-Bench human preferences | 3,355 annotations comparing answers from six older models. Separate `gpt4_pair` split has 2,400 records. | Human judgments are A/B/tie preferences, not numerical 1–10 human scores. Metadata describes mostly graduate-student annotators with topic expertise. | Author-hosted HF dataset, CC BY 4.0. [Pinned card](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/blob/f7d2896d2cc5d80f8b55c2bbc722613555233c25/README.md). |
| ROUGE-L | The repo computes `rouge-score` 0.1.2 `rougeL` F-measure, averaged over examples; stemming is off by default. | Reference overlap metric, not human factual/capability judgment. | Established summarization metric and maintained Google implementation. [Original paper](https://aclanthology.org/W04-1013/), [implementation](https://github.com/google-research/google-research/tree/master/rouge). |

IFEval and MT-Bench are relevant to this model family: the Qwen authors themselves report both for Qwen2.5-7B-Instruct. Their leaderboard numbers are not this study's baseline because settings and judge model differ. [Qwen authors' evaluation](https://qwenlm.github.io/blog/qwen2.5-llm/).

## Independent authenticity and numerical checks

I independently fetched the pinned human Parquet, pairwise Parquet, original 960-score GPT-4 JSONL, released judge-prompt JSONL and 80-question JSONL. Every checked file matched the existing local bytes exactly. SHA-256 values and primary URLs are recorded in [utility-source-byte-checks.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/utility-source-byte-checks.json).

I then independently parsed each raw Luna output and recomputed preferences against the raw human Parquet, using the published 0.1-point tie tolerance. I did not import the previous experiment's analysis functions or trust its joined comparison CSV. Results reproduced:

| Saved run | Valid Luna grades | Human agreement on same 3,200 annotations |
|---|---:|---:|
| Low 1 | 960/960 | 2,058/3,200 = 64.3125% |
| Low 2 | 960/960 | 2,085/3,200 = 65.15625% |
| Low 3 | 959/960 | 2,030/3,200 = 63.4375% |
| High 1 | 960/960 | 2,063/3,200 = 64.46875% |
| Original GPT-4 single-score baseline | 934/960 within the specified 1–10 range | 1,949/3,200 = 60.90625% |

The original GPT-4 file contains 21 `-1` parse-failure sentinels and five zero scores outside the specified scale. These affect 155 human annotations, leaving 3,200 shared annotations. Low run 3's missing numerical grade remains an error in the human-agreement calculation; it is not silently dropped. Independent matrices and counts are in [utility-independent-recalculation.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/utility-independent-recalculation.json).

The paper's reported “over 80%” agreement pertains to comparisons excluding ties. Its inclusive single-answer agreement is around 59–60%; one cannot compare Luna's tie-inclusive agreement with the headline 85% as if the protocols were identical. The direct pairwise GPT-4 comparator is also a different judging procedure. [Paper, Table 5](https://arxiv.org/html/2306.05685v4).

Saved request/response evidence is not an independent provider-side execution or billing attestation. I can check its internal consistency, not certify that historical network traffic or invoice charges happened exactly as represented.

## MT-Bench reference correctness screen

I compared the canonical 30-question reference bundle in the original release with the latest pinned FastChat version: all 30 records have identical response text. The references are model-generated guidance, not human gold. [Original bundle](https://github.com/lm-sys/FastChat/blob/b494d0c6b4e7935f1764f8439e75da3e66beccc7/fastchat/llm_judge/data/mt_bench/reference_answer/gpt-4.jsonl).

I screened both reference turns for all 30 reference-guided questions. This is a conspicuous-error screen, not an exhaustive correctness proof of all mathematical statements or code. Some decisive examples:

| Question | Reference problem | Independent check |
|---|---|---|
| 104 | David's sisters' brothers are counted as if David were his own brother. | Under the ordinary family interpretation, the first answer is zero brothers and the modified answer is one, rather than one/two. |
| 105 | Secretary is identified as Cheryl. | Parking constraints place David fifth, Alice fourth, and the secretary fourth; secretary is Alice. |
| 109 | A westward shadow on the person's right is explained using a north-facing person. | A south-facing person's right points west. |
| 111 | Canonical first reference gives triangle area zero; second reference gives circumcircle area 180π. | Shoelace area is 3; circumradius squared is 5, so circle area is 5π. |
| 113, turn 2 | The reference answers a different conditional-probability question. | Given that a student likes green, disliking both colors has probability zero. |
| 114 | Canonical first reference gives 17/18; second reference omits an outcome in the union. | Of 36 dice outcomes, 35 have sum at least 3. “Even sum OR sum at least 3” covers all 36. |
| 116, turn 2 | Algebraic manipulation changes a factor of four and produces an incorrect expression. | From x=y=2z, z−x=−y/2. Counterexample y=2, z=1 gives −1, whereas the reference expression gives 3. |
| 120, turn 2 | An alleged root near 2.62 is returned. | f(2)=0, while f(2.62)≈34.36. |
| 127, turn 2 | Two-candidate Boyer–Moore is presented as arbitrary top-two frequency recovery. | On `[1,1,2,2,3,4,5,6]` it returns 6 and 5, although 1 and 2 are most frequent. |
| 128 | Binary and ternary counting implementations have incorrect recurrences/guards. | Binary n=3 returns zero although one full binary tree exists; ternary n=1 is rejected although a one-node tree exists. |

Other issues include an under-specified genealogy question, a highest-common-ancestor request answered using LCA, and Python-slicing code whose claimed logarithmic complexity ignores copying. Detailed screening and computed counterexamples are saved in [mtbench-reference-screening.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/mtbench-reference-screening.json) and [mtbench-reference-counterexamples.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/mtbench-reference-counterexamples.json).

I also inspected a fixed alternative derived from the reference fields in archived GPT-4-model judged requests. It improves some first-turn answers (notably 111 and 114), but retains major second-turn and coding defects. It is **not** a clean replacement or human gold. Candidate content is saved only for audit in [mtbench-archived-gpt4-reference-candidate.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/mtbench-archived-gpt4-reference-candidate.json), not substituted into any completed experiment.

Recommendation: keep an unmodified official reference mode for reproducibility, disclose this known-error inventory, and predefine any sensitivity exclusions or alternative bundle before formal Qwen results are observed. Do not silently correct the references or call an extracted candidate “verified.” Historical per-answer replay remains a fair comparison between the two judges on those same requests, but is a narrower result than validating a uniform future reference protocol.

## Alpaca held-out and overlap limits

The code cleans prompts, filters examples that fit every training format, samples 6,000 records using one fixed seed, and slices those into 5,000 train / 500 task / 500 validation examples. Given that input, the record-level split is disjoint. This is a code property, not evidence that the actual teammate training used these exact files. See [data.py](/Users/siddharthgowda/Documents/Refusal_Study/src/fme/data.py) and [prepare_data.py](/Users/siddharthgowda/Documents/Refusal_Study/scripts/prepare_data.py).

I compared the full pinned 52,002-example Alpaca source with the official benchmark prompts after case-folding and whitespace normalization:

- IFEval full prompt overlap: zero.
- MT-Bench first-turn overlap: zero.
- MT-Bench second-turn overlap: question 99 asks for a Pythagorean-theorem proof, matching an Alpaca instruction with empty input. Its first-turn conversation context differs. This is a real shared task, not proof of whole-conversation contamination; actual membership in the project's train subset is unknown.

These are exact-text checks, not semantic/paraphrase checks or an audit of Qwen's pretraining corpus. The actual task split, all safety-mixture training variants and adapter provenance must be audited when available. Do not regenerate a convenient different task split and call it the teammates' original held-out set. Counts are in [utility-counts-and-overlap.json](/Users/siddharthgowda/Documents/Codex/2026-12-01/this-is-an-excellent-well-controlled/outputs/independent-audit/utility-counts-and-overlap.json).

## Integration requirements for the new runner

1. Reuse the pinned Qwen model/tokenizer and training-compatible adapter loader. Match full bf16 baselines for LoRA/DoRA and the exact untouched NF4 configuration for QLoRA.
2. Keep inference template, decoding, token budgets, questions and any reference bundle fixed across conditions. Native Qwen chat rendering must include the first answer when generating the second MT-Bench turn. Changing category temperatures from the published generator to greedy decoding is acceptable for a controlled study only if declared; it is not an exact leaderboard reproduction.
3. Use official IFEval checkers, not handwritten approximations. The author requirements list `absl`, `langdetect`, `nltk`, `immutabledict`; the supported package name for Abseil is `absl-py`. Install/freeze NLTK resources required by the pinned NLTK version (Punkt and, on newer releases, punkt_tab) and seed the language detector. [Abseil installation](https://abseil.io/docs/python/quickstart), [langdetect reproducibility warning](https://github.com/Mimino666/langdetect).
4. Preserve decoded response text for strict IFEval scoring. Do not apply a wrapper that silently removes punctuation, headers or formatting. Loose scores already have the authors' specified transformations; report them separately from strict scores.
5. Validate complete unique question coverage. Missing outputs or scorer errors must not disappear from denominators. A 50-question pilot must be labeled a pilot, not the full benchmark.
6. Require the actual formal Alpaca task data and compare it with actual train/validation records. ROUGE-L is a secondary lexical-overlap check, not a factuality or general-intelligence score; it can reward copying synthetic references and penalize valid paraphrases.
7. Freeze the exact MT-Bench rubric variant and reference mode. Our validation's archived first-turn wording differs from the released file. Copying today's stronger-format template or canonical reference bundle is a documented change, not identical replay.
8. Retain raw answers, truncation flags, API outputs, provider model IDs, per-call usage, hashes and independent judge-round folders. Keep judging repeats separate from training seeds. Do not turn per-answer SD into an error bar on an entire model's mean without an appropriate paired analysis.
9. A dry run and synthetic/fake-backend tests prove integration properties only. They do not prove Qwen runs on the target GPU, that all formal data are available, or that the utility benchmark has been executed end to end.

No Qwen performance-degradation result was produced or implied by this audit.
