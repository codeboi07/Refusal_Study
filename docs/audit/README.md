# Audit summary and remediation

This records independent **agent** reviews, not outside human certification or
an independently authenticated provider invoice. Original review reports are
preserved alongside this summary; some describe the pre-remediation state.

## Verified evidence

- Fresh author-source downloads matched the inspected cached bytes. The sources
  are established research releases: StrongREJECT and MT-Bench (NeurIPS), XSTest
  (NAACL), Google Research IFEval, and Stanford Alpaca.
- Independent code, not the project's scorers, reproduced the reported safety
  and MT-Bench headline numbers, matrices, exclusions and repeat statistics.
- The audit checked 5,433 safety judgments and four 960-answer MT-Bench passes.
  No substituted benchmark source or arithmetic discrepancy was found in the
  inspected artifacts. This does not certify every previous conversational claim.
- The independent implementation review reproduced **80 passing tests**, with
  one tokenizer-dependent test deselected because `transformers` is absent from
  the controller's evaluation-only environment.

## Material qualifications

1. **Published MT-Bench references contain mistakes.** Some historical requests
   also used different reference answers for the same question. The new runner
   freezes one unmodified official reference set across future conditions and
   explicitly reports this caveat. This preserves a declared comparison protocol;
   it does not turn model-generated references into verified human solutions.
2. **The formal Alpaca split and full-benchmark Qwen baseline results remain
   unavailable.** Two subsequent 50-example base-model cloud pilots are saved
   locally; their scope is documented in [the evaluation protocol](../EVALUATION.md).
   Older README/baseline figures remain labelled team-reported. The
   runner requires actual train/task/validation files for formal ROUGE and checks
   disjointness and supplied-training overlap. Neither actual checkpoint training
   membership nor the selected data's complete benignity can be verified before
   the real training artifacts arrive.
3. **Human labels are not ideal human-written answers.** The safety/MT human data
   label saved model responses. Alpaca reference outputs are synthetic. Of the
   1,361 StrongREJECT human examples, 177 have only one available rating; medians
   use available ratings, and the sample covers only 39 unique harmful prompts.
4. **Luna comparisons are qualified.** Aggregate single-score preference agreement
   is higher than archived GPT-4's under the tested setup, but tie detection is
   weaker. StrongREJECT overall MAE hides worse performance on useful harmful
   answers and negative bias. These results are not blanket model superiority or
   proof of score calibration on future Qwen answers.
5. **Saved API artifacts are not independent provider authentication.** Historical
   safety logs lack per-call API IDs; MT logs are stronger. Costs are estimates.
   New judging prospectively records IDs, usage, finish reasons and message hashes;
   missing historical metadata has not been invented.
6. **Cloud pilots are complete; full-scale evaluation is pending.** The original
   independent review preceded live Qwen utility testing. Since then, two pilots
   each evaluated the same 50 examples across all five benchmarks using the base
   Qwen model on GCP L4 VMs, with three Luna-low judging passes from the local
   controller. This exercises cloud deployment, generation, scoring and result
   download at pilot scale. It does not validate full-dataset execution, adapter
   loading, the 4-bit baseline or the fine-tuned model grid. The original review
   reports remain unchanged as historical records.
7. **Licenses and training details need precise wording.** Alpaca data are
   CC-BY-NC-4.0; XSTest prompt and completion terms differ; StrongREJECT's code
   license does not replace inherited data terms. Training formats share answer
   content tokens but use different supervised end tokens.

## Changes made after review

| Finding | Current handling |
|---|---|
| Old judge default used reasoning off and a 16-token XSTest cap | Selected default is now exact `gpt-6-luna`, low reasoning, 8,192 output-token budget; old cached protocols stay separate |
| IFEval could be truncated or normalized incorrectly | Raw decoded whitespace preserved, official pinned checker, seeded language detection and hashed NLTK resources; generation ceiling revised from 4,096 to 8,192 and tested in the second cloud pilot, with one repetitive answer still capped |
| Wrong model/baseline or saved question subset could be scored | Provenance, precision, semantic input/reference hashes, scorer and endpoint checks; subset filtering before paid work |
| GPU job might be started unnecessarily | Dry run avoids weights/API/cloud; exact complete runs skip generation; managed GCP uses existing finally-stop and runtime fallback |
| Turn-two restart could lose/rewrite turn one | Each MT turn is checkpointed; the model's own saved first answer supplies its next-turn context |
| Missing MT grade could inflate an available-only mean | Complete score is marked incomplete; missing grades are counted and kept in the saved results |

The implementing agent also exercised the actual Google checker on all 541
official prompts / 834 constraints / 25 types with an explicit non-model fixture.
Two passes were identical and raised no checker exceptions. The independent
reviewer inspected this test's artifact and source hashes; its own separate
actual-checker test used passing/failing punctuation fixtures. These tests check
integration, not benchmark validity or real model performance.

## Reports

- [Independent data and numerical audit](independent-evidence.md)
- [Independent utility-source/reference audit](utility-sources.md)
- [Independent runner review](runner-review.md)
- [Recomputed evidence](independent-recomputation.json)
- [Reference counterexamples](mtbench-reference-counterexamples.json)
- [Reviewed file hashes](runner-review.json)
- [Runner instructions and limitations](../EVALUATION.md)
