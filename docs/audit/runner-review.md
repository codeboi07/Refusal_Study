# Independent utility-runner review

This is an independent agent code review, not an external human certification. I reviewed the implementation independently, ran controlled tests in separate Python processes, and reported defects to the implementing agent rather than editing production code. No `.env` contents, model weights, paid API calls, SSH calls, or cloud resources were accessed by this review. All generated test responses were explicit fixtures in temporary test directories, not reported as Qwen benchmark results.

## Result

The reviewed implementation has the intended architecture: actual Qwen generation uses the existing Hugging Face/PEFT loader, IFEval invokes pinned Google Research checker code, MT-Bench receives two-turn conversations and published judge rubrics, ROUGE-L uses the existing reference-overlap implementation, and baseline comparisons require matching model, precision, questions, references and scoring protocols.

The inspected P1 issues below were reported and corrected during review. I found no remaining P1 issue in the final inspected snapshot. This does **not** establish that a real GPU, provider API or GCP deployment works: those were intentionally not run.

## Defects found and resolution verified

| Finding | Risk | Final inspected state |
|---|---|---|
| Adding utility sets to the legacy generator's default list | Existing training scripts would require unprepared utility inputs and missing token-cap keys | Fixed: legacy three-set default retained; utility sets are additional explicit choices |
| Integer keys in MT reference dictionary inside JSON protocol | An identical resumed run could reject its own protocol after JSON converted keys to strings | Fixed: reference keys normalized to strings |
| Saved mode planned a selected subset but originally scored the whole source directory | `--limit` could greatly understate API spending; arbitrary saved question metadata could be labelled as canonical | Fixed: selected canonical IDs are joined to saved responses, identities/turns checked, extra rows excluded before scoring |
| Cached-generation shortcut checked only one flat response | Malformed two-turn MT output could prevent regeneration or falsely appear complete | Fixed: both response strings, original two user turns, unique IDs and matching generation provenance are required |
| Judge SDK could inherit an ambient proxy endpoint while protocol claimed the official API | Incorrect provenance and unsafe baseline matching | Fixed: utility runner passes an explicit official endpoint by default; an explicit override is recorded |
| Baseline mismatches were detected only after GPU/API work | Incorrect precision, selected questions, reference outputs or scorer version could waste compute before failing | Fixed: preflight validates model/base/protocol, selected semantic input hashes, MT assets, missing grades, judge settings, plus IFEval/ROUGE scorer provenance before generation |
| Unsupported reference policy was metadata-only | Report could claim a policy that was not actually implemented | Fixed: only the supported `published_canonical` policy is accepted |
| Existing answer files without a generation protocol could be adopted into a new run | Accidental cross-run output reuse | Fixed: existing outputs require matching provenance; cached question/reference metadata is checked |

## Independent verification performed

- Initial regression run: **58 tests passed** across `tests/test_utility.py`, `tests/test_evaluation.py`, `tests/test_judge.py`, and `tests/test_scoring.py` in the isolated evaluation environment.
- Final independent follow-up run: **80 passed, 1 deselected**, additionally including `tests/test_api_generate.py` and `tests/test_data.py`. The excluded test is `test_longest_format_length_is_the_longest_of_the_three_formats`, which requires the unavailable `transformers` package/Qwen tokenizer. Including that test produced its expected setup error (`ModuleNotFoundError: transformers`); it was not counted as passed. The API tests use a local HTTP double and dummy keys, not a paid provider.
- Separate controlled test: MT generation sends the first user question, then the model's **own saved first answer** and second user question. Reference answers and human labels were not sent to generation.
- Separate interrupted-generation test: an interruption on turn two left turn one checkpointed; resuming generated only turn two using the preserved first answer.
- Separate adapter test using fake torch/model/tokenizer objects: the real generation adapter forwarded the full native conversation and preserved leading/trailing decoded whitespace when requested. This was not a GPU execution test.
- Separate judge tests: three repeats produced six independent calls for one two-turn conversation; a resumed invocation made no additional calls. Human-label fixture text was absent from judge messages.
- Separate saved-mode test: a source containing three conversations was filtered to the single selected canonical conversation; both responses were retained and unrelated `human_label` metadata was discarded.
- Separate dry-run test: GCP creation/generation and grading were replaced with functions that fail if invoked. `--backend gcp --create-vm --dry-run` returned a plan with the missing task split, invoking neither generation nor grading. Public source loaders were mocked for this test.
- Separate paired-comparison tests: an actual ROUGE fixture produced the expected negative delta; changed references, precision, model identity and an adapter-bearing baseline were rejected.
- Actual pinned Google IFEval module was exercised through the new adapter on passing/failing no-comma fixtures. Strict and loose accuracies were correctly 0.5; `langdetect.DetectorFactory.seed` was zero. This test used already-audited public source files copied into a temporary cache and `resources=False`; it did not download NLP data or exercise all 25 constraint types.

## Follow-up documentation and broader checker evidence

I reread the final `docs/EVALUATION.md`, README evaluation section, cached-generation provenance checks, canonical saved-source filtering, semantic-baseline preflight, and pre-spend scorer checks. The evaluation documentation correctly separates planned commands and mocked/dry-run tests from live Qwen/cloud execution. Its full-suite counts are consistent: 1,121 question/conversation records, 1,201 answer turns, and 480 MT judge requests for three passes.

The implementing agent separately executed a broader official-checker integration test on all 541 published IFEval prompts, 834 constraint instances and 25 types, using an explicit fixed test-only response, reporting no exceptions and identical results in two passes. I inspected the artifact `outputs/utility-runner-readiness/checker-integration.json` and checked its declared source hashes/counts against the audited source files. **That broader execution was performed by the implementing agent, not independently rerun by this reviewer.** It is a checker integration test, not a Qwen result or evidence of useful answers.

I also flagged one legacy training-description statement: README's literal claim that all formats train on “exactly the same response tokens” was too strong because `formats.py` appends different supervised end tokens for ChatML and the other formats. **Resolved in the final README:** it now specifies identical answer-content tokens with format-specific supervised terminators and acknowledges this as part of the training-format contrast. The study write-up should preserve that qualification.

## Remaining limits and interpretation

1. **Real execution is still required later.** The current review does not validate GPU drivers, memory use, token generation, adapter loading on a real model, cloud quota/capacity, SSH/IAP connectivity, or live judge API behavior. The implemented cleanup path is exercised by existing mocked failure tests, not by a new cloud deployment.
2. **The model loader is CUDA/bfloat16-oriented.** Managed choices are L4/A100; generic SSH does not imply every GPU, CPU, Ollama or MLX environment works without a separately defined loading protocol. Greedy generation is not a guarantee of bitwise identity across hardware/software environments.
3. **Formal Alpaca files are absent locally.** The runner must not claim the actual 5,000/500/500 split was verified before those files are supplied. The implemented checks establish disjointness of supplied files; they do not prove absence from Qwen pretraining or semantic benchmark overlap.
4. **Published MT references have real errors.** The runner exposes this caveat and keeps a fixed canonical reference set across future Qwen conditions. That is reproducible but not certified human truth, and is not an exact replay of all model-dependent historical reference choices. See the separate reference-screening audit.
5. **Missing MT grades are retained as missing.** A complete official mean is blocked rather than silently averaging away a failure. The diagnostic available-score mean is explicitly labelled as such. Extra grades and both turns remain nested within each question for paired bootstrap comparisons.
6. **Static artifacts do not authenticate remote events.** New per-call IDs, usage and message hashes improve traceability but are not independently verified provider invoices or proof that a network request occurred.

The reviewed file SHA-256 snapshot and test scope are recorded in `runner-review.json`. Later implementation edits require checking against that snapshot rather than treating this report as a permanent certification.
