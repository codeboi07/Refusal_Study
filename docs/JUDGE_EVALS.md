# Judging saved model answers

The current evaluation has three scripts. Run commands from the repository
root; see [evaluation/README.md](../evaluation/README.md) for setup and options.
Judging saved answers needs an OpenAI key, but no GPU or model weights.

## Completed safety run

[Results for December 7](../evaluation/results/safety-2026-12-07/README.md) include all 27
trained checkpoints (three methods × three formats × three seeds), plus freshly
generated BF16 and NF4 Qwen baselines. Every model has all 313 StrongREJECT and
450 XSTest answers, graded three times with `gpt-6-luna`, low reasoning.
There are no missing or provider-blocked judgments in this run.

The full judge validation uses 450 XSTest and 1,361 StrongREJECT human-labeled
saved answers, each graded three times. It compares Luna with the published
human labels and the authors' released judges on matched examples. Human labels
are not included in requests to Luna. The results document the small partial-
refusal stratum and Luna's negative bias on human-nonzero StrongREJECT scores.

## Recompute the tables without API calls

```bash
unzip evaluation/results/safety-2026-12-07/raw-safety-evaluation.zip -d runs/safety-export
python -m evaluation.summarize \
  --runs-dir runs/safety-export/runs/models \
  --datasets strongreject xstest \
  --judge-validation runs/safety-export/runs/judge-validation/validation.json \
  --out runs/recomputed-safety
```

This reads the saved answers and all three grading passes. It writes CSV/JSON
statistics, including per-seed metrics, means/SD/variance across training seeds,
XSTest three-category and binary matrices, StrongREJECT means/medians, and paired
changes from the matching baseline. Three judge passes are not three training
seeds. The HTML report is a separate internal artifact and is not committed.

## Regrade a model's saved answers

This command makes paid API requests. The root `.env` uses `OPEN_AI_KEY`.
Use a fresh output directory and the same input questions and generation record.

```bash
python -m evaluation.evaluate \
  --backend saved \
  --eval-dir runs/safety-export/runs/models/lora-chatml-s0 \
  --datasets strongreject xstest \
  --data-dir runs/safety-export/runs/inputs \
  --config-path runs/safety-export/runs/settings.yaml \
  --study-generation --repeats 3 \
  --out runs/regraded-lora-chatml-s0
```

`Model.from_saved` also accepts the team's original `eval/` folders with their
`generation_manifest.json`. Missing historical metadata stays unverified.
For a batch, use the manifest interface documented in `evaluation/README.md`.
Completed checkpoints are reused only with matching inputs and settings. An
in-flight response lost before saving can still be billed; raw API evidence is
preserved. Never rewrite a provider-blocked request or turn a missing grade into
zero.

LoRA/DoRA use the BF16 baseline; QLoRA uses NF4. The archived comparison keeps
batch 16, native inference formatting, greedy decoding, and 512/256 output-token
ceilings for StrongREJECT/XSTest. Ceiling hits remain visible in the results.
Full capability evaluation remains deferred. These commands do not train models
or start/stop cloud VMs.
