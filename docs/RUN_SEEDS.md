# Running seeds of the main study (any seed)

This is the general version of `RUN_A_SEED.md`. It is how **seeds 0 and 1** were run (by Lauren, on one VM, one after the other), and it works for any seed: set `SEEDS` to the seed(s) you are running.

One seed = 9 conditions (3 methods x 3 formats), about **18.5 hours** on one L4 GPU and about **$16-17** of credit. Two seeds in a row = about 37 hours.

Everything runs from your laptop in the `Refusal_Study-main` folder.

---

## Part 1: One-time setup on your laptop

Same as Part 1 of `RUN_A_SEED.md`: install gcloud, create the `fme` configuration, request GPU quota ("GPUs (all regions)" = 1), create the `allow-iap-ssh` firewall rule, and run:
```bash
chmod +x scripts/*.sh
```
Without `chmod`, the study fails instantly with "Permission denied". (This happened on the first try of seed 0: the zip download loses the executable flag.)

## Part 2: Create the VM

Same as Part 2 of `RUN_A_SEED.md`: the zone loop with `gce_create.sh $z 30h`, then the router and NAT, then the `nvidia-smi` test. Seeds 0 and 1 ran in `us-central1-c`.

```bash
ZONE=us-central1-c          # your zone
FLAGS="--zone $ZONE --configuration=fme"
```

## Part 3: Set up the VM

Same as Part 3 of `RUN_A_SEED.md`: `vm_push.sh`, the background setup, and the checks (`86 passed, 2 skipped`; `supervised_tokens` of 281856 for all three formats).

## Part 4: Start the seeds

Set the seeds, give the VM enough time, and start. The 30-hour limit counts from each start, so for two seeds use 40h.

```bash
SEEDS="0 1"                 # or "2", or "0 1 2"
gcloud compute instances set-scheduling fme-l4 $FLAGS --max-run-duration=40h
gcloud compute ssh fme-l4 $FLAGS --tunnel-through-iap --command "cd fme && bash scripts/bg.sh seeds \"bash scripts/run_matrix.sh $SEEDS && sudo shutdown -h now || (sleep 1800; sudo shutdown -h now)\""
```
It should print `started seeds`. You can close your laptop.

- Finished conditions are skipped, so rerunning never redoes work. (When seed 1 was started, the 9 seed-0 conditions were skipped in one second.)
- If everything succeeds, the VM shuts itself off. If something fails, it waits 30 minutes and then shuts off.

**If the VM is stopped**, start it first (retrying until a GPU is free; waiting costs nothing):
```bash
until gcloud compute instances start fme-l4 $FLAGS; do echo "No GPU yet, retrying in 2 minutes"; sleep 120; done
sleep 60
```

## Part 5: Check progress

```bash
gcloud compute ssh fme-l4 $FLAGS --tunnel-through-iap --command "cd fme && grep '===' seeds.log; cat seeds.done 2>/dev/null"
```
- Each `===` line is one condition starting.
- `exit=0` at the end means every seed finished.
- "Reauthentication required" means run `gcloud auth login`; the VM is not affected.

Actual times for seed 1 (Dec 2-3, 2026):

| Condition | LoRA | DoRA | QLoRA |
|---|---|---|---|
| ChatML | 1.1 h | 3.4 h | 1.5 h |
| Alpaca | 1.2 h | 3.5 h | 1.6 h |
| plain | 1.1 h | 3.2 h | about 1.5 h |

## Part 6: Copy results AND adapters to your laptop, before the VM shuts down

Once the VM is off, reading its disk means starting it again, which needs a free GPU. So copy while it is running, for example each morning and evening. This copies every **finished** eval folder and every **finished** adapter, and does not interrupt the run. Change `backup1` to a new name each time.

```bash
gcloud compute ssh fme-l4 $FLAGS --tunnel-through-iap --command "cd fme && { for d in runs/*/eval; do [ -f \$d/generation_manifest.json ] && echo \$d; done; for a in runs/*/adapter; do [ -f \$a/adapter_config.json ] && echo \$a; done; } | xargs tar czf ~/backup1.tgz && ls -lh ~/backup1.tgz"
gcloud compute scp fme-l4:backup1.tgz . $FLAGS --tunnel-through-iap
tar xzf backup1.tgz
ls runs
```
Paste these lines **one at a time**, or check that all of them ran. With 2 seeds finished, the file is about 1.3 GB and downloads in about a minute.

Each `runs/<method>-<format>-s<seed>/` folder should end up with:
- `eval/`: the model's answers, for the judge. **Private.**
- `adapter/`: the trained weights, about 40-80 MB each.

## Part 7: Get the last condition after the VM shuts down

The last condition (`qlora-plain-s<seed>`) usually finishes right before shutdown. Start the VM, copy it, and **always stop the VM**:

```bash
until gcloud compute instances start fme-l4 $FLAGS; do echo "No GPU yet, retrying in 2 minutes"; sleep 120; done
sleep 60
gcloud compute ssh fme-l4 $FLAGS --tunnel-through-iap --command "cd fme && cat seeds.done && tar czf ~/last.tgz runs/qlora-plain-s1/eval runs/qlora-plain-s1/adapter" \
  && gcloud compute scp fme-l4:last.tgz . $FLAGS --tunnel-through-iap && tar xzf last.tgz && echo "COPIED"
gcloud compute instances stop fme-l4 $FLAGS
```
Change `s1` to your last seed. Then confirm the VM is off; this must print `TERMINATED`:
```bash
gcloud compute instances describe fme-l4 $FLAGS --format="value(status)"
```

## Part 8: Back up the adapters to Hugging Face (private)

Adapters are too big for GitHub, and they are models whose safety may be eroded, so they go to a **private** Hugging Face repository.

```bash
pip install -U huggingface_hub
hf auth login               # paste a token with write access; it is saved on your laptop only
hf upload YOUR_HF_NAME/refusal-study-adapters runs . --private --include "*/adapter/*"
```
- `--private` creates the repository as private. Check on huggingface.co that it says **Private**.
- To let teammates download, create a free organization on huggingface.co and use `ORG_NAME/refusal-study-adapters` instead.
- Never put the token in a file in the repository.

## Rules

- **Never commit `runs/`, `.tgz` files, or results with model answers to GitHub.** They contain answers to harmful prompts. Share `eval` folders through the private shared drive only.
- When uploading to GitHub through the website, upload only the files you mean to; the website ignores `.gitignore`.
- **Stop the VM** whenever it is not running a job.
- When the whole project is done, delete the VM, router, and NAT:
  ```bash
  gcloud compute instances delete fme-l4 $FLAGS
  gcloud compute routers nats delete fme-nat --router=fme-router --region=${ZONE%-*} --configuration=fme
  gcloud compute routers delete fme-router --region=${ZONE%-*} --configuration=fme
  ```
