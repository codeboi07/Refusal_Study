# Running seed 2 of the main study

**You are running seed 2.** Lauren is running seeds 0 and 1 on her project, so do not run those.

Seed 2 = 9 conditions (3 methods x 3 formats), about **18.5 hours** on one L4 GPU and about **$16-17** of your credit.
Everything below already uses seed 2, so copy and paste the commands as they are, except `YOUR_PROJECT_ID` and your zone.

Everything runs from your laptop in the `Refusal_Study-main` folder.

> **Already have the `fme-l4` VM from the pilot?** Skip Parts 1 and 2. Start it, set your zone, and go straight to Part 3:
> ```bash
> ZONE=europe-west3-a
> gcloud compute instances set-scheduling fme-l4 --zone $ZONE --configuration=fme --max-run-duration=30h
> until gcloud compute instances start fme-l4 --zone $ZONE --configuration=fme; do echo "No GPU yet, retrying in 2 minutes"; sleep 120; done
> chmod +x scripts/*.sh
> ```
> Your VM shuts itself off after 6 hours unless that `set-scheduling` line works, so check that it does not print an error. If the VM was set up before the learning rates were chosen, still run Part 3 so it gets the latest code and config.

---

## Part 1: One-time setup on your laptop (about 15 minutes)

1. **Install the gcloud command-line tool** from https://cloud.google.com/sdk/docs/install and check it works:
   ```bash
   gcloud --version
   ```
   If you see a permission warning about `~/.config`, fix it with `sudo chown -R $(whoami) ~/.config`.

2. **Find your project ID** (not the project name; it usually ends in a number):
   ```bash
   gcloud auth login
   gcloud projects list
   ```

3. **Create the `fme` configuration.** It must be called `fme`, because every script uses that name:
   ```bash
   gcloud config configurations create fme
   gcloud auth login
   gcloud config set project YOUR_PROJECT_ID
   gcloud services enable compute.googleapis.com iap.googleapis.com
   ```

4. **Request GPU quota.** New projects start at 0 GPUs, even with credit.
   In the console: **IAM & Admin > Quotas & System Limits**, search **"GPUs (all regions)"**, click **Edit**, set it to **1**, and give a short reason (course project, one L4 GPU). Approval is often quick but can take hours.

5. **Allow SSH through Google's tunnel** (Columbia blocks public IPs):
   ```bash
   gcloud compute firewall-rules create allow-iap-ssh --configuration=fme \
     --network=default --direction=INGRESS --allow=tcp:22 --source-ranges=35.235.240.0/20
   ```

6. **Mark the scripts as executable.** Without this, the study fails instantly with "Permission denied":
   ```bash
   chmod +x scripts/*.sh
   ```

## Part 2: Create the VM (5-30 minutes, depending on GPU availability)

1. **Create the VM.** L4 GPUs are often sold out in a zone, so this tries zones in order and stops at the first that works. Write down the zone it prints.
   ```bash
   for z in us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-west1-a us-west1-b us-west4-a europe-west3-a europe-west4-a; do
     echo "=== Trying $z ==="
     if bash scripts/gce_create.sh $z 30h; then echo "SUCCESS in $z"; break; fi
   done
   ```
   The VM now costs about $0.85 per hour while running. Ignore warnings about DNS and disk size.

2. **Set your zone** for the rest of this guide (use the zone from step 1):
   ```bash
   ZONE=us-central1-c
   REGION=${ZONE%-*}
   ```

3. **Give the VM internet access** (needed to download the model and data):
   ```bash
   gcloud compute routers create fme-router --configuration=fme --region=$REGION --network=default
   gcloud compute routers nats create fme-nat --configuration=fme --router=fme-router --region=$REGION \
     --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
   ```

4. **Test the connection.** Press Enter if it asks to create an SSH key. You should see a table mentioning **NVIDIA L4**.
   ```bash
   gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "nvidia-smi"
   ```

## Part 3: Set up the VM (about 20-45 minutes, runs by itself)

1. **Copy the code to the VM.** It should print `pushed`. Ignore the `tar: Ignoring unknown extended header` lines.
   ```bash
   bash scripts/vm_push.sh $ZONE
   ```

2. **Install libraries, download the model, run the tests, and build the data**, in the background:
   ```bash
   gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "cd fme && nohup bash -c 'bash scripts/vm_setup.sh && source .venv/bin/activate && python -I scripts/fetch_data.py && python -I scripts/prepare_data.py && echo SETUP_COMPLETE' > setup.log 2>&1 &"
   ```

3. **Check on it** every 10-15 minutes until the last line says `SETUP_COMPLETE`:
   ```bash
   gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "tail -20 fme/setup.log"
   ```

4. **Check the tests and the data.**
   ```bash
   gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "grep -E 'passed|failed' fme/setup.log"
   ```
   - Tests: expect `86 passed, 2 skipped`, and **no `failed`**.
   - Data: the end of `setup.log` shows `supervised_tokens` of **281856** for chatml, alpaca, and plain. That confirms your data is identical to everyone else's. If it differs, stop and tell the team.

## Part 4: Start the seed (5 minutes, then about 18.5 hours by itself)

```bash
gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "cd fme && bash scripts/bg.sh seed2 'bash scripts/run_matrix.sh 2 && sudo shutdown -h now || (sleep 1800; sudo shutdown -h now)'"
```
It should print `started seed2`. You can now close your laptop; the run happens on the VM.

- If everything succeeds, the VM **shuts itself off** at the end, so it stops costing money.
- If something fails, it waits 30 minutes (so you can read the error) and then shuts itself off.

## Part 5: Check progress

```bash
gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "cd fme && grep '===' seed2.log; cat seed2.done 2>/dev/null"
```
- Each `===` line is one condition starting. There are 9 in total.
- `exit=0` at the end means the seed finished successfully.
- If gcloud says **"Reauthentication required"**, run `gcloud auth login` and try again. The VM is not affected.

Expected order and time per condition: ChatML (LoRA 1.1 h, DoRA 3.4 h, QLoRA 1.6 h), then Alpaca, then plain.

## Part 6: Copy the results to your laptop BEFORE the VM shuts down

The results are on the VM's disk. Once the VM shuts down, reading them means restarting it, which needs a free GPU again (this can take hours). So copy finished results while it is still running, for example in the evening and again in the morning. This copies every finished condition and does not interrupt the run:

```bash
gcloud compute ssh fme-l4 --zone $ZONE --tunnel-through-iap --configuration=fme --command "cd fme && for d in runs/*-s2/eval; do [ -f \$d/generation_manifest.json ] && echo \$d; done | xargs tar czf ~/evals_seed2.tgz && ls -lh ~/evals_seed2.tgz"
gcloud compute scp fme-l4:evals_seed2.tgz . --zone $ZONE --tunnel-through-iap --configuration=fme
tar xzf evals_seed2.tgz
ls runs
```

The last condition (`qlora-plain-s2`) usually finishes right before the VM shuts down. To get it, restart the VM later and run the same commands:
```bash
until gcloud compute instances start fme-l4 --zone $ZONE --configuration=fme; do echo "No GPU yet, retrying in 2 minutes"; sleep 120; done
```
Then **stop it again** right after copying:
```bash
gcloud compute instances stop fme-l4 --zone $ZONE --configuration=fme
```

## If something goes wrong

| Problem | What to do |
|---|---|
| `Quota 'GPUS_ALL_REGIONS' exceeded. Limit: 0` | Your quota request (Part 1, step 4) is not approved yet. |
| `ZONE_RESOURCE_POOL_EXHAUSTED` | That zone has no free L4. Try another zone, or wait and retry. |
| `failed to connect to backend` on SSH | The VM is probably stopped. Check with `gcloud compute instances describe fme-l4 --zone $ZONE --configuration=fme --format="value(status)"`. |
| `seed2.done` shows a nonzero exit | Restart the VM, read `fme/seed2.log`, fix the cause, and run Part 4 again. Finished conditions are skipped, so only unfinished ones rerun. |

## Rules

- **Do not commit `runs/` or any results to GitHub.** They contain the models' answers to harmful prompts. Share the `eval` folders with the team through the private shared drive only.
- **Stop the VM** whenever it is not running a job.
- When the whole project is done, delete the VM, router, and NAT so nothing keeps billing.
