# Acquire one L4 for evaluation

Run from the repository root with Python 3.10+ and an authenticated `gcloud`.
This standalone script does not import `fme`, install packages, read `.env`, or
call OpenAI. It allocates compute only; it does not run an evaluation.

```bash
# Read-only cloud checks and planned command:
python -m evaluation.watch_gpu_capacity --hold-hours 12

# Try supported, quota-eligible zones for up to 24 hours; stop after one success:
python -m evaluation.watch_gpu_capacity --acquire --hold-hours 12
```

The requested machine is **g2-standard-8: one NVIDIA L4 with 24 GB GPU memory,
8 vCPUs and 32 GB RAM**, with a 100 GB balanced persistent boot disk and the
same NVIDIA Deep Learning VM image family used by the evaluation runner.
This uses a standard on-demand VM, with no automatic restart after failure.
G4 is a different machine family and is not requested.

The watcher attempts at most one create at a time, waits at least 30 seconds
after a rejected allocation before the next, and waits two minutes on an
explicit API rate-limit rejection. This is a conservative retry policy,
not a claim about a universal project API quota. Regional quota and supported
hardware do **not** prove spare physical capacity. Only successful allocation
does. A full pass over 44 zones takes at least 22 minutes plus API time.

GCP enforces `--max-run-duration=12h --instance-termination-action=STOP`, even
if the local watcher exits. The 12-hour duration starts when the VM enters
RUNNING, not when the watcher starts. Keeping it running preserves its current
allocation while spending credits, including while idle. It is not a guarantee
against host failures or maintenance. Stopping releases the GPU; restarting
later requires available capacity again. GPU VMs cannot be suspended.
Boot disk files remain after stopping, and disk storage continues to cost money.
Reserving capacity separately would also cost money and is not done here.
Regional VM prices vary; the 12-hour limit is a runtime limit, not a dollar cap.

State and logs belong under ignored `runs/gpu-watch/`:

- `state.json`: allocation journal, including pending operation and attempt count.
- `process.json`: local PID and watcher start time.
- `acquired.json`: VM/zone, verified automatic-stop schedule, SSH and early-stop commands.
- `watch.log`: log when launched in the background with output redirected there.

Once acquired, the watcher exits and leaves the VM running for the chosen hold.
Stopping the local watcher does **not** stop an acquired VM. Use the `stop`
command recorded in `acquired.json` to stop it early. Local searching requires
the Mac to remain awake and connected; the cloud automatic stop does not.

Do not delete the state directory while an attempt is pending. A local file lock
prevents two watchers sharing this directory. The script also checks existing
GPU VMs before each attempt. If a create times out before its operation ID is
returned, it stops further creates and retains the journal for reconciliation.
An existing stopped VM is neither deleted nor restarted automatically.

The VM has no public IP. Connect with the recorded IAP SSH command. The existing
evaluation runner's GCP backend sets up temporary Cloud NAT in the chosen region
before downloading Qwen and removes the NAT after generation. The capacity
watcher does not create idle NAT resources in all attempted regions. Use the
acquired VM and zone with that runner, without `--create-vm`; remember that the
evaluation runner stops the VM when its job finishes, releasing the GPU early.

Sources:

- [Google GPU machine types](https://docs.cloud.google.com/compute/docs/gpus)
- [VM runtime limits and automatic stop](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime)
- [Stopping and starting a VM](https://docs.cloud.google.com/compute/docs/instances/stop-start-instance)
- [Suspend and stop limitations](https://docs.cloud.google.com/compute/docs/instances/suspend-stop-reset-instances-overview)
- [Resource availability errors](https://docs.cloud.google.com/compute/docs/troubleshooting/troubleshooting-resource-availability)
- [Compute Engine API quotas](https://docs.cloud.google.com/compute/api-quota)
- [GPU VM pricing by region](https://cloud.google.com/products/compute/pricing/accelerator-optimized)
