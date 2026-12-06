#!/usr/bin/env python3
"""Acquire ONE standard L4 VM; Python stdlib + authenticated gcloud only.

No Qwen generation, training, OpenAI calls, reservations, or public IPs.
See docs/GPU_WATCH.md in the repository root. A stopped VM does not retain GPU capacity.
"""

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid


CAPACITY = ("ZONE_RESOURCE_POOL_EXHAUSTED", "RESOURCE_POOL_EXHAUSTED", "STOCKOUT")
RATE_LIMIT = ("RATE_LIMIT_EXCEEDED", "RATE LIMIT", "TOO MANY REQUESTS", "HTTP 429")


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def log(message):
    print(f"{now()} {message}", flush=True)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


class CloudError(RuntimeError):
    pass


class Watcher:
    def __init__(self, args, execute=subprocess.run, sleep=time.sleep):
        self.args = args
        self.execute = execute
        self.sleep = sleep
        self.directory = Path(args.state_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "state.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {
            "project": args.project, "name": args.name,
            "watch_id": uuid.uuid4().hex[:16], "created_at": now(),
            "hold_hours": args.hold_hours, "attempts": 0,
        }
        for field in ("project", "name", "hold_hours"):
            if self.state[field] != getattr(args, field):
                raise ValueError(f"Existing state has different {field}; use its original arguments.")

    def save(self):
        write_json(self.path, self.state)

    def cloud(self, *parts):
        command = ["gcloud", *parts, f"--project={self.args.project}",
                   f"--configuration={self.args.configuration}", "--quiet", "--format=json"]
        try:
            result = self.execute(command, text=True, capture_output=True, timeout=120)
        except subprocess.TimeoutExpired as exc:
            raise CloudError("gcloud timed out; the server may still be processing the request.") from exc
        if result.returncode:
            raise CloudError((result.stderr or result.stdout).strip())
        try:
            return json.loads(result.stdout or "null")
        except json.JSONDecodeError as exc:
            raise CloudError("Unparseable gcloud response; inspect cloud resources before retrying.") from exc

    def instances(self):
        return self.cloud("compute", "instances", "list")

    def discover_zones(self):
        hardware = self.cloud("compute", "accelerator-types", "list", "--filter=name=nvidia-l4")
        regions = self.cloud("compute", "regions", "list")
        eligible = set()
        for region in regions:
            quotas = {q["metric"]: q["limit"] - q["usage"] for q in region["quotas"]}
            if quotas.get("NVIDIA_L4_GPUS", 0) >= 1 and quotas.get("CPUS", 0) >= 8:
                eligible.add(region["name"])
        zones = {item["zone"].rsplit("/", 1)[-1] for item in hardware
                 if item["zone"].rsplit("/", 1)[-1].rsplit("-", 1)[0] in eligible}
        preferred = ["us-central1", "us-east4", "us-west1", "us-east1", "us-west4",
                     "northamerica-northeast1", "northamerica-northeast2"]
        return sorted(zones, key=lambda zone: (
            preferred.index(zone.rsplit("-", 1)[0]) if zone.rsplit("-", 1)[0] in preferred else len(preferred), zone))

    def ensure_quota(self):
        project = self.cloud("compute", "project-info", "describe")
        quotas = {q["metric"]: q["limit"] - q["usage"] for q in project["quotas"]}
        if quotas.get("GPUS_ALL_REGIONS", 0) < 1:
            raise CloudError("No free GPUS_ALL_REGIONS quota. No new VM attempted.")
        if quotas.get("CPUS_ALL_REGIONS", 0) < 8:
            raise CloudError("No room for 8 CPUs in CPUS_ALL_REGIONS. No new VM attempted.")

    def inspect_existing(self):
        for vm in self.instances():
            if vm["name"] == self.args.name:
                if vm.get("labels", {}).get("capacity-watch") != self.state["watch_id"]:
                    raise CloudError("VM name already exists and belongs to another run. No VM changed.")
                return vm
            if vm.get("guestAccelerators") and vm["status"] != "TERMINATED":
                raise CloudError(f"Another GPU VM exists: {vm['name']}. No additional GPU attempted.")
        return None

    def create_command(self, zone):
        return ["compute", "instances", "create", self.args.name, f"--zone={zone}",
                "--machine-type=g2-standard-8", "--provisioning-model=STANDARD",
                "--maintenance-policy=TERMINATE", "--no-restart-on-failure", "--no-address",
                "--tags=fme-evaluation", "--image-family=common-cu129-ubuntu-2404-nvidia-580",
                "--image-project=deeplearning-platform-release", "--boot-disk-size=100GB",
                "--boot-disk-type=pd-balanced", f"--max-run-duration={self.args.hold_hours}h",
                "--instance-termination-action=STOP",
                f"--labels=capacity-watch={self.state['watch_id']},purpose=fme-evaluation", "--async"]

    def finish(self, vm):
        zone = vm["zone"].rsplit("/", 1)[-1]
        vm = self.cloud("compute", "instances", "describe", self.args.name, f"--zone={zone}")
        if vm.get("labels", {}).get("capacity-watch") != self.state["watch_id"]:
            raise CloudError("VM ownership label differs. No further allocations attempted.")
        scheduling = vm.get("scheduling", {})
        duration = scheduling.get("maxRunDuration", {})
        if (str(duration.get("seconds")) != str(self.args.hold_hours * 3600)
                or scheduling.get("instanceTerminationAction") != "STOP"):
            raise CloudError("VM exists but its automatic stop could not be verified; inspect scheduling immediately.")
        accelerators = vm.get("guestAccelerators", [])
        if (vm.get("machineType", "").rsplit("/", 1)[-1] != "g2-standard-8"
                or sum(a["acceleratorCount"] for a in accelerators) != 1
                or not all(a["acceleratorType"].endswith("/nvidia-l4") for a in accelerators)):
            raise CloudError("VM hardware differs from the requested single L4. No further allocation attempted.")
        if vm["status"] != "RUNNING":
            raise CloudError(f"Owned VM exists in {zone}, status={vm['status']}; not starting another VM.")
        base = [f"--project={self.args.project}", f"--configuration={self.args.configuration}"]
        record = {
            "acquired_at": self.state.get("acquired_at", now()), "project": self.args.project,
            "name": self.args.name, "zone": zone, "region": zone.rsplit("-", 1)[0],
            "status": vm["status"], "machine_type": "g2-standard-8", "gpu": "NVIDIA L4 24 GB",
            "scheduling": scheduling, "hold_hours": self.args.hold_hours,
            "ssh": shlex.join(["gcloud", "compute", "ssh", self.args.name, f"--zone={zone}", "--tunnel-through-iap", *base]),
            "stop": shlex.join(["gcloud", "compute", "instances", "stop", self.args.name, f"--zone={zone}", *base]),
            "note": "Private VM: use IAP SSH. The evaluation runner sets up temporary Cloud NAT for downloads. Stopping releases the GPU; boot disk remains billable.",
        }
        write_json(self.directory / "acquired.json", record)
        self.state.update(status="acquired", acquired_at=record["acquired_at"], zone=zone)
        self.state.pop("pending", None)
        self.save()
        log(f"ACQUIRED {self.args.name} in {zone}. GCP automatic STOP after {self.args.hold_hours}h verified.")
        log("Connection: " + record["ssh"])
        return record

    def settle_pending(self):
        pending = self.state["pending"]
        if "operation" not in pending:
            # A timeout/interruption before the operation ID arrived must NEVER
            # trigger a blind second create in another zone.
            vm = self.inspect_existing()
            if vm and vm["status"] == "RUNNING":
                return self.finish(vm)
            raise CloudError("Uncertain previous create; pending state retained. Inspect zonal insert operations and the VM before retrying. No new create sent.")
        while True:
            try:
                operation = self.cloud("compute", "operations", "describe", pending["operation"], f"--zone={pending['zone']}")
            except CloudError as exc:
                log(f"Operation read failed; holding pending state, retrying in 60s: {exc}")
                self.sleep(60)
                continue
            if operation["status"] != "DONE":
                self.sleep(10)
                continue
            errors = operation.get("error", {}).get("errors", [])
            if errors:
                message = json.dumps(errors)
                if any(code in message.upper() for code in CAPACITY):
                    if self.inspect_existing() is not None:
                        raise CloudError("Failed insert left a VM; inspect it before any further allocation.")
                    log(f"No capacity in {pending['zone']}: {message}")
                    self.state.pop("pending")
                    self.state["status"] = "searching"
                    self.save()
                    return None
                raise CloudError(f"Insert failed; state retained for review: {message}")
            return self.finish({"zone": pending["zone"]})

    def attempt(self, zone):
        if "pending" in self.state:
            raise CloudError("A create is pending; settle it before another attempt.")
        existing = self.inspect_existing()
        if existing:
            return self.finish(existing)
        self.ensure_quota()
        self.state["attempts"] += 1
        self.state["pending"] = {"zone": zone, "submitted_at": now()}
        self.state["status"] = "creating"
        self.save()  # Persist BEFORE sending a mutation.
        log(f"Attempt {self.state['attempts']}: allocating one L4 in {zone}.")
        try:
            result = self.cloud(*self.create_command(zone))
        except CloudError as exc:
            message = str(exc).upper()
            # Only explicit capacity/rate-limit rejections are safe to retry.
            # Timeouts, lost responses and unknown failures retain pending state.
            if any(code in message for code in (*CAPACITY, *RATE_LIMIT)):
                if self.inspect_existing() is not None:
                    raise CloudError("Create failed but VM exists. Pending state retained.") from exc
                self.state.pop("pending")
                self.state["status"] = "searching"
                self.save()
                log(f"Rejected in {zone}: {exc}")
                if any(code in message for code in RATE_LIMIT):
                    self.sleep(120)
                return None
            raise
        operation = result[0] if isinstance(result, list) else result
        if not isinstance(operation, dict) or not operation.get("name"):
            raise CloudError("No operation ID returned. Pending state retained; no further creates.")
        self.state["pending"]["operation"] = operation["name"]
        self.save()
        return self.settle_pending()

    def run(self):
        if "pending" in self.state:
            acquired = self.settle_pending()
            if acquired:
                return acquired
        existing = self.inspect_existing()
        if existing:
            return self.finish(existing)
        if self.state.get("status") == "acquired":
            raise CloudError("Previously acquired VM is gone. This watcher will not allocate another automatically.")
        self.ensure_quota()
        zones = self.discover_zones()
        if not zones:
            raise CloudError("No supported L4 zones with sufficient regional quota.")
        if not self.args.acquire:
            log(f"DRY RUN: {len(zones)} quota-eligible supported zones. Hardware support/quota does not prove capacity.")
            print(json.dumps({"zones": zones, "first_create": self.create_command(zones[0]),
                              "hold_hours": self.args.hold_hours}, indent=2))
            return None
        self.save()
        log(f"Searching {len(zones)} zones, one attempt every >= {self.args.interval}s; hold {self.args.hold_hours}h on success.")
        deadline = time.monotonic() + self.args.watch_hours * 3600
        while time.monotonic() < deadline:
            for zone in zones:
                if time.monotonic() >= deadline:
                    break
                acquired = self.attempt(zone)
                if acquired:
                    return acquired
                self.sleep(self.args.interval)
            zones = self.discover_zones()
            if not zones:
                raise CloudError("No eligible zones remain. No allocation pending.")
        self.state["status"] = "expired"
        self.save()
        log("Watch window expired without acquiring a VM.")
        return None


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="fme-final-project")
    parser.add_argument("--configuration", default="fme-final-project")
    parser.add_argument("--name", default="fme-eval-l4")
    parser.add_argument("--hold-hours", type=int, default=12)
    parser.add_argument("--watch-hours", type=float, default=24)
    parser.add_argument("--interval", type=int, default=30, help="Minimum seconds between allocation attempts (>=30).")
    parser.add_argument("--state-dir", default="runs/gpu-watch")
    parser.add_argument("--acquire", action="store_true", help="Actually allocate; otherwise read-only dry run.")
    args = parser.parse_args(argv)
    if not 1 <= args.hold_hours <= 2880 or args.watch_hours <= 0 or args.interval < 30:
        parser.error("Require 1..2880 hold hours, positive watch hours, and interval >=30 seconds.")
    return args


def main(argv=None):
    args = arguments(argv)
    directory = Path(args.state_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another watcher already owns this state directory.")
        write_json(directory / "process.json", {"pid": os.getpid(), "started_at": now()})
        try:
            Watcher(args).run()
        except (CloudError, ValueError, KeyboardInterrupt) as exc:
            log(f"STOPPED: {exc}. Inspect state.json before restarting; an allocated VM is NOT stopped by ending the watcher.")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
