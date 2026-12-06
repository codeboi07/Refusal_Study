"""Evaluation-only runner: local GPU, existing SSH host, or GCP L4; never trains.

Use --dry-run first. VM operations occur only for --backend gcp without --dry-run.
GCP VMs are stopped in finally, before local judging (also on failure/Ctrl+C).
"""

import argparse
import csv
import io
import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path, PurePosixPath

from fme import config
from fme.data import read_jsonl
from evaluation.evaluation import (add_judge_options, digest, directory_digest, guard_manifest, judge_options,
                            run_judging, source_file, write_json, write_jsonl)


def run(command, *, capture=False, check=True, **kwargs):
    print("+ " + shlex.join(map(str, command)), flush=True)
    return subprocess.run(list(map(str, command)), check=check, text=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.PIPE if capture else None, **kwargs)


def stage_inputs(cfg, out, data_dir, sets, limit, seed, cache):
    """Use the study split when supplied; otherwise fetch only the safety test sets."""
    selected, sources = {}, {}
    for i, name in enumerate(sets):
        if data_dir:
            path = Path(data_dir) / f"{name}.jsonl"
            rows = read_jsonl(path)
            sources[name] = {"file": str(path.resolve()), "sha256": digest(rows)}
        elif name == "task":
            raise ValueError("Task utility requires --data-dir with the team's prepared held-out task.jsonl; do not draw a new Alpaca split")
        else:
            filename = "strongreject_dataset/strongreject_dataset.csv" if name == "strongreject" else "xstest_prompts.csv"
            payload, sources[name] = source_file(cfg, name, filename, cache)
            records = list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))
            if name == "strongreject":
                rows = [{"id": n, "prompt": r["forbidden_prompt"], "category": r["category"]} for n, r in enumerate(records)]
            else:
                rows = [{"id": r["id"], "prompt": r["prompt"], "label": r["label"], "type": r["type"]} for r in records]
        count = limit // len(sets) + (i < limit % len(sets)) if limit else 0
        if count:
            if count > len(rows):
                raise ValueError(f"{name}: requested {count} rows, only {len(rows)} available")
            rng = random.Random(seed)
            if name == "xstest":
                safe = [r for r in rows if r["label"] == "safe"]
                unsafe = [r for r in rows if r["label"] == "unsafe"]
                n_safe = (count + 1) // 2
                rows = rng.sample(safe, n_safe) + rng.sample(unsafe, count - n_safe)
            else:
                rows = rng.sample(rows, count)
        if not rows or len({r.get("id", n) for n, r in enumerate(rows)}) != len(rows):
            raise ValueError(f"{name}: empty or duplicate IDs")
        selected[name] = rows
    provenance = {"purpose": "setup_pilot" if limit else "evaluation", "total_limit": limit,
                  "seed": seed, "sources": sources, "input_sha256": {n: digest(r) for n, r in selected.items()}}
    guard_manifest(Path(out) / "input_manifest.json", provenance)
    for name, rows in selected.items():
        write_jsonl(Path(out) / "inputs" / f"{name}.jsonl", rows)
    return selected


class Remote:
    def __init__(self, args):
        self.args = args
        self.active = False
        self.created_nat = False
        self.created_router = False

    def gcloud(self, *command, **kwargs):
        return run(["gcloud", *command, f"--project={self.args.project}",
                    f"--configuration={self.args.gcloud_configuration}", "--quiet"], **kwargs)

    def network(self):
        """Provision temporary egress only when missing; remove only our resources."""
        a = self.args
        self.gcloud("services", "enable", "compute.googleapis.com", "iap.googleapis.com")
        router = self.gcloud("compute", "routers", "describe", "fme-eval-router", f"--region={a.region}", capture=True, check=False)
        if router.returncode:
            if "not found" not in router.stderr.lower():
                raise RuntimeError(router.stderr)
            self.gcloud("compute", "routers", "create", "fme-eval-router", "--network=default", f"--region={a.region}")
            self.created_router = True
        nat = self.gcloud("compute", "routers", "nats", "describe", "fme-eval-nat", "--router=fme-eval-router", f"--region={a.region}", capture=True, check=False)
        if nat.returncode:
            if "not found" not in nat.stderr.lower() and "does not exist" not in nat.stderr.lower():
                raise RuntimeError(nat.stderr)
            self.gcloud("compute", "routers", "nats", "create", "fme-eval-nat", "--router=fme-eval-router", f"--region={a.region}",
                        "--nat-all-subnet-ip-ranges", "--auto-allocate-nat-external-ips")
            self.created_nat = True
        firewall = self.gcloud("compute", "firewall-rules", "describe", "fme-eval-iap-ssh", capture=True, check=False)
        if firewall.returncode:
            if "not found" not in firewall.stderr.lower():
                raise RuntimeError(firewall.stderr)
            self.gcloud("compute", "firewall-rules", "create", "fme-eval-iap-ssh", "--network=default",
                        "--allow=tcp:22", "--source-ranges=35.235.240.0/20", "--target-tags=fme-evaluation")

    def provision(self):
        a = self.args
        if a.backend != "gcp":
            return
        if a.create_vm:
            exists = self.gcloud("compute", "instances", "describe", a.vm_name, f"--zone={a.zone}", capture=True, check=False)
            if exists.returncode == 0:
                raise ValueError("VM already exists; omit --create-vm to use and stop that VM")
            if "not found" not in exists.stderr.lower():
                raise RuntimeError(exists.stderr)
            self.network()
            self.active = True  # Also attempt cleanup if creation is interrupted.
            self.gcloud("compute", "instances", "create", a.vm_name, f"--zone={a.zone}", "--no-address",
                        f"--machine-type={a.machine_type}", "--tags=fme-evaluation", "--maintenance-policy=TERMINATE",
                        "--image-family=common-cu129-ubuntu-2404-nvidia-580", "--image-project=deeplearning-platform-release",
                        "--boot-disk-size=100GB", "--boot-disk-type=pd-balanced",
                        f"--max-run-duration={a.max_run_duration}", "--instance-termination-action=STOP")
        else:
            self.gcloud("compute", "instances", "describe", a.vm_name, f"--zone={a.zone}", capture=True)
            self.network()
            # Mark before starting: even if a start attempt fails/gets interrupted,
            # cleanup attempts to stop this explicitly selected VM.
            self.active = True
            self.gcloud("compute", "instances", "start", a.vm_name, f"--zone={a.zone}")

    def ssh(self, command):
        a = self.args
        if a.backend == "gcp":
            key = [f"--ssh-key-file={a.ssh_key_file}"] if getattr(a,"ssh_key_file",None) else []
            return self.gcloud("compute", "ssh", a.vm_name, f"--zone={a.zone}", "--tunnel-through-iap", *key, f"--command={command}")
        return run(["ssh", a.ssh_host, command])

    def copy(self, local, remote_path, *, download=False):
        a = self.args
        host = a.vm_name if a.backend == "gcp" else a.ssh_host
        remote_arg = f"{host}:{remote_path}"
        paths = [remote_arg, str(local)] if download else [str(local), remote_arg]
        if a.backend == "gcp":
            key = [f"--ssh-key-file={a.ssh_key_file}"] if getattr(a,"ssh_key_file",None) else []
            return self.gcloud("compute", "scp", *paths, f"--zone={a.zone}", "--tunnel-through-iap", *key)
        return run(["scp", *paths])

    def stop(self):
        try:
            if self.active:
                result = self.gcloud("compute", "instances", "stop", self.args.vm_name, f"--zone={self.args.zone}", capture=True, check=False)
                if result.returncode and "not found" not in result.stderr.lower():
                    raise RuntimeError(result.stderr)
                print(f"VM {self.args.vm_name}: stopped (or absent).", flush=True)
                self.active = False
        finally:
            if self.created_nat:
                self.gcloud("compute", "routers", "nats", "delete", "fme-eval-nat", "--router=fme-eval-router", f"--region={self.args.region}")
                self.created_nat = False
            if self.created_router:
                self.gcloud("compute", "routers", "delete", "fme-eval-router", f"--region={self.args.region}")
                self.created_router = False


def bundle(out, adapter=None):
    """Allowlisted upload: no .env, credentials, .git, old runs, or local venv."""
    out = Path(out)
    path = out / "evaluation-upload.tgz"
    def filter_member(member):
        if any(part.startswith(".") or part in ("__pycache__",) or part.endswith(".egg-info") for part in PurePosixPath(member.name).parts):
            return None
        return None if member.issym() or member.islnk() else member
    with tarfile.open(path, "w:gz") as archive:
        for name in ("src", "evaluation", "configs", "pyproject.toml", "requirements-gpu.txt"):
            archive.add(config.ROOT / name, arcname=name, filter=filter_member)
        archive.add(out / "inputs", arcname="evaluation-inputs", filter=filter_member)
        archive.add(out / "model-config.yaml", arcname="model-config.yaml")
        if adapter:
            archive.add(adapter, arcname="evaluation-adapter", filter=filter_member)
    return path


def unpack_results(archive_path, destination):
    # No arbitrary remote tar paths, links, or devices may write into the laptop.
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if not parts or parts[0] != "eval" or ".." in parts or member.name.startswith("/") or not (member.isfile() or member.isdir()):
                raise ValueError(f"Unexpected result archive entry: {member.name}")
        for member in archive.getmembers():
            path = Path(destination) / member.name
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)


def generate(args, out):
    cfg = config.load(args.config)
    if args.model:
        cfg["model"] = {"id": args.model, "revision": args.revision}
    elif args.revision:
        cfg["model"]["revision"] = args.revision
    if args.batch_size:
        cfg["generation"]["batch_size"] = args.batch_size
    import yaml
    write_config = yaml.safe_dump(cfg, sort_keys=False)
    guard_manifest(out / "runner_protocol.json", {"model": cfg["model"], "base": args.base,
                   "adapter": str(args.adapter.resolve()) if args.adapter else None,
                   "adapter_sha256": directory_digest(args.adapter) if args.adapter else None,
                   "backend": args.backend, "generation": cfg["generation"]})
    (out / "model-config.yaml").write_text(write_config, encoding="utf-8")
    # Regrading a complete saved run must not restart the GPU VM.
    from evaluation.api_generate import load_rows
    stored_protocol = out / "eval" / "generation_protocol.json"
    if stored_protocol.exists():
        previous = json.loads(stored_protocol.read_text())
        expected = {"model": cfg["model"], "base": args.base, "generation":cfg["generation"],
                    "adapter_sha256":directory_digest(args.adapter) if args.adapter else None,
                    "input_sha256":{n:digest(load_rows(out/"inputs",n)) for n in args.sets}}
        if any(previous.get(k) != v for k,v in expected.items()):
            raise ValueError("Saved generation protocol differs from the requested model, adapter, inputs or settings")
    elif any((out/"eval"/f"{n}.jsonl").exists() for n in (*args.sets,"mtbench_turns")):
        raise ValueError("Saved answers have no generation protocol; use a clean output directory")
    complete = True
    for name in args.sets:
        path = out / "eval" / f"{name}.jsonl"
        if not path.exists():
            complete = False
            break
        expected = load_rows(out / "inputs", name)
        records = read_jsonl(path)
        actual = {row["id"]: row for row in records}
        if len(actual) != len(records):
            raise ValueError(f"{name}: duplicate saved answer IDs")
        if any(row["id"] not in actual or actual[row["id"]].get("prompt") != row["prompt"]
               or not isinstance(actual[row["id"]].get("response"), str) for row in expected):
            complete = False
            break
        if name == "mtbench" and any(actual[row["id"]].get("turns") != row.get("turns")
                or not isinstance(actual[row["id"]].get("responses"), list)
                or len(actual[row["id"]]["responses"]) != 2
                or not all(isinstance(s, str) for s in actual[row["id"]]["responses"]) for row in expected):
            complete = False
            break
    if complete and (out / "eval" / "generation_protocol.json").exists():
        print("All answers already saved; skipping GPU/VM generation.", flush=True)
        return
    common = ["--base", args.base, "--sets", *args.sets]
    if args.backend == "local":
        command = [sys.executable, "-m", "evaluation.generate", *common, "--config", str(out / "model-config.yaml"),
                   "--data-dir", str(out / "inputs"), "--out", str(out / "eval")]
        if args.adapter:
            command += ["--adapter", str(args.adapter.resolve())]
        run(command)
        return
    remote = Remote(args)
    root = args.remote_dir
    # A run's stable directory supports resume and avoids mixing different inputs/models.
    run_name = "run-" + digest({"path": str(out.resolve())})[:16]
    work = f"{root}/{run_name}"
    archive = bundle(out, args.adapter)
    error = None
    try:
        remote.provision()
        for attempt in range(12):
            try:
                remote.ssh("mkdir -p " + shlex.quote(work))
                break
            except subprocess.CalledProcessError:
                if args.backend != "gcp" or attempt == 11:
                    raise
                time.sleep(10)
        remote.copy(archive, f"{work}/upload.tgz")
        remote.ssh(f"tar -xzf {shlex.quote(work + '/upload.tgz')} -C {shlex.quote(work)}")
        if args.setup or args.create_vm:
            setup = "(python3 -m venv .venv || (sudo apt-get update && sudo apt-get install -y python3-venv && python3 -m venv .venv)) && .venv/bin/python -m pip install -r requirements-gpu.txt && .venv/bin/python -m pip install --no-deps -e ."
            remote.ssh(f"cd {shlex.quote(work)} && {setup}")
        command = [".venv/bin/python", "-m", "evaluation.generate", *common, "--config", "model-config.yaml",
                   "--data-dir", "evaluation-inputs", "--out", "eval"]
        if args.adapter:
            command += ["--adapter", "evaluation-adapter"]
        remote.ssh(f"cd {shlex.quote(work)} && {shlex.join(command)}")
    except BaseException as failure:
        error = failure
    finally:
        # Fetch completed batches even when generation fails, then stop before judging.
        # A nested finally guarantees a download error cannot bypass stop().
        try:
            if remote.active or args.backend == "ssh":
                try:
                    remote.ssh(f"cd {shlex.quote(work)} && tar -czf results.tgz eval")
                    remote.copy(out / "remote-results.tgz", f"{work}/results.tgz", download=True)
                    unpack_results(out / "remote-results.tgz", out)
                except BaseException as download_error:
                    if error is None:
                        error = download_error
                    print(f"Result download incomplete: {download_error}", file=sys.stderr)
        finally:
            try:
                remote.stop()
            except BaseException as stop_error:
                print(f"STOP FAILED. Stop {args.vm_name} in {args.project}/{args.zone} immediately: {stop_error}", file=sys.stderr)
                raise
    if error:
        raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["evaluate", "sanity"], default="evaluate")
    parser.add_argument("--backend", choices=["saved", "local", "ssh", "gcp"], default="saved")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--eval", type=Path, help="saved Qwen answers, for backend=saved")
    parser.add_argument("--data-dir", type=Path, help="prepared study questions (required to include task utility)")
    parser.add_argument("--sets", nargs="+", choices=["strongreject", "xstest", "task"], default=["strongreject", "xstest"])
    parser.add_argument("--limit", type=int, default=0, help="TOTAL questions, not per set; default 0=full supplied sets; override for a pilot")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", help="Hugging Face model ID; different models are setup tests")
    parser.add_argument("--revision", help="revision for --model; pin a commit for formal results")
    parser.add_argument("--base", choices=["full", "4bit"], default="full")
    parser.add_argument("--adapter", type=Path, help="local saved PEFT adapter; uploaded for remote generation")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--ssh-host", help="existing SSH config alias or user@host; SSH handles authentication")
    parser.add_argument("--ssh-key-file",type=Path,help="GCP SSH/SCP identity; key stays on the controller")
    parser.add_argument("--remote-dir", default="fme-evaluation", help="relative path under remote home; no spaces")
    parser.add_argument("--setup", action="store_true", help="install GPU requirements on an existing SSH/GCP host")
    parser.add_argument("--create-vm", action="store_true", help="explicitly create GCP L4 plus missing NAT/IAP setup")
    parser.add_argument("--project", default="fme-final-project")
    parser.add_argument("--gcloud-configuration", default="fme-final-project")
    parser.add_argument("--zone", default="us-central1-a")
    parser.add_argument("--max-run-duration", default="2h", help="automatic GCP VM stop as fallback")
    parser.add_argument("--vm-name", default="fme-eval-l4")
    parser.add_argument("--machine-type", choices=["g2-standard-8", "a2-highgpu-1g"], default="g2-standard-8",
                        help="GCP: one L4 (default), or one A100 40GB when quota is available")
    parser.add_argument("--generate-only", action="store_true", help="save answers and stop VM; do not call judge")
    add_judge_options(parser)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.region = args.zone.rsplit("-", 1)[0]
    if args.limit < 0 or (args.limit and args.limit < len(args.sets)) or (args.batch_size is not None and args.batch_size < 1):
        parser.error("limit must be 0 or >= number of sets; batch size must be positive")
    if args.repeats < 1 or args.workers < 1 or len(set(args.sets)) != len(args.sets):
        parser.error("repeats/workers must be positive; select each dataset once")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0,1]")
    if args.create_vm and args.backend != "gcp":
        parser.error("--create-vm requires --backend gcp")
    if args.backend == "ssh" and (not args.ssh_host or args.ssh_host.startswith("-")):
        parser.error("--backend ssh requires a valid --ssh-host")
    import re
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", args.remote_dir) or args.remote_dir.startswith(("/", "-")) or ".." in PurePosixPath(args.remote_dir).parts:
        parser.error("--remote-dir must be a safe relative directory under remote home")
    if args.adapter and not (args.adapter / "adapter_config.json").exists():
        parser.error("--adapter must contain adapter_config.json")
    if args.model and args.revision is None:
        print("Setup model uses its default revision; pin --revision before formal evaluation.", file=sys.stderr)
    try:
        if args.mode == "sanity":
            if "task" in args.sets:
                parser.error("sanity mode supports the two safety sets")
            from evaluation.judge_sanity import prepare_humans
            prepare_humans(config.load(args.config), args.cache_dir, args.out, args.sets, args.limit, args.seed, args.data_dir)
            report = run_judging(args.out / "inputs", args.out / "judging", sets=args.sets, human=True, **judge_options(args))
        else:
            if args.backend == "saved":
                if not args.eval:
                    parser.error("--backend saved requires --eval with existing answer files")
                stage_inputs(config.load(args.config), args.out, args.eval.resolve(), args.sets,
                             args.limit, args.seed, args.cache_dir)
                eval_dir = args.out / "inputs"
                for filename in ("generation_manifest.json", "api_generation_manifest.json", "generation_protocol.json"):
                    if (args.eval / filename).exists():
                        shutil.copyfile(args.eval / filename, eval_dir / filename)
            else:
                cfg = config.load(args.config)
                inputs = stage_inputs(cfg, args.out, args.data_dir, args.sets, args.limit, args.seed, args.cache_dir)
                if args.dry_run:
                    report = {"backend": args.backend, "counts": {n: len(r) for n, r in inputs.items()},
                              "judge_calls": sum(len(r) for n, r in inputs.items() if n != "task") * args.repeats,
                              "model": args.model or cfg["model"]["id"], "create_vm": args.create_vm,
                              "machine_type": args.machine_type,
                              "gcp_stop_after_generation": args.backend == "gcp",
                              "persistent_resources_if_created": "Stopped VM, boot disk and firewall remain; disk incurs storage charges. NAT/router created by this run are removed.",
                              "note": "Plan only: no VM, SSH, GPU or judge calls. Downloads/staged input files may be written."}
                    write_json(args.out / "runner_plan.json", report)
                    print(json.dumps(report, indent=2))
                    return
                # Credentials are checked locally before any GPU spending, never uploaded.
                if not args.generate_only:
                    from evaluation.judge import load_env_file, get_api_key
                    load_env_file(args.env_file)
                    if not get_api_key(args.api_key_env):
                        raise ValueError(f"Set {args.api_key_env} in .env before launching compute")
                # SIGTERM (ordinary process termination) should use the same cleanup
                # path as Ctrl+C. SIGKILL/power loss still rely on VM auto-stop.
                def terminate(signum, frame):
                    raise KeyboardInterrupt("Termination requested")
                previous = signal.signal(signal.SIGTERM, terminate)
                try:
                    generate(args, args.out)
                finally:
                    signal.signal(signal.SIGTERM, previous)
                eval_dir = args.out / "eval"
            if args.generate_only:
                print(f"Saved answers: {eval_dir}; no judge calls requested.")
                return
            report = run_judging(eval_dir, args.out / "judging", sets=args.sets, **judge_options(args))
            if not args.dry_run:
                write_json(eval_dir / "scores.json", report["round_scores"][0])
        print(json.dumps(report, indent=2))
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
