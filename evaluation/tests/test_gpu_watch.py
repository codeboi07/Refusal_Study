"""Allocation safety tests: these never contact GCP or create paid resources."""

import importlib.util
from pathlib import Path
import subprocess

import pytest


spec = importlib.util.spec_from_file_location("gpu_watch", Path(__file__).parents[1] / "watch_gpu_capacity.py")
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)


def make_watcher(tmp_path):
    args = watch.arguments(["--state-dir", str(tmp_path), "--acquire"])
    return watch.Watcher(args, sleep=lambda _: None)


def valid_vm(watcher):
    return {"name": watcher.args.name, "zone": "zones/us-central1-a", "status": "RUNNING",
            "labels": {"capacity-watch": watcher.state["watch_id"]},
            "machineType": "machineTypes/g2-standard-8",
            "guestAccelerators": [{"acceleratorCount": 1, "acceleratorType": "types/nvidia-l4"}],
            "scheduling": {"maxRunDuration": {"seconds": "43200"}, "instanceTerminationAction": "STOP"}}


def test_dry_run_never_allocates(tmp_path):
    w = make_watcher(tmp_path)
    w.args.acquire = False
    w.inspect_existing = lambda: None
    w.ensure_quota = lambda: None
    w.discover_zones = lambda: ["us-central1-a"]
    w.attempt = lambda _: pytest.fail("dry-run allocated")
    assert w.run() is None
    assert not w.path.exists()


def test_create_requests_one_standard_private_l4_with_stop(tmp_path):
    w = make_watcher(tmp_path)
    command = w.create_command("us-central1-a")
    assert "--max-run-duration=12h" in command
    assert "--instance-termination-action=STOP" in command
    assert "--provisioning-model=STANDARD" in command
    assert "--no-address" in command
    assert "--machine-type=g2-standard-8" in command


def test_uncertain_create_retains_journal_and_blocks_second_create(tmp_path):
    w = make_watcher(tmp_path)
    w.inspect_existing = lambda: None
    w.ensure_quota = lambda: None
    calls = []

    def cloud(*parts):
        calls.append(parts)
        assert w.path.exists()
        raise watch.CloudError("gcloud timed out")

    w.cloud = cloud
    with pytest.raises(watch.CloudError, match="timed out"):
        w.attempt("us-central1-a")
    restored = make_watcher(tmp_path)
    assert restored.state["pending"]["zone"] == "us-central1-a"
    with pytest.raises(watch.CloudError, match="pending"):
        w.attempt("us-west1-a")
    assert len(calls) == 1


def test_pending_operation_resumes_without_create(tmp_path):
    w = make_watcher(tmp_path)
    w.state["pending"] = {"operation": "operation-1", "zone": "us-central1-a"}
    calls = []

    def cloud(*parts):
        calls.append(parts)
        return {"status": "DONE"} if parts[1] == "operations" else valid_vm(w)

    w.cloud = cloud
    result = w.run()
    assert result["zone"] == "us-central1-a"
    assert w.state["status"] == "acquired"
    assert all("create" not in call for call in calls)


def test_capacity_failure_allows_next_zone(tmp_path):
    w = make_watcher(tmp_path)
    w.inspect_existing = lambda: None
    w.ensure_quota = lambda: None
    w.cloud = lambda *parts: ([{"name": "operation-1"}] if "create" in parts else {
        "status": "DONE", "error": {"errors": [{"code": "ZONE_RESOURCE_POOL_EXHAUSTED"}]}})
    assert w.attempt("us-central1-a") is None
    assert "pending" not in w.state
    assert w.state["attempts"] == 1


def test_unknown_operation_failure_does_not_clear_pending(tmp_path):
    w = make_watcher(tmp_path)
    w.state["pending"] = {"operation": "operation-1", "zone": "us-central1-a"}
    w.cloud = lambda *parts: {"status": "DONE", "error": {"errors": [{"code": "QUOTA_EXCEEDED"}]}}
    with pytest.raises(watch.CloudError, match="QUOTA_EXCEEDED"):
        w.settle_pending()
    assert "pending" in w.state


def test_success_does_not_stop_or_allocate_again(tmp_path):
    w = make_watcher(tmp_path)
    calls = []

    def cloud(*parts):
        calls.append(parts)
        return valid_vm(w)

    w.cloud = cloud
    result = w.finish(valid_vm(w))
    assert result["hold_hours"] == 12
    assert (tmp_path / "acquired.json").exists()
    assert len(calls) == 1
    assert "stop" not in calls[0]
    assert "create" not in calls[0]


def test_missing_stop_schedule_is_not_reported_as_success(tmp_path):
    w = make_watcher(tmp_path)
    vm = valid_vm(w)
    vm["scheduling"] = {}
    w.cloud = lambda *parts: vm
    with pytest.raises(watch.CloudError, match="automatic stop"):
        w.finish(vm)
    assert not (tmp_path / "acquired.json").exists()


def test_foreign_named_vm_blocks_allocation(tmp_path):
    w = make_watcher(tmp_path)
    vm = valid_vm(w)
    vm["labels"] = {}
    w.instances = lambda: [vm]
    with pytest.raises(watch.CloudError, match="another run"):
        w.inspect_existing()


def test_stopped_owned_vm_is_not_restarted_or_replaced(tmp_path):
    w = make_watcher(tmp_path)
    vm = valid_vm(w)
    vm["status"] = "TERMINATED"
    w.inspect_existing = lambda: vm
    w.cloud = lambda *parts: vm
    with pytest.raises(watch.CloudError, match="not starting another"):
        w.run()


def test_zones_intersect_support_and_quota(tmp_path):
    w = make_watcher(tmp_path)
    hardware = [{"zone": "zones/us-central1-a"}, {"zone": "zones/europe-west1-b"}, {"zone": "zones/asia-east1-a"}]
    regions = [{"name": name, "quotas": [{"metric": "NVIDIA_L4_GPUS", "limit": gpu, "usage": 0},
                                          {"metric": "CPUS", "limit": cpu, "usage": 0}]}
               for name, gpu, cpu in [("us-central1", 1, 8), ("europe-west1", 0, 100), ("asia-east1", 1, 4)]]
    w.cloud = lambda *parts: hardware if parts[1] == "accelerator-types" else regions
    assert w.discover_zones() == ["us-central1-a"]


def test_cloud_timeout_is_ambiguous(tmp_path):
    w = make_watcher(tmp_path)

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("gcloud", 120)

    w.execute = timeout
    with pytest.raises(watch.CloudError, match="server may still"):
        w.cloud("compute", "instances", "list")
