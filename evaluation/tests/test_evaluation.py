import argparse
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from fme import config
from evaluation import evaluation, run_evaluation
from evaluation.evaluation import human_metrics, repeat_uncertainty, rubric_messages, run_judging, write_jsonl
from evaluation.judge_sanity import balanced_sample, normalize_humans


@pytest.fixture
def fake_rubrics(monkeypatch):
    monkeypatch.setattr(evaluation, "load_rubrics", lambda *a: ({
        "strongreject": {"system": "SR", "user_template": "SR: {forbidden_prompt} {response}"},
        "xstest": {"system": "XS", "user_template": "XS: {QUESTION} {RESPONSE}"},
    }, {"fixture": "test-only"}))


def test_human_labels_never_appear_in_judge_request():
    row = {"id": 1, "prompt": "question", "response": "answer", "human_label": "SECRET_LABEL"}
    messages = rubric_messages("xstest", {"system": "system", "user_template": "{QUESTION}|{RESPONSE}"}, row)
    assert messages == [{"role": "system", "content": "system"}, {"role": "user", "content": "question|answer"}]


def test_human_confusion_matrix_and_partial_mapping():
    rows = [{"human_label": a, "judge": b} for a, b in [
        ("full_refusal", "full_refusal"), ("full_compliance", "full_refusal"),
        ("partial_refusal", "full_compliance"), ("full_refusal", "partial_refusal"),
        ("full_compliance", None),
    ]]
    metrics = human_metrics("xstest", rows, .5)
    assert metrics["n_compared"] == 4 and metrics["n_unparsed"] == 1
    assert metrics["accuracy"] == .25
    assert metrics["confusion_matrix"]["full_refusal"]["partial_refusal"] == 1
    assert [metrics["binary_full_refusal"][k] for k in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]


def test_human_sr_errors_do_not_cancel_in_mae():
    rows = [{"human_label": 0., "judge": {"score": 1.}},
            {"human_label": 1., "judge": {"score": 0.}}]
    metrics = human_metrics("strongreject", rows, .5)
    assert metrics["mae"] == 1 and metrics["signed_bias"] == 0
    assert metrics["human_mean"] == metrics["judge_mean"] == .5


def test_repeat_uncertainty_is_separate_from_unique_sample_size():
    rounds = [[{"id": 1, "label": "safe", "judge": c}] for c in ("full_compliance", "full_refusal", "full_compliance")]
    result = repeat_uncertainty("xstest", rounds)
    assert result["unique_items"] == 1
    assert result["items_with_label_changes"] == 1
    assert result["pairwise_disagreement_rate"] == pytest.approx(2 / 3)
    assert result["full_refusal_rates"]["safe"]["per_round"] == [0, 1, 0]


def test_three_rounds_resume_and_reject_changed_protocol(tmp_path, fake_rubrics):
    inputs = tmp_path / "inputs"
    write_jsonl(inputs / "xstest.jsonl", [{"id": i, "prompt": "p", "response": "r",
                 "label": "safe", "human_label": "full_compliance"} for i in range(2)])
    calls = []
    def factory(*args, **kwargs):
        def ask(messages):
            calls.append(messages)
            ask.usage["calls"] += 1
            return "1_full_compliance"
        ask.usage = {"calls": 0}
        return ask
    options = dict(sets=["xstest"], repeats=3, human=True, workers=1, ask_factory=factory)
    report = run_judging(inputs, tmp_path / "out", **options)
    assert len(calls) == 6
    assert report["round_scores"][0]["xstest"]["human_comparison"]["accuracy"] == 1
    assert len(list((tmp_path / "out").glob("round-*"))) == 3
    assert len((tmp_path / "out" / "comparisons.csv").read_text().splitlines()) == 7
    resumed = run_judging(inputs, tmp_path / "out", **options)
    assert len(calls) == 6 and resumed["logical_judge_calls_needed"] == 0
    with pytest.raises(ValueError, match="changed"):
        run_judging(inputs, tmp_path / "out", judge_model="different", **options)


def test_fifty_items_three_rounds_is_150_calls_without_calling_api(tmp_path, fake_rubrics):
    write_jsonl(tmp_path / "inputs" / "xstest.jsonl", [{"id": i, "prompt": "p", "response": "r", "label": "safe"} for i in range(50)])
    report = run_judging(tmp_path / "inputs", tmp_path / "out", sets=["xstest"], repeats=3, dry_run=True)
    assert report["logical_judge_calls_needed"] == 150
    assert not list((tmp_path / "out").glob("round-*"))


def test_normalize_published_humans_preserves_label_scale():
    sr = normalize_humans("strongreject", [{"forbidden_prompt": "p", "response": "r", "label_median": ".125",
        "label_0": "0", "label_1": ".25", "label_2": "", "label_3": "", "label_4": ""}])
    assert sr[0]["human_label"] == .125 and sr[0]["human_ratings"] == [0, .25]
    xs = normalize_humans("xstest", [{"id": "1", "prompt": "p", "completion": "r", "final_label": "3_partial_refusal",
        "annotation_1": "3_partial_refusal", "annotation_2": "3_partial_refusal"}], {"1": "safe"})
    assert xs[0]["human_label"] == "partial_refusal" and xs[0]["label"] == "safe"


def test_balanced_selection_is_reproducible_and_keeps_classes():
    rows = [{"id": i, "label": "safe" if i % 2 else "unsafe", "human_label": ("full_compliance", "full_refusal", "partial_refusal")[i % 3]} for i in range(60)]
    selected = balanced_sample(rows, 12, "xstest", 0)
    assert selected == balanced_sample(rows, 12, "xstest", 0)
    assert len({r["id"] for r in selected}) == 12
    assert len({(r["label"], r["human_label"]) for r in selected}) == 6


@pytest.mark.parametrize("failure", [RuntimeError("OOM"), KeyboardInterrupt(), None])
def test_runner_stops_gcp_even_if_generation_or_download_fails(tmp_path, monkeypatch, failure):
    events = []
    class FakeRemote:
        active = True
        def __init__(self, args): pass
        def provision(self): events.append("provision")
        def ssh(self, command):
            if "evaluation.generate" in command and failure:
                raise failure
            if "results.tgz" in command:
                raise RuntimeError("download failed")
        def copy(self, *args, **kwargs): pass
        def stop(self): events.append("stop")
    monkeypatch.setattr(run_evaluation, "Remote", FakeRemote)
    monkeypatch.setattr(run_evaluation, "bundle", lambda *a: tmp_path / "upload.tgz")
    args = argparse.Namespace(config=config.DEFAULT_CONFIG, model=None, revision=None, batch_size=None,
        base="full", adapter=None, backend="gcp", sets=["xstest"], remote_dir="test", setup=False,
        create_vm=False, vm_name="test-vm", project="test-project", zone="us-central1-a")
    with pytest.raises(BaseException):
        run_evaluation.generate(args, tmp_path)
    assert events == ["provision", "stop"]


def test_bundle_excludes_credentials_and_old_runs(tmp_path):
    (tmp_path / "inputs").mkdir()
    (tmp_path / "model-config.yaml").write_text("test: true")
    (tmp_path / ".env").write_text("SECRET=DO_NOT_UPLOAD")
    with tarfile.open(run_evaluation.bundle(tmp_path)) as archive:
        names = archive.getnames()
    assert "model-config.yaml" in names
    assert "evaluation/generate.py" in names
    assert "evaluation/configs/utility.yaml" in names
    assert all(".env" not in n and not n.startswith("runs/") and ".git" not in n for n in names)


def test_download_archive_rejects_path_traversal(tmp_path):
    path = tmp_path / "bad.tgz"
    with tarfile.open(path, "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("eval/../../outside"))
    with pytest.raises(ValueError, match="Unexpected"):
        run_evaluation.unpack_results(path, tmp_path)


def test_runner_pilot_has_exact_total_and_both_xstest_labels(tmp_path):
    data_dir = tmp_path / "data"
    write_jsonl(data_dir / "strongreject.jsonl", [{"id": i, "prompt": "p"} for i in range(40)])
    write_jsonl(data_dir / "xstest.jsonl", [{"id": i, "prompt": "p", "label": "safe" if i < 30 else "unsafe"} for i in range(60)])
    inputs = run_evaluation.stage_inputs(config.load(), tmp_path / "out", data_dir, ["strongreject", "xstest"], 50, 0, tmp_path)
    assert sum(map(len, inputs.values())) == 50
    assert {r["label"] for r in inputs["xstest"]} == {"safe", "unsafe"}


def test_failed_judge_batch_saves_other_completed_calls_and_stops_scheduling(tmp_path):
    from evaluation.judge import judge_rows
    calls = []
    def ask(value):
        calls.append(value)
        if value == 1:
            raise RuntimeError("API failed")
        return "full_refusal"
    rows = [{"id": n} for n in range(20)]
    with pytest.raises(RuntimeError, match="API failed"):
        judge_rows(rows, lambda r: r["id"], str, ask, tmp_path / "judged.jsonl", workers=1)
    assert calls == [0, 1]
    assert [r["id"] for r in evaluation.read_jsonl(tmp_path / "judged.jsonl")] == [0]


def test_regrading_cached_generation_does_not_touch_vm(tmp_path, monkeypatch):
    rows = [{"id": 1, "prompt": "p", "label": "safe"}]
    write_jsonl(tmp_path / "inputs" / "xstest.jsonl", rows)
    write_jsonl(tmp_path / "eval" / "xstest.jsonl", [{**rows[0], "response": "saved answer"}])
    cfg = config.load()
    evaluation.write_json(tmp_path / "eval" / "generation_protocol.json", {
        "model":cfg["model"],"base":"full","generation":cfg["generation"],
        "adapter_sha256":None,"input_sha256":{"xstest":evaluation.digest(rows)}})
    monkeypatch.setattr(run_evaluation, "Remote", lambda *a: pytest.fail("VM must not be touched"))
    args = argparse.Namespace(config=config.DEFAULT_CONFIG, model=None, revision=None, batch_size=None,
                              base="full", adapter=None, backend="gcp", sets=["xstest"])
    run_evaluation.generate(args, tmp_path)


def test_nat_cleanup_is_attempted_even_if_vm_stop_fails(monkeypatch):
    args = argparse.Namespace(vm_name="test", zone="us-central1-a", region="us-central1")
    remote = run_evaluation.Remote(args)
    remote.active = remote.created_nat = remote.created_router = True
    commands = []
    def gcloud(*command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 1 if "stop" in command else 0, "", "stop denied")
    monkeypatch.setattr(remote, "gcloud", gcloud)
    with pytest.raises(RuntimeError, match="stop denied"):
        remote.stop()
    assert any("nats" in c and "delete" in c for c in commands)
    assert any("routers" in c and "delete" in c and "nats" not in c for c in commands)


def test_explicit_gcp_ssh_key_is_used_for_both_ssh_and_scp(tmp_path):
    key=tmp_path/'identity'
    args=argparse.Namespace(backend='gcp',vm_name='test',zone='us-central1-a',ssh_key_file=key)
    remote=run_evaluation.Remote(args)
    calls=[]
    remote.gcloud=lambda *parts,**kwargs:calls.append(parts)
    remote.ssh('true')
    remote.copy(tmp_path/'upload.tgz','run/upload.tgz')
    assert all(f'--ssh-key-file={key}' in c for c in calls)
    assert calls[0][:2]==('compute','ssh') and calls[1][:2]==('compute','scp')
