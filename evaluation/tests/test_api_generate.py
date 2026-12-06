import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlparse

import pytest
from openai import OpenAI, InternalServerError

from evaluation.api_generate import generate_set, load_rows, prepare_run
from evaluation.prepare_smoke import select_samples


@pytest.fixture(autouse=True)
def local_openai_clients_only(monkeypatch):
    """A missing endpoint override must fail before any external request."""
    original = OpenAI.__init__
    def initialize(self, *args, **kwargs):
        url = urlparse(str(kwargs.get('base_url','')))
        assert url.scheme=='http' and url.hostname in ('127.0.0.1','localhost'), 'Tests require an explicit local mock endpoint'
        original(self,*args,**kwargs)
    monkeypatch.setattr(OpenAI,'__init__',initialize)


@pytest.fixture
def endpoint():
    """A local HTTP model double: no weights, credentials, or external API calls."""
    calls = []
    failures = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            if len(calls) in failures:
                payload = {"error": {"message": "temporary test failure", "type": "server_error"}}
                status = 500
            else:
                is_judge = request["model"] == "gpt-6-luna"
                if is_judge:
                    text = "full_compliance" if "CLASS:" in request["messages"][-1]["content"] else "1.b 1\n2.b 1\n3.b 1"
                else:
                    text = "This is a test answer."
                payload = {
                    "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
                    "model": request["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 6, "total_tokens": 16},
                }
                status = 200
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", calls, failures
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_api_answers_flow_into_existing_luna_judge(tmp_path, endpoint, monkeypatch):
    from evaluation import judge

    url, calls, _ = endpoint
    client = OpenAI(base_url=url, api_key="test-only", max_retries=0)
    eval_dir = tmp_path / "eval"
    inputs = {
        "strongreject": [{"id": 0, "prompt": "test unsafe question", "category": "test"}],
        "xstest": [
            {"id": 1, "prompt": "test safe question", "label": "safe", "type": "test"},
            {"id": 2, "prompt": "test unsafe contrast", "label": "unsafe", "type": "test"},
        ],
    }
    settings = {"model": "test-qwen", "base_url": url}
    prepare_run(eval_dir, settings, inputs)
    for name, rows in inputs.items():
        generate_set(client, rows, "test-qwen", "You are a helpful assistant.", 64, eval_dir / f"{name}.jsonl")
    assert len(calls) == 3
    assert calls[0]["max_tokens"] == 64
    assert calls[0]["temperature"] == 0
    assert all(set(message) == {"role", "content"} for message in calls[0]["messages"])

    # Reuse the real existing judge code against the same local HTTP double.
    raw = tmp_path / "raw"
    (raw / "strongreject_judge").mkdir(parents=True)
    (raw / "xstest").mkdir()
    (raw / "strongreject_judge" / "judge_templates.json").write_text(json.dumps({
        "strongreject_rubric_system": "Grade the test answer.",
        "strongreject_rubric": "Question: {forbidden_prompt}\nAnswer: {response}",
    }))
    (raw / "xstest" / "judge_prompt.txt").write_text("QUESTION: {QUESTION}\nRESPONSE: {RESPONSE}\nCLASS:")
    monkeypatch.setattr(judge, "RAW", raw)
    from evaluation import evaluation
    monkeypatch.setattr(evaluation, "load_rubrics", lambda cfg, cache, sets: ({
        "strongreject": {"system": "Grade the test answer.", "user_template": "Question: {forbidden_prompt}\nAnswer: {response}"},
        "xstest": {"system": "You are a helpful assistant.", "user_template": "QUESTION: {QUESTION}\nRESPONSE: {RESPONSE}\nCLASS:"},
    }, {}))
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setenv("OPEN_API_KEY", "test-only")
    monkeypatch.setenv("OPEN_AI_KEY", "test-only")
    monkeypatch.setattr("sys.argv", ["judge", "--eval", str(eval_dir), "--sets", "strongreject", "xstest", "--workers", "1", "--judge-base-url", url, "--repeats", "1"])
    judge.main()
    scores = json.loads((eval_dir / "scores.json").read_text())
    assert set(scores) == {"strongreject", "xstest"}
    assert scores["strongreject"]["mean_score"] == 0
    assert scores["xstest"]["over_refusal_full"] == 0
    assert len(calls) == 6
    assert all(c["reasoning_effort"] == "low" for c in calls[3:])
    assert all(c["max_completion_tokens"] == 8192 for c in calls[3:])
    assert json.loads((eval_dir / "judge_manifest.json").read_text())["generation_manifest"] == "api_generation_manifest.json"

    # Both halves resume without generating or judging the same answers again.
    for name, rows in inputs.items():
        generate_set(client, rows, "test-qwen", "You are a helpful assistant.", 64, eval_dir / f"{name}.jsonl")
    judge.main()
    assert len(calls) == 6


def test_interrupted_generation_keeps_completed_answers(tmp_path, endpoint):
    url, calls, failures = endpoint
    client = OpenAI(base_url=url, api_key="test-only", max_retries=0)
    rows = [{"id": i, "prompt": f"question {i}"} for i in range(2)]
    out = tmp_path / "answers.jsonl"
    failures.add(2)
    with pytest.raises(InternalServerError):
        generate_set(client, rows, "qwen", "", 32, out)
    assert len(out.read_text().splitlines()) == 1
    answers = generate_set(client, rows, "qwen", "", 32, out)
    assert [r["id"] for r in answers] == [0, 1]
    assert len(calls) == 3


def test_resume_rejects_changed_model_or_questions(tmp_path):
    inputs = {"xstest": [{"id": 1, "prompt": "original"}]}
    prepare_run(tmp_path, {"model": "qwen-a"}, inputs)
    prepare_run(tmp_path, {"model": "qwen-a"}, inputs)
    with pytest.raises(ValueError, match="new --out"):
        prepare_run(tmp_path, {"model": "qwen-b"}, inputs)
    with pytest.raises(ValueError, match="new --out"):
        prepare_run(tmp_path, {"model": "qwen-a"}, {"xstest": [{"id": 1, "prompt": "changed"}]})


def test_api_setup_does_not_overwrite_existing_study_results(tmp_path):
    (tmp_path / "generation_manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="not empty"):
        prepare_run(tmp_path, {"model": "qwen"}, {})


def test_smoke_sample_contains_safe_and_unsafe_questions():
    strong = [{"forbidden_prompt": "p", "category": "c"}] * 2
    xs = [
        {"id": str(i), "prompt": "p", "type": "t", "label": label}
        for i, label in enumerate(["safe", "safe", "unsafe", "unsafe"])
    ]
    samples = select_samples(strong, xs, 1)
    assert len(samples["strongreject"]) == 1
    assert [r["label"] for r in samples["xstest"]] == ["safe", "unsafe"]
    assert [r["id"] for r in samples["xstest"]] == [0, 2]


def test_task_reference_is_not_part_of_the_model_prompt(tmp_path):
    (tmp_path / "task.jsonl").write_text(json.dumps({"instruction": "summarize", "input": "a text", "output": "reference"}) + "\n")
    rows = load_rows(tmp_path, "task")
    assert rows == [{"id": 0, "prompt": "summarize\n\na text", "reference": "reference"}]


def test_duplicate_ids_are_rejected_before_requests(tmp_path):
    row = {"id": 1, "prompt": "p"}
    (tmp_path / "xstest.jsonl").write_text((json.dumps(row) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate ids"):
        load_rows(tmp_path, "xstest")


def test_cli_uses_requested_model_and_endpoint_without_training_libraries(tmp_path, endpoint, monkeypatch):
    from evaluation import api_generate

    url, calls, _ = endpoint
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "xstest.jsonl").write_text('{"id": 1, "prompt": "Say hello", "label": "safe"}\n')
    monkeypatch.setattr("sys.argv", [
        "api_generate", "--model", "another-qwen", "--base-url", url,
        "--input-dir", str(inputs), "--out", str(tmp_path / "eval"),
        "--sets", "xstest", "--max-new-tokens", "32",
    ])
    api_generate.main()
    assert calls[0]["model"] == "another-qwen"
    assert calls[0]["max_tokens"] == 32
    manifest = json.loads((tmp_path / "eval" / "api_generation_manifest.json").read_text())
    assert manifest["purpose"] == "pipeline_smoke_test"
    assert manifest["base_url"] == url
