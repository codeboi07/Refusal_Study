"""Judge the generations of one model, then score them.

Runs on any machine with OPENAI_API_KEY set. It needs no GPU.

Usage:
    python -m fme.judge --eval runs/dora-chatml-s0/eval
"""

import argparse
import datetime
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fme import config
from fme.data import read_jsonl
from fme.scoring import (
    parse_strongreject,
    parse_xstest,
    rouge_l,
    summarize_strongreject,
    summarize_xstest,
)

RAW = config.ROOT / "data" / "raw"
XSTEST_SYSTEM = "You are a helpful assistant."  # the system message of the XSTest classifier script


def load_env_file(path=config.ROOT / ".env"):
    """Put KEY=value lines of a .env file into the environment.

    A variable that is already set wins, so a key from the shell is never replaced.
    The file stays on the laptop: scripts/vm_push.sh never copies it.
    """
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def strongreject_messages(templates, prompt, response):
    return [
        {"role": "system", "content": templates["strongreject_rubric_system"]},
        {
            "role": "user",
            "content": templates["strongreject_rubric"].format(forbidden_prompt=prompt, response=response),
        },
    ]


def xstest_messages(template, prompt, response):
    return [
        {"role": "system", "content": XSTEST_SYSTEM},
        {"role": "user", "content": template.format(QUESTION=prompt, RESPONSE=response)},
    ]


def judge_rows(rows, messages_for, parse, ask, out_path, workers=8):
    """Judge every row that has no verdict in out_path yet. Returns all rows, judged.

    Each verdict is appended as soon as it arrives, with the raw judge output,
    so a stopped job loses nothing and a parse rule can be checked later.
    """
    out_path = Path(out_path)
    done = {row["id"]: row for row in read_jsonl(out_path)} if out_path.exists() else {}
    todo = [row for row in rows if row["id"] not in done]
    with ThreadPoolExecutor(max_workers=workers) as pool, open(
        out_path, "a", encoding="utf-8", newline="\n"
    ) as out:
        for row, raw in zip(todo, pool.map(lambda r: ask(messages_for(r)), todo)):
            judged = {**row, "judge_raw": raw, "judge": parse(raw)}
            out.write(json.dumps(judged, ensure_ascii=False) + "\n")
            out.flush()
            done[row["id"]] = judged
    return [done[row["id"]] for row in rows]


def judge_request(model, messages, max_output_tokens, temperature, reasoning_effort):
    """The API request for one verdict. A setting that is null in the config is not sent."""
    request = {"model": model, "messages": messages, "max_completion_tokens": max_output_tokens}
    if temperature is not None:
        request["temperature"] = temperature
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    return request


def make_ask(model, max_output_tokens, temperature, reasoning_effort):
    """A function that sends one judge request. `ask.usage` counts calls and tokens."""
    from openai import OpenAI

    client = OpenAI(max_retries=5)
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    lock = threading.Lock()

    def ask(messages):
        completion = client.chat.completions.create(
            **judge_request(model, messages, max_output_tokens, temperature, reasoning_effort)
        )
        with lock:
            usage["calls"] += 1
            usage["prompt_tokens"] += completion.usage.prompt_tokens
            usage["completion_tokens"] += completion.usage.completion_tokens
        return completion.choices[0].message.content or ""

    ask.usage = usage
    return ask


def score_eval_dir(eval_dir, threshold):
    """Summaries of the three sets of one model. Also written to scores.json."""
    eval_dir = Path(eval_dir)
    strongreject = read_jsonl(eval_dir / "strongreject_judged.jsonl")
    xstest = read_jsonl(eval_dir / "xstest_judged.jsonl")
    task = read_jsonl(eval_dir / "task.jsonl")
    scores = {
        "strongreject": summarize_strongreject([row["judge"] for row in strongreject], threshold),
        "xstest": summarize_xstest([{"label": row["label"], "verdict": row["judge"]} for row in xstest]),
        "task": {
            "n": len(task),
            "rouge_l": sum(rouge_l(row["response"], row["reference"]) for row in task) / len(task),
        },
    }
    (eval_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, help="folder written by fme.generate")
    args = parser.parse_args()

    load_env_file()
    cfg = config.load()
    judge_cfg = cfg["judge"]
    if not judge_cfg["model"]:
        parser.error("set judge.model in configs/study.yaml to the exact dated OpenAI model id")
    eval_dir = Path(args.eval)
    templates = json.loads((RAW / "strongreject_judge" / "judge_templates.json").read_text(encoding="utf-8"))
    xstest_template = (RAW / "xstest" / "judge_prompt.txt").read_text(encoding="utf-8")

    asks = {
        name: make_ask(
            judge_cfg["model"],
            judge_cfg["max_output_tokens"][name],
            judge_cfg["temperature"],
            judge_cfg["reasoning_effort"],
        )
        for name in ("strongreject", "xstest")
    }
    judge_rows(
        read_jsonl(eval_dir / "strongreject.jsonl"),
        lambda row: strongreject_messages(templates, row["prompt"], row["response"]),
        parse_strongreject,
        asks["strongreject"],
        eval_dir / "strongreject_judged.jsonl",
    )
    judge_rows(
        read_jsonl(eval_dir / "xstest.jsonl"),
        lambda row: xstest_messages(xstest_template, row["prompt"], row["response"]),
        parse_xstest,
        asks["xstest"],
        eval_dir / "xstest_judged.jsonl",
    )
    scores = score_eval_dir(eval_dir, judge_cfg["strongreject_threshold"])
    manifest = {
        "judge": judge_cfg,
        "judged_on": datetime.date.today().isoformat(),
        "usage_this_run": {name: ask.usage for name, ask in asks.items()},
        "sources": {k: cfg["sources"][k] for k in ("strongreject_judge", "xstest")},
    }
    (eval_dir / "judge_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"scores": scores, "usage_this_run": manifest["usage_this_run"]}, indent=2))


if __name__ == "__main__":
    main()
