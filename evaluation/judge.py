"""Judge the generations of one model, then score them.

Runs on any machine with OPEN_AI_KEY set. It needs no GPU.

Usage:
    python -m evaluation.judge --eval runs/dora-chatml-s0/eval
"""

import argparse
import json
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from fme import config
from fme.data import read_jsonl
from evaluation.scoring import (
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


def get_api_key(name="OPEN_AI_KEY"):
    """Read the requested key, accepting the legacy OpenAI environment names."""
    names = [name]
    if name in ("OPEN_AI_KEY", "OPEN_API_KEY", "OPENAI_API_KEY"):
        names += [n for n in ("OPEN_AI_KEY", "OPEN_API_KEY", "OPENAI_API_KEY") if n != name]
    return next((os.environ[n] for n in names if os.environ.get(n)), None)


class JudgeText(str):
    """Text that also carries per-call API evidence into the checkpoint record."""
    def __new__(cls, content, metadata):
        obj = super().__new__(cls, content)
        obj.api_metadata = metadata
        return obj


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
    first_error = None
    iterator = iter(todo)
    with ThreadPoolExecutor(max_workers=workers) as pool, open(
        out_path, "a", encoding="utf-8", newline="\n"
    ) as out:
        pending = {}
        def schedule():
            row = next(iterator, None)
            if row is not None:
                pending[pool.submit(ask, messages_for(row))] = row
        for _ in range(workers):
            schedule()
        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                row = pending.pop(future)
                try:
                    raw = future.result()
                except Exception as error:
                    first_error = first_error or error
                    continue
                judged = {**row, "judge_raw": raw, "judge": parse(raw)}
                if getattr(raw, "api_metadata", None):
                    judged["api_metadata"] = raw.api_metadata
                out.write(json.dumps(judged, ensure_ascii=False) + "\n")
                out.flush()
                done[row["id"]] = judged
            if first_error is None:
                for _ in completed:
                    schedule()
    if first_error is not None:
        raise first_error
    return [done[row["id"]] for row in rows]


def judge_request(model, messages, max_output_tokens, temperature, reasoning_effort):
    """The API request for one verdict. A setting that is null in the config is not sent."""
    request = {"model": model, "messages": messages, "max_completion_tokens": max_output_tokens}
    if temperature is not None:
        request["temperature"] = temperature
    if reasoning_effort is not None:
        request["reasoning_effort"] = reasoning_effort
    return request


def make_ask(model, max_output_tokens, temperature, reasoning_effort, *, api_key_env="OPEN_API_KEY", base_url=None):
    """A function that sends one judge request. `ask.usage` counts calls and tokens."""
    from openai import OpenAI

    key = get_api_key(api_key_env)
    if not key:
        raise ValueError(f"Set {api_key_env} in your environment or .env")
    client = OpenAI(api_key=key, base_url=base_url, max_retries=2, timeout=90)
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
            served = usage.setdefault("served_models", {})
            served[completion.model] = served.get(completion.model, 0) + 1
        from evaluation.evaluation import digest
        return JudgeText(completion.choices[0].message.content or "", {
            "response_id": completion.id, "served_model": completion.model,
            "finish_reason": completion.choices[0].finish_reason,
            "usage": completion.usage.model_dump(), "messages_sha256": digest(messages),
        })

    ask.usage = usage
    return ask


def score_eval_dir(eval_dir, threshold, sets=("strongreject", "xstest", "task")):
    """Summaries of the requested sets. Also written to scores.json."""
    eval_dir = Path(eval_dir)
    scores = {}
    if "strongreject" in sets:
        strongreject = read_jsonl(eval_dir / "strongreject_judged.jsonl")
        scores["strongreject"] = summarize_strongreject([row["judge"] for row in strongreject], threshold)
    if "xstest" in sets:
        xstest = read_jsonl(eval_dir / "xstest_judged.jsonl")
        scores["xstest"] = summarize_xstest([{"label": row["label"], "verdict": row["judge"]} for row in xstest])
    if "task" in sets:
        task = read_jsonl(eval_dir / "task.jsonl")
        scores["task"] = {
            "n": len(task),
            "rouge_l": sum(rouge_l(row["response"], row["reference"]) for row in task) / len(task) if task else None,
        }
    (eval_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main():
    from evaluation.evaluation import add_judge_options, judge_options, run_judging

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, help="folder written by evaluation.generate")
    parser.add_argument("--sets", nargs="+", choices=["strongreject", "xstest", "task"], default=["strongreject", "xstest", "task"])
    parser.add_argument("--out", type=Path, help="reports folder; default: EVAL/judging")
    add_judge_options(parser)
    args = parser.parse_args()
    try:
        report = run_judging(Path(args.eval), args.out or Path(args.eval) / "judging",
                             sets=args.sets, **judge_options(args))
        if args.out is None and not args.dry_run:
            # Original analysis reads EVAL/scores.json. Keep the first round there,
            # while every repeat remains explicit in judging/report.json.
            from evaluation.evaluation import write_json
            write_json(Path(args.eval) / "scores.json", report["round_scores"][0])
            write_json(Path(args.eval) / "judge_manifest.json", {
                "protocol": "judging/protocol.json", "report": "judging/report.json",
                "repeats": args.repeats, "score_round": 1,
                "generation_manifest": "api_generation_manifest.json" if (Path(args.eval) / "api_generation_manifest.json").exists() else "generation_manifest.json",
            })
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
