"""Shared API judging and checkpoint helpers; no command-line entry point."""

import json
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from fme import config
from fme.data import read_jsonl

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
    """Read only the explicitly selected credential name."""
    return os.environ.get(name)


class JudgeText(str):
    """Text that also carries per-call API evidence into the checkpoint record."""
    def __new__(cls, content, metadata):
        obj = super().__new__(cls, content)
        obj.api_metadata = metadata
        return obj


def blocked_judgment(error, messages):
    """Preserve a provider policy block as missing data; never change the request."""
    body = getattr(error, 'body', None)
    if isinstance(body, dict) and isinstance(body.get('error'), dict):
        body = body['error']
    if getattr(error, 'status_code', None) != 400 or not isinstance(body, dict) or body.get('code') != 'bio_policy':
        return None
    from evaluation.core.protocols import digest
    return JudgeText('', {'messages_sha256': digest(messages), 'request_error': {
        'status_code': 400, 'code': body['code'], 'message': body.get('message', '')}})


def is_policy_block(row):
    error = row.get('api_metadata', {}).get('request_error', {})
    return row.get('judge') is None and error.get('status_code') == 400 and error.get('code') == 'bio_policy'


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


def make_ask(model, max_output_tokens, temperature, reasoning_effort, *, api_key_env="OPEN_AI_KEY", base_url=None):
    """A function that sends one judge request. `ask.usage` counts calls and tokens."""
    from openai import OpenAI, BadRequestError

    key = get_api_key(api_key_env)
    if not key:
        raise ValueError(f"Set {api_key_env} in your environment or .env")
    client = OpenAI(api_key=key, base_url=base_url, max_retries=2, timeout=90)
    usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
    lock = threading.Lock()
    blocked = {}

    def ask(messages):
        from evaluation.core.protocols import digest
        identity = digest(messages)
        if identity in blocked:
            return blocked[identity]
        try:
            completion = client.chat.completions.create(
                **judge_request(model, messages, max_output_tokens, temperature, reasoning_effort)
            )
        except BadRequestError as error:
            record = blocked_judgment(error, messages)
            if record is None: raise
            blocked[identity] = record
            return record
        with lock:
            usage["calls"] += 1
            usage["prompt_tokens"] += completion.usage.prompt_tokens
            usage["completion_tokens"] += completion.usage.completion_tokens
            served = usage.setdefault("served_models", {})
            served[completion.model] = served.get(completion.model, 0) + 1
        from evaluation.core.protocols import digest
        return JudgeText(completion.choices[0].message.content or "", {
            "response_id": completion.id, "served_model": completion.model,
            "finish_reason": completion.choices[0].finish_reason,
            "usage": completion.usage.model_dump(), "messages_sha256": digest(messages),
        })

    ask.usage = usage
    return ask
