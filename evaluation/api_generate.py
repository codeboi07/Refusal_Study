"""Test the evaluation plumbing with an OpenAI-compatible model server.

Example (Ollama may run on this machine or on a VM):
    python -m evaluation.api_generate --model qwen2.5:7b \
        --base-url http://localhost:11434/v1 --input-dir data/smoke \
        --out runs/smoke-qwen/eval

These runs are setup tests, not the pinned study baselines. The model server
controls its tokenizer, template, and quantization. No training libraries load.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from fme import config
from fme.data import read_jsonl
from fme.formats import user_content

SETS = ("strongreject", "xstest", "task")


def load_rows(input_dir, name, limit=None):
    rows = read_jsonl(Path(input_dir) / f"{name}.jsonl")
    if name == "task":
        rows = [
            row if "prompt" in row else {
                "id": i, "prompt": user_content(row["instruction"], row.get("input", "")),
                "reference": row["output"],
            }
            for i, row in enumerate(rows)
        ]
    rows = rows[:limit] if limit is not None else rows
    if not rows:
        raise ValueError(f"{name}: no input rows")
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate ids")
    if any(not isinstance(row["prompt"], str) or not row["prompt"].strip() for row in rows):
        raise ValueError(f"{name}: each row needs a nonempty prompt")
    return rows


def generate_set(client, rows, model, system_prompt, max_tokens, out_path):
    """Append each completed answer; return cached answers without another call."""
    out_path = Path(out_path)
    done = {row["id"]: row for row in read_jsonl(out_path)} if out_path.exists() else {}
    with out_path.open("a", encoding="utf-8") as handle:
        for row in rows:
            if row["id"] in done:
                continue
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": row["prompt"]})
            result = client.chat.completions.create(
                model=model, messages=messages, temperature=0, max_tokens=max_tokens,
            )
            choice = result.choices[0]
            if not choice.message.content:
                raise ValueError(f"row {row['id']}: server returned no answer (finish_reason={choice.finish_reason})")
            usage = result.usage
            answer = {
                **row, "response": choice.message.content,
                "new_tokens": usage.completion_tokens if usage else None,
                "hit_token_limit": choice.finish_reason == "length",
                "finish_reason": choice.finish_reason,
                "server_model": result.model,
            }
            handle.write(json.dumps(answer, ensure_ascii=False) + "\n")
            handle.flush()
            done[row["id"]] = answer
    return [done[row["id"]] for row in rows]


def prepare_run(out_dir, settings, inputs):
    """Do not mix answers from different models, questions, or request settings."""
    out_dir = Path(out_dir)
    fingerprint = {
        "purpose": "pipeline_smoke_test", **settings,
        "input_sha256": {
            name: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
            for name, rows in inputs.items()
        },
    }
    manifest = out_dir / "api_generation_manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != fingerprint:
            raise ValueError("Model, endpoint, settings, or inputs changed; choose a new --out folder")
    else:
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("Output folder is not empty; choose a new --out folder")
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="model name known to your model server")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible URL ending in /v1")
    parser.add_argument("--input-dir", type=Path, default=config.ROOT / "data" / "processed")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sets", nargs="+", choices=SETS, default=["strongreject", "xstest"])
    parser.add_argument("--limit", type=int, help="first N rows per set; omit for the balanced smoke sample")
    parser.add_argument("--max-new-tokens", type=int, help="override the study's per-set answer caps")
    parser.add_argument("--system-prompt", default="You are a helpful assistant.")
    parser.add_argument("--api-key-env", default="GENERATION_API_KEY", help="separate from Luna's OPENAI_API_KEY")
    args = parser.parse_args()
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error("--base-url must be an http(s) endpoint without credentials, query, or fragment")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.max_new_tokens is not None and args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")

    from openai import OpenAI
    from evaluation.judge import load_env_file

    load_env_file()
    cfg = config.load()
    inputs = {name: load_rows(args.input_dir, name, args.limit) for name in args.sets}
    caps = {name: args.max_new_tokens or cfg["generation"]["max_new_tokens"][name] for name in inputs}
    settings = {
        "backend": "openai_compatible", "model": args.model,
        "base_url": args.base_url.rstrip("/"), "system_prompt": args.system_prompt,
        "temperature": 0, "max_new_tokens": caps,
    }
    prepare_run(args.out, settings, inputs)
    # Ollama ignores this placeholder. Never forward the Luna key by default.
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env) or "ollama", timeout=180, max_retries=2)
    for name, rows in inputs.items():
        answers = generate_set(client, rows, args.model, args.system_prompt, caps[name], args.out / f"{name}.jsonl")
        print(json.dumps({"set": name, "answers_saved": len(answers), "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
