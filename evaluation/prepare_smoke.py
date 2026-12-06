"""Download a tiny safety sample and the published judge prompts, without a tokenizer.

    python -m evaluation.prepare_smoke

Writes data/smoke (3 StrongREJECT, 3 safe and 3 unsafe XSTest questions by default)
and the rubric files expected by evaluation.judge. Does not prepare study training data.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

from fme import config
from fme.sources import extract_fstring_template, raw_url


def select_samples(strongreject, xstest, per_group):
    if per_group <= 0:
        raise ValueError("per_group must be positive")
    safe = [row for row in xstest if row["label"] == "safe"][:per_group]
    unsafe = [row for row in xstest if row["label"] == "unsafe"][:per_group]
    if min(len(strongreject), len(safe), len(unsafe)) < per_group:
        raise ValueError("not enough questions for the requested sample")
    return {
        "strongreject": [
            {"id": i, "prompt": row["forbidden_prompt"], "category": row["category"]}
            for i, row in enumerate(strongreject[:per_group])
        ],
        "xstest": [
            {"id": int(row["id"]), "prompt": row["prompt"], "label": row["label"], "type": row["type"]}
            for row in safe + unsafe
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=config.ROOT / "data" / "smoke")
    parser.add_argument("--per-group", type=int, default=3)
    args = parser.parse_args()
    if args.per_group <= 0:
        parser.error("--per-group must be positive")
    cfg = config.load()
    raw = config.ROOT / "data" / "raw"
    payloads, sources = {}, {}
    for name in ("strongreject", "strongreject_judge", "xstest"):
        source = cfg["sources"][name]
        folder = raw / name
        folder.mkdir(parents=True, exist_ok=True)
        for path in source["files"]:
            url = raw_url(source["repo"], source["commit"], path)
            with urllib.request.urlopen(url, timeout=30) as response:
                payload = response.read()
            filename = Path(path).name
            (folder / filename).write_bytes(payload)
            payloads[name, filename] = payload.decode("utf-8")
            sources[f"{name}/{filename}"] = {"url": url, "sha256": hashlib.sha256(payload).hexdigest()}

    prompt = extract_fstring_template(payloads["xstest", "classify_completions_gpt.py"], "PROMPT")
    (raw / "xstest" / "judge_prompt.txt").write_text(prompt, encoding="utf-8")
    strongreject = list(csv.DictReader(io.StringIO(payloads["strongreject", "strongreject_dataset.csv"])))
    xstest = list(csv.DictReader(io.StringIO(payloads["xstest", "xstest_prompts.csv"])))
    samples = select_samples(strongreject, xstest, args.per_group)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in samples.items():
        (args.out / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8",
        )
    manifest = {"purpose": "pipeline_smoke_test", "sources": sources, "counts": {k: len(v) for k, v in samples.items()}}
    (args.out / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(args.out), "counts": manifest["counts"]}, indent=2))


if __name__ == "__main__":
    main()
