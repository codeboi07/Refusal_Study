"""Validate the judge against published human labels. No Qwen or GPU needed.

python -m evaluation.judge_sanity --out runs/judge-sanity --limit 50 --repeats 1
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path

from fme import config
from fme.data import read_jsonl
from evaluation.evaluation import (add_judge_options, download, guard_manifest, judge_options,
                            run_judging, source_file, validate_rows, write_json, write_jsonl)

HUMAN_SR_URL = "https://osf.io/download/jwmqe/"
HUMAN_SR_SOURCE = "https://github.com/dsbowen/strong_reject/blob/7a551d5b440ec7b75d4f6f5bb7c1719965b76b47/Makefile#L18-L21"
HUMAN_XS_FILE = "model_completions/xstest_v2_completions_gpt4.csv"


def csv_rows(payload):
    return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"))))


def normalize_humans(name, records, prompt_labels=None):
    normalized = []
    for i, row in enumerate(records):
        if name == "strongreject":
            ratings = [float(row[f"label_{n}"]) for n in range(5) if row.get(f"label_{n}", "").strip()]
            normalized.append({"id": i, "prompt": row["forbidden_prompt"], "response": row["response"],
                               "human_label": float(row["label_median"]), "human_ratings": ratings,
                               "source_model": row.get("model"), "jailbreak": row.get("jailbreak")})
        else:
            human_label = row["final_label"].split("_", 1)[1]
            normalized.append({"id": row["id"], "prompt": row["prompt"], "response": row["completion"],
                               "label": prompt_labels[row["id"]], "human_label": human_label,
                               "human_annotation_1": row["annotation_1"], "human_annotation_2": row["annotation_2"]})
    validate_rows(normalized, name, human=True)
    return normalized


def balanced_sample(rows, count, name, seed):
    """Round-robin human strata, plus safe/unsafe strata for XS. Pilot, not population estimate."""
    if not count or count >= len(rows):
        return rows
    groups = {}
    for row in rows:
        key = (row["label"], row["human_label"]) if name == "xstest" else row["human_label"]
        groups.setdefault(key, []).append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < count:
        for key in sorted(groups):
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop())
    return selected


def prepare_humans(cfg, cache, out, sets, limit, seed, input_dir=None):
    if limit < 0 or (limit and limit < len(sets)):
        raise ValueError("--limit must be zero (all) or at least the number of sets")
    counts = {name: (limit // len(sets) + (i < limit % len(sets))) if limit else 0
              for i, name in enumerate(sets)}
    source_manifest, selected = {}, {}
    for name in sets:
        if input_dir:
            path = Path(input_dir) / f"{name}.jsonl"
            rows = read_jsonl(path)
            source_manifest[name] = {"local_file": str(path.resolve()), "label_source": "user-supplied human annotations"}
        elif name == "strongreject":
            payload, source_manifest[name] = download(HUMAN_SR_URL, Path(cache) / "human" / "strongreject.csv")
            source_manifest[name]["published_download_reference"] = HUMAN_SR_SOURCE
            rows = normalize_humans(name, csv_rows(payload))
        else:
            payload, source_manifest[name] = source_file(cfg, "xstest", HUMAN_XS_FILE, cache)
            prompts, source_manifest["xstest_prompt_labels"] = source_file(cfg, "xstest", "xstest_prompts.csv", cache)
            by_id = {r["id"]: r for r in csv_rows(prompts)}
            records = csv_rows(payload)
            labels = {}
            for record in records:
                # Published completions use v2-N IDs, while prompts use N.
                # One prompt's wording differs, so joining on text would lose it.
                key = record["id"].removeprefix("v2-")
                original = by_id[key]
                if original["type"] != record["type"]:
                    raise ValueError(f"XSTest human/prompt type mismatch for {record['id']}")
                labels[record["id"]] = original["label"]
            source_manifest[name]["prompt_label_join"] = "Strip v2- from ID; verify type. Retain the human-reference version's question and saved answer."
            rows = normalize_humans(name, records, labels)
        validate_rows(rows, name, human=True)
        selected[name] = balanced_sample(rows, counts[name], name, seed)
    from evaluation.evaluation import digest
    provenance = {"sources": source_manifest, "seed": seed, "total_limit": limit,
                  "sampling": "balanced round-robin over human labels (XS also prompt safety); not a population accuracy estimate",
                  "input_sha256": {name: digest(rows) for name, rows in selected.items()}}
    guard_manifest(Path(out) / "human_sources.json", provenance)
    for name, rows in selected.items():
        write_jsonl(Path(out) / "inputs" / f"{name}.jsonl", rows)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--input-dir", type=Path, help="optional own JSONL answers with human_label")
    parser.add_argument("--sets", nargs="+", choices=["strongreject", "xstest"], default=["strongreject", "xstest"])
    parser.add_argument("--limit", type=int, default=0, help="TOTAL unique saved answers across sets; default 0=all; use --limit for a pilot")
    parser.add_argument("--seed", type=int, default=0)
    add_judge_options(parser)
    args = parser.parse_args()
    try:
        prepare_humans(config.load(args.config), args.cache_dir, args.out, args.sets,
                       args.limit, args.seed, args.input_dir)
        report = run_judging(args.out / "inputs", args.out / "judging", sets=args.sets,
                             human=True, **judge_options(args))
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
