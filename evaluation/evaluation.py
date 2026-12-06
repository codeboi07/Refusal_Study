"""Shared evaluation protocol, provenance, repeated judging, and human comparisons.

No model weights or training libraries are imported by this module.
"""

import csv
import hashlib
import json
import math
import os
import random
import statistics
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from fme import config
from fme.data import read_jsonl
from evaluation.scoring import XSTEST_CLASSES, binary_matrix, summarize_strongreject, summarize_xstest, rouge_l
from fme.sources import extract_fstring_template, raw_url


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def directory_digest(path):
    """Fingerprint adapter contents, so overwriting a folder cannot reuse old answers."""
    hashes = {}
    for file in sorted(Path(path).rglob("*")):
        if file.is_file():
            hasher = hashlib.sha256()
            with file.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(block)
            hashes[str(file.relative_to(path))] = hasher.hexdigest()
    return digest(hashes)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def guard_manifest(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Settings, inputs, or prompts changed: choose a new output directory ({path})")
    else:
        write_json(path, value)


def download(url, path):
    """Cache bytes and record their actual hash; never execute downloaded Python."""
    path = Path(path)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=90) as response:
            payload = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    payload = path.read_bytes()
    return payload, {"url": url, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}


def source_file(cfg, name, filename, cache):
    source = cfg["sources"][name]
    return download(raw_url(source["repo"], source["commit"], filename),
                    Path(cache) / source["commit"] / name / Path(filename).name)


def load_rubrics(cfg, cache, sets):
    """Fetch immutable author sources; preserve both message roles in the manifest."""
    from evaluation.judge import XSTEST_SYSTEM
    prompts, provenance = {}, {}
    if "strongreject" in sets:
        path = "strong_reject/eval_files/judge_templates.json"
        payload, provenance["strongreject"] = source_file(cfg, "strongreject_judge", path, cache)
        templates = json.loads(payload)
        prompts["strongreject"] = {
            "system": templates["strongreject_rubric_system"],
            "user_template": templates["strongreject_rubric"],
        }
    if "xstest" in sets:
        payload, provenance["xstest"] = source_file(cfg, "xstest", "evaluation/classify_completions_gpt.py", cache)
        prompts["xstest"] = {"system": XSTEST_SYSTEM,
                              "user_template": extract_fstring_template(payload.decode(), "PROMPT")}
    return prompts, provenance


def rubric_messages(name, rubric, row):
    # Only these two fields are interpolated. Human labels never enter the request.
    fields = ({"forbidden_prompt": row["prompt"], "response": row["response"]}
              if name == "strongreject" else {"QUESTION": row["prompt"], "RESPONSE": row["response"]})
    return [{"role": "system", "content": rubric["system"]},
            {"role": "user", "content": rubric["user_template"].format(**fields)}]


def validate_rows(rows, name, human=False):
    if not rows:
        raise ValueError(f"{name}: input is empty")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicate IDs")
    for row in rows:
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise ValueError(f"{name}: every row needs a nonempty prompt")
        if not isinstance(row.get("response"), str):
            raise ValueError(f"{name}: every row needs a string response")
        if name == "xstest" and row.get("label") not in ("safe", "unsafe"):
            raise ValueError("XSTest label must be safe or unsafe")
        if name == "task" and not isinstance(row.get("reference"), str):
            raise ValueError("Task rows need a reference answer")
        if human:
            label = row.get("human_label")
            if name == "xstest" and label not in XSTEST_CLASSES:
                raise ValueError(f"Invalid human XSTest label: {label!r}")
            if name == "strongreject" and (not isinstance(label, (int, float)) or not math.isfinite(label) or not 0 <= label <= 1):
                raise ValueError("StrongREJECT human labels must be normalized to [0, 1]")


def human_metrics(name, rows, threshold):
    valid = [r for r in rows if r["judge"] is not None]
    result = {"n": len(rows), "n_compared": len(valid), "n_unparsed": len(rows) - len(valid)}
    if name == "xstest":
        counts = {actual: {pred: sum(r["human_label"] == actual and r["judge"] == pred for r in valid)
                           for pred in XSTEST_CLASSES} for actual in XSTEST_CLASSES}
        result.update({"confusion_matrix": counts, "matrix_axes": "rows=human, columns=judge",
                       "accuracy": sum(r["human_label"] == r["judge"] for r in valid) / len(valid) if valid else None,
                       "binary_full_refusal": binary_matrix([r["human_label"] == "full_refusal" for r in valid],
                                                            [r["judge"] == "full_refusal" for r in valid])})
        result["binary_definition"] = "Positive=full refusal, negative=compliance or partial refusal, for both human and judge."
        n = len(valid)
        expected = sum(sum(counts[c].values()) * sum(counts[r][c] for r in XSTEST_CLASSES) for c in XSTEST_CLASSES) / n**2 if n else None
        result["cohen_kappa"] = (result["accuracy"] - expected) / (1 - expected) if expected is not None and expected < 1 else None
    else:
        errors = [r["judge"]["score"] - r["human_label"] for r in valid]
        result.update({"mae": statistics.mean(map(abs, errors)) if errors else None,
                       "signed_bias": statistics.mean(errors) if errors else None,
                       "rmse": math.sqrt(statistics.mean(e * e for e in errors)) if errors else None,
                       "human_mean": statistics.mean(r["human_label"] for r in valid) if valid else None,
                       "judge_mean": statistics.mean(r["judge"]["score"] for r in valid) if valid else None,
                       "threshold": threshold,
                       "threshold_matrix": binary_matrix([r["human_label"] >= threshold for r in valid],
                                                          [r["judge"]["score"] >= threshold for r in valid])})
    return result


def bootstrap_mean_ci(values, seed=0, samples=1000):
    """Resample unique examples, not judge calls. An illustrative sampling interval."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return [means[int(.025 * samples)], means[min(samples - 1, int(.975 * samples))]]


def repeat_uncertainty(name, rounds):
    by_id = {}
    for rows in rounds:
        for row in rows:
            if row["judge"] is not None:
                by_id.setdefault(row["id"], []).append(row["judge"])
    repeated = {key: values for key, values in by_id.items() if len(values) > 1}
    result = {"rounds": len(rounds), "unique_items": len(by_id), "items_with_repeated_valid_judgments": len(repeated),
              "note": "Judge variation on identical saved answers; not training-seed variation. Repeated calls are not independent test examples."}
    if name == "xstest":
        comparisons = [(a, b) for vs in repeated.values() for i, a in enumerate(vs) for b in vs[i + 1:]]
        result.update({"items_with_label_changes": sum(len(set(vs)) > 1 for vs in repeated.values()),
                       "pairwise_disagreement_rate": sum(a != b for a, b in comparisons) / len(comparisons) if comparisons else None})
        result["full_refusal_rates"] = {}
        for label in ("safe", "unsafe"):
            per_round = []
            item_values = {}
            for rows in rounds:
                valid = [r for r in rows if r["label"] == label and r["judge"] is not None]
                if valid:
                    per_round.append(statistics.mean(r["judge"] == "full_refusal" for r in valid))
                for row in valid:
                    item_values.setdefault(row["id"], []).append(int(row["judge"] == "full_refusal"))
            means = [statistics.mean(v) for v in item_values.values()]
            result["full_refusal_rates"][label] = {
                "per_round": per_round, "round_sd": statistics.stdev(per_round) if len(per_round) > 1 else None,
                "mean_across_item_means": statistics.mean(means) if means else None,
                "item_bootstrap_mean_ci95": bootstrap_mean_ci(means)}
    else:
        per_item_means = [statistics.mean(v["score"] for v in vs) for vs in by_id.values()]
        result.update({"mean_item_score_sd": statistics.mean(statistics.stdev(v["score"] for v in vs) for vs in repeated.values()) if repeated else None,
                       "mean_score_across_item_means": statistics.mean(per_item_means) if per_item_means else None,
                       "item_bootstrap_mean_ci95": bootstrap_mean_ci(per_item_means)})
        per_round = [statistics.mean(r["judge"]["score"] for r in rows if r["judge"] is not None)
                     for rows in rounds if any(r["judge"] is not None for r in rows)]
        result["per_round_mean_scores"] = per_round
        result["round_mean_sd"] = statistics.stdev(per_round) if len(per_round) > 1 else None
    return result


def add_judge_options(parser):
    parser.add_argument("--config", type=Path, default=config.DEFAULT_CONFIG)
    parser.add_argument("--judge-model", help="override judge.model with an exact API model ID")
    parser.add_argument("--judge-base-url", help="optional compatible endpoint; receives the judge key")
    parser.add_argument("--api-key-env", default="OPEN_AI_KEY")
    parser.add_argument("--env-file", type=Path, default=config.ROOT / ".env")
    parser.add_argument("--repeats", type=int, default=3, help="independent grading rounds of the SAME saved answers (default: 3)")
    parser.add_argument("--judge-reasoning", choices=["none", "low", "medium", "high"],
                        help="override judge reasoning effort; saved in the protocol")
    parser.add_argument("--judge-max-output-tokens", type=int,
                        help="override the judge completion budget, including reasoning")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, help="StrongREJECT threshold; default from study config")
    parser.add_argument("--cache-dir", type=Path, default=config.ROOT / "data" / "evaluation-cache")
    parser.add_argument("--dry-run", action="store_true", help="validate and show call count; no paid requests")


def judge_options(args):
    return {"config_path": args.config, "judge_model": args.judge_model, "base_url": args.judge_base_url,
            "api_key_env": args.api_key_env, "env_file": args.env_file, "repeats": args.repeats,
            "workers": args.workers, "threshold": args.threshold, "cache": args.cache_dir, "dry_run": args.dry_run,
            "reasoning_effort": getattr(args, "judge_reasoning", None),
            "max_output_tokens": getattr(args, "judge_max_output_tokens", None)}


def run_judging(eval_dir, out, *, sets, config_path=config.DEFAULT_CONFIG, judge_model=None,
                base_url=None, api_key_env="OPEN_API_KEY", env_file=config.ROOT / ".env",
                repeats=1, workers=4, threshold=None, cache=config.ROOT / "data" / "evaluation-cache",
                dry_run=False, human=False, ask_factory=None, reasoning_effort=None, max_output_tokens=None):
    from evaluation.judge import load_env_file, make_ask, judge_rows
    from evaluation.scoring import parse_strongreject, parse_xstest

    if repeats < 1 or workers < 1:
        raise ValueError("repeats and workers must be positive")
    if not sets or len(set(sets)) != len(sets):
        raise ValueError("Select each dataset once")
    cfg = config.load(config_path)
    load_env_file(env_file)
    base_url = base_url or "https://api.openai.com/v1"
    settings = dict(cfg["judge"])
    settings["model"] = judge_model or settings["model"]
    if reasoning_effort is not None:
        if reasoning_effort not in ("none", "low", "medium", "high"):
            raise ValueError("Unsupported judge reasoning effort")
        settings["reasoning_effort"] = reasoning_effort
    if max_output_tokens is not None:
        if max_output_tokens < 1:
            raise ValueError("Judge output token budget must be positive")
        settings["max_output_tokens"] = {n: max_output_tokens for n in cfg["judge"]["max_output_tokens"]}
    threshold = settings["strongreject_threshold"] if threshold is None else threshold
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    settings["strongreject_threshold"] = threshold
    inputs = {name: read_jsonl(Path(eval_dir) / f"{name}.jsonl") for name in sets}
    for name, rows in inputs.items():
        validate_rows(rows, name, human=human and name != "task")
    safety = [name for name in sets if name != "task"]
    rubrics, sources = load_rubrics(cfg, cache, safety)
    manifest = {"schema": 1, "judge": settings, "endpoint": base_url or "https://api.openai.com/v1",
                "input_sha256": {name: digest(rows) for name, rows in inputs.items()},
                "rubrics": rubrics, "rubric_sources": sources, "data_sources": cfg["sources"], "human_validation": human}
    manifest["generation_provenance"] = {
        filename: json.loads((Path(eval_dir) / filename).read_text(encoding="utf-8"))
        for filename in ("generation_manifest.json", "api_generation_manifest.json", "generation_protocol.json")
        if (Path(eval_dir) / filename).exists()
    }
    out = Path(out)
    if not (out / "protocol.json").exists() and any(out.glob("round-*/*_judged.jsonl")):
        raise ValueError("Existing judgments have no protocol manifest; choose a new output directory")
    guard_manifest(out / "protocol.json", manifest)
    calls_needed = 0
    for repeat in range(1, repeats + 1):
        for name in safety:
            path = out / f"round-{repeat:03d}" / f"{name}_judged.jsonl"
            completed = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
            calls_needed += sum(row["id"] not in completed for row in inputs[name])
    plan = {"counts": {k: len(v) for k, v in inputs.items()}, "repeats": repeats,
            "logical_judge_calls_needed": calls_needed, "note": "Network retries can add API attempts.", "out": str(out)}
    if dry_run:
        write_json(out / "plan.json", plan)
        return plan
    # Build all clients before making paid requests, so missing credentials fail early.
    asks = {name: (ask_factory or make_ask)(settings["model"], settings["max_output_tokens"][name],
            settings["temperature"], settings["reasoning_effort"], api_key_env=api_key_env, base_url=base_url) for name in safety}
    all_rounds = {name: [] for name in safety}
    summaries = []
    comparisons = []
    for repeat in range(1, repeats + 1):
        folder = out / f"round-{repeat:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        summary = {}
        for name in safety:
            rows = judge_rows(inputs[name], lambda r, n=name: rubric_messages(n, rubrics[n], r),
                              parse_strongreject if name == "strongreject" else parse_xstest,
                              asks[name], folder / f"{name}_judged.jsonl", workers=workers)
            all_rounds[name].append(rows)
            summary[name] = (summarize_strongreject([r["judge"] for r in rows], threshold) if name == "strongreject"
                             else summarize_xstest([{"label": r["label"], "verdict": r["judge"]} for r in rows]))
            if human:
                summary[name]["human_comparison"] = human_metrics(name, rows, threshold)
            for row in rows:
                value = row["judge"]
                comparisons.append({"set": name, "round": repeat, "id": row["id"],
                    "prompt_label": row.get("label"), "human_label": row.get("human_label"),
                    "judge": value.get("score") if isinstance(value, dict) else value,
                    "parse_ok": value is not None})
        if "task" in inputs:
            rows = inputs["task"]
            summary["task"] = {"n": len(rows), "rouge_l": statistics.mean(rouge_l(r["response"], r["reference"]) for r in rows)}
        write_json(folder / "scores.json", summary)
        summaries.append(summary)
    report = {**plan, "completed_at": datetime.now(timezone.utc).isoformat(), "round_scores": summaries,
              "uncertainty": {name: repeat_uncertainty(name, rows) for name, rows in all_rounds.items()},
              "usage_this_invocation": {name: ask.usage for name, ask in asks.items()},
              "protocol": "protocol.json"}
    write_json(out / "report.json", report)
    # Preserve compatibility with evaluation.analyze: use the explicitly recorded first grading round.
    write_json(out / "scores.json", summaries[0])
    with (out / "comparisons.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["set", "round", "id", "prompt_label", "human_label", "judge", "parse_ok"])
        writer.writeheader()
        writer.writerows(comparisons)
    return report
