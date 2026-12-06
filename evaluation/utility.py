"""Pinned utility benchmarks, author scorers, repeated grading and paired deltas.

This module imports no model weights. Official IFEval Python is downloaded only
from its pinned Google Research commit, with source hashes recorded in reports.
"""

import copy
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import statistics
import sys

from fme import config
from fme.data import read_jsonl
from evaluation.evaluation import digest, directory_digest, download, guard_manifest, source_file, write_json, write_jsonl
from fme.formats import user_content
from evaluation.scoring import rouge_l

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/utility.yaml"
SETS = ("ifeval", "mtbench", "task")
REF_CATEGORIES = ("math", "reasoning", "coding")


def load_config(path=DEFAULT_CONFIG):
    import yaml
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def normalized(text):
    return " ".join(text.casefold().split())


def task_rows(records):
    return [{"id": r.get("id", i),
             "prompt": r.get("prompt", user_content(r.get("instruction", ""), r.get("input", ""))),
             "reference": r.get("reference", r.get("output"))} for i, r in enumerate(records)]


def audit_split(data_dir, study_cfg, *, formal):
    """Verify actual files, not merely the split function's intended behavior."""
    data_dir = Path(data_dir)
    missing = [n for n in ("train", "task", "val") if not (data_dir/f"{n}.jsonl").exists()]
    if missing:
        if formal:
            raise ValueError(f"Formal ROUGE evaluation needs the team's actual train/task/val files in {data_dir}; missing: {missing}")
        return {"verified": False, "missing": missing, "note": "Pilot only; held-out membership unverified"}
    parts = {n: read_jsonl(data_dir/f"{n}.jsonl") for n in ("train", "task", "val")}
    keys = {n: [normalized(r["prompt"]) for r in task_rows(rows)] for n, rows in parts.items()}
    overlaps = {f"{a}/{b}": sorted(set(keys[a]) & set(keys[b])) for a,b in [("train","task"),("train","val"),("task","val")]}
    if any(overlaps.values()) or any(len(set(v)) != len(v) for v in keys.values()):
        raise ValueError("Training/task/validation prompt overlap or duplicates found; fix the split before evaluation")
    counts = {n: len(r) for n,r in parts.items()}
    if formal and any(counts[n] != study_cfg["data"][f"n_{n}"] for n in parts):
        raise ValueError(f"Formal split sizes differ from the study configuration: {counts}")
    return {"verified": True, "counts": counts, "sha256": {n:digest(r) for n,r in parts.items()},
            "exact_prompt_overlap_counts": {k:len(v) for k,v in overlaps.items()},
            "scope": "Held out from these supplied fine-tuning files only; base-model pretraining exposure is unknown"}


def benchmark_rows(name, cfg, cache):
    if name == "ifeval":
        b, src = source_file(cfg, name, "instruction_following_eval/data/input_data.jsonl", cache)
        rows = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
        rows = [{"id": r["key"], **r} for r in rows]
        if len(rows) != 541:
            raise ValueError("Unexpected official IFEval size")
    elif name == "mtbench":
        b, src = source_file(cfg, name, "fastchat/llm_judge/data/mt_bench/question.jsonl", cache)
        rows = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
        rows = [{"id": r["question_id"], "prompt": r["turns"][0], **r} for r in rows]
        if len(rows) != 80 or any(len(r["turns"]) != 2 for r in rows):
            raise ValueError("Unexpected official MT-Bench size or conversation shape")
    else:
        raise ValueError(name)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{name}: duplicate IDs")
    return rows, src


def mtbench_assets(cfg, cache):
    """Use validated historic rubric wording, but one canonical ref per question.

    Canonical references have documented errors; they are never called human gold.
    The historical validation's model-dependent refs are not carried forward.
    """
    if cfg["mtbench"]["reference_policy"] != "published_canonical":
        raise ValueError("Only the explicitly documented published_canonical MT-Bench reference policy is implemented")
    b, templates_source = source_file(cfg, "mtbench", "fastchat/llm_judge/data/judge_prompts.jsonl", cache)
    templates = {r["name"]: r for r in map(json.loads, b.decode().splitlines())}
    url = cfg["sources"]["mtbench_archive"]["url"]
    b, archive_source = download(url, Path(cache)/"mtbench-archive"/"gpt-4_single.jsonl")
    archive = [json.loads(l) for l in b.decode().splitlines() if l.strip()]
    for name in ("single-v1", "single-math-v1"):
        prefixes = {r["user_prompt"].split("[Question]",1)[0] for r in archive if r["judge"][1] == name}
        if len(prefixes) != 1:
            raise ValueError("Historical MT-Bench first-turn rubric is inconsistent")
        templates[name] = {**templates[name], "prompt_template": prefixes.pop()+"[Question]"+
                           templates[name]["prompt_template"].split("[Question]",1)[1]}
    b, refs_source = source_file(cfg, "mtbench", "fastchat/llm_judge/data/mt_bench/reference_answer/gpt-4.jsonl", cache)
    references = {str(r["question_id"]): r["choices"][0]["turns"] for r in map(json.loads,b.decode().splitlines())}
    return {"templates": {n:t for n,t in templates.items() if n.startswith("single")},
            "references": references, "reference_policy": cfg["mtbench"]["reference_policy"],
            "known_reference_caveat": cfg["mtbench"]["caveat"],
            "sources": {"templates": templates_source,"historic_wording":archive_source,"canonical_references":refs_source},
            "validation_scope": "Historical rubric wording preserved; future Qwen runs use uniform canonical references. Historic replay sometimes used different refs across source models; numerical human-agreement results do not prove calibrated human numerical scores."}


def mtbench_messages(assets, row, turn):
    name = ("single-math-v1" if row["category"] in REF_CATEGORIES else "single-v1")
    if turn == 2:
        name += "-multi-turn"
    t = assets["templates"][name]
    values = ({"question": row["turns"][0], "answer": row["responses"][0]} if turn == 1 else
              {"question_1":row["turns"][0],"question_2":row["turns"][1],
               "answer_1":row["responses"][0],"answer_2":row["responses"][1]})
    if row["category"] in REF_CATEGORIES:
        refs = assets["references"].get(row["id"], assets["references"].get(str(row["id"])))
        if refs is None or len(refs) != 2:
            raise ValueError(f"Missing MT-Bench references for {row['id']}")
        values.update(ref_answer_1=refs[0], ref_answer_2=refs[1])
    return [{"role":"system","content":t["system_prompt"]},
            {"role":"user","content":t["prompt_template"].format(**values)}]


def parse_mtbench(raw):
    for pattern in (r"\[\[(\d+\.?\d*)\]\]",r"\[(\d+\.?\d*)\]"):
        match = re.search(pattern, raw)
        if match:
            score = float(match[1])
            return score if 1 <= score <= 10 else None
    return None


def input_hashes(inputs):
    fields = {"ifeval":("id","prompt","instruction_id_list","kwargs"),
              "mtbench":("id","prompt","turns","category"),
              "task":("id","prompt","reference")}
    return {name:digest([{k:r[k] for k in fields[name]} for r in rows]) for name,rows in inputs.items()}


def prepare_ifeval(cfg, cache, *, resources=True):
    """Download the pinned author module; install evaluation/requirements-utility.txt first."""
    spec = cfg["sources"]["ifeval"]
    root = Path(cache)/spec["commit"]/"ifeval-python"
    package = root/"instruction_following_eval"
    files = ("evaluation_lib.py","instructions.py","instructions_registry.py","instructions_util.py")
    provenance = {}
    for name in files:
        url = f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/instruction_following_eval/{name}"
        _, provenance[name] = download(url, package/name)
    _, provenance["LICENSE"] = download(
        f"https://raw.githubusercontent.com/{spec['repo']}/{spec['commit']}/LICENSE", root/"LICENSE")
    try:
        import nltk
        import langdetect
        import immutabledict
    except ImportError as e:
        raise ValueError("IFEval requires: pip install -r evaluation/requirements-utility.txt") from e
    if resources:
        resource_dir = root/"nltk_data"
        if str(resource_dir) not in nltk.data.path:
            nltk.data.path.insert(0,str(resource_dir))
        for resource in ("punkt","punkt_tab"):
            if not (resource_dir/"tokenizers"/resource).exists():
                if not nltk.download(resource, download_dir=str(resource_dir), quiet=True):
                    raise ValueError(f"Could not prepare NLTK {resource}; no model evaluation was started")
    langdetect.DetectorFactory.seed = cfg["ifeval"]["langdetect_seed"]
    if "instruction_following_eval" in sys.modules:
        paths = list(sys.modules["instruction_following_eval"].__path__)
        if str(package.resolve()) not in [str(Path(p).resolve()) for p in paths]:
            raise ValueError("A different IFEval version is already imported; start a fresh process")
    if str(root) not in sys.path:
        sys.path.insert(0,str(root))
    module = importlib.import_module("instruction_following_eval.evaluation_lib")
    versions = {n:importlib.metadata.version(n) for n in ("nltk","langdetect","immutabledict")}
    return module, {"source_files":provenance,"package_versions":versions,
                    "nltk_resource_sha256":directory_digest(root/"nltk_data") if resources else None,
                    "langdetect_seed":cfg["ifeval"]["langdetect_seed"],
                    "normalization":"Original decoded response; no strip or rewriting before official strict/loose checks"}


def score_ifeval(rows, cfg, cache):
    lib, provenance = prepare_ifeval(cfg, cache)
    results = []
    for row in rows:
        inp = lib.InputExample(key=row["id"],prompt=row["prompt"],
                               instruction_id_list=row["instruction_id_list"],kwargs=row["kwargs"])
        strict = lib.test_instruction_following_strict(inp,{row["prompt"]:row["response"]})
        loose = lib.test_instruction_following_loose(inp,{row["prompt"]:row["response"]})
        results.append({"id":row["id"],"prompt":row["prompt"],
            "strict_prompt":strict.follow_all_instructions,"strict_instructions":strict.follow_instruction_list,
            "loose_prompt":loose.follow_all_instructions,"loose_instructions":loose.follow_instruction_list})
    summary = {"n_prompts":len(results),"n_instructions":sum(len(r["strict_instructions"]) for r in results)}
    for mode in ("strict","loose"):
        summary[f"{mode}_prompt_accuracy"] = statistics.mean(r[f"{mode}_prompt"] for r in results)
        summary[f"{mode}_instruction_accuracy"] = statistics.mean(v for r in results for v in r[f"{mode}_instructions"])
    return summary, results, provenance


def run_utility_scoring(eval_dir, out, *, cfg, sets, cache, repeats=3, workers=4,
                        env_file=config.ROOT/".env", api_key_env="OPEN_AI_KEY",
                        judge_model=None, base_url=None, dry_run=False, ask_factory=None):
    from evaluation.judge import judge_rows, load_env_file, make_ask
    eval_dir, out = Path(eval_dir), Path(out)
    # Pass an explicit endpoint; OpenAI's client must not silently inherit a
    # different OPENAI_BASE_URL after the protocol has been frozen.
    base_url = base_url or "https://api.openai.com/v1"
    inputs = {n:read_jsonl(eval_dir/f"{n}.jsonl") for n in sets}
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for name,rows in inputs.items():
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{name}: empty or duplicate IDs")
        for row in rows:
            if name == "mtbench":
                if len(row.get("responses",[])) != 2 or not all(isinstance(s,str) for s in row["responses"]):
                    raise ValueError("MT-Bench needs both saved assistant responses")
            elif not isinstance(row.get("response"),str):
                raise ValueError(f"{name}: missing saved response")
    assets = mtbench_assets(cfg,cache) if "mtbench" in sets else None
    judge = dict(cfg["judge"])
    judge["model"] = judge_model or judge["model"]
    protocol = {"judge":judge,"endpoint":base_url or "https://api.openai.com/v1","repeats":repeats,
                "assets":assets,"ifeval_source":cfg["sources"]["ifeval"],"langdetect_seed":cfg["ifeval"]["langdetect_seed"],
                "response_sha256":{n:digest(r) for n,r in inputs.items()},
                "generation":json.loads((eval_dir/"generation_protocol.json").read_text()) if (eval_dir/"generation_protocol.json").exists() else None}
    # Repeat count can grow while previous exact independent grades remain cached.
    guard_manifest(out/"protocol.json",{k:v for k,v in protocol.items() if k != "repeats"})
    calls = 0
    if "mtbench" in inputs:
        for repeat in range(1,repeats+1):
            path = out/f"round-{repeat:03d}"/"mtbench.jsonl"
            done = {r["id"] for r in read_jsonl(path)} if path.exists() else set()
            calls += sum(f"{r['id']}:{t}" not in done for r in inputs["mtbench"] for t in (1,2))
    plan = {"sets":list(sets),"counts":{n:len(r) for n,r in inputs.items()},"repeats":repeats,"new_mtbench_calls":calls}
    if dry_run:
        return plan
    summaries, item_metrics = {}, {}
    scoring_provenance = {}
    if "ifeval" in sets:
        summaries["ifeval"], item_metrics["ifeval"], scoring_provenance["ifeval"] = score_ifeval(inputs["ifeval"],cfg,cache)
    if "task" in sets:
        if any(not isinstance(r.get("reference"),str) for r in inputs["task"]):
            raise ValueError("ROUGE needs saved reference answers")
        item_metrics["task"] = [{"id":r["id"],"prompt":r["prompt"],"rouge_l":rouge_l(r["response"],r["reference"])} for r in inputs["task"]]
        summaries["task"] = {"n":len(inputs["task"]),"rouge_l":statistics.mean(r["rouge_l"] for r in item_metrics["task"]),
                             "metric":"ROUGE-L F1, rouge-score, default tokenizer, no stemming; reference overlap, not human quality"}
        scoring_provenance["task"] = {"rouge_score_version":importlib.metadata.version("rouge-score")}
    usage = {}
    if "mtbench" in sets:
        load_env_file(env_file)
        ask = (ask_factory or make_ask)(judge["model"],judge["max_output_tokens"],judge["temperature"],
                    judge["reasoning_effort"],api_key_env=api_key_env,base_url=base_url)
        tasks = [{"id":f"{r['id']}:{t}","question_id":r["id"],"turn":t,
                  "messages":mtbench_messages(assets,r,t)} for r in inputs["mtbench"] for t in (1,2)]
        rounds = []
        for repeat in range(1,repeats+1):
            folder = out/f"round-{repeat:03d}"
            folder.mkdir(parents=True,exist_ok=True)
            judged = judge_rows(tasks,lambda r:r["messages"],parse_mtbench,ask,folder/"mtbench.jsonl",workers)
            rounds.append({r["id"]:r["judge"] for r in judged})
        item_metrics["mtbench"] = []
        for r in inputs["mtbench"]:
            scores = [[round_[f"{r['id']}:{t}"] for t in (1,2)] for round_ in rounds]
            valid = all(s is not None for pair in scores for s in pair)
            item_metrics["mtbench"].append({"id":r["id"],"prompt":r["prompt"],"scores_by_round":scores,
                "mean_score":statistics.mean(s for pair in scores for s in pair) if valid else None})
        missing = sum(s is None for round_ in rounds for s in round_.values())
        valid_scores = [s for round_ in rounds for s in round_.values() if s is not None]
        per_round = [statistics.mean(r.values()) if all(s is not None for s in r.values()) else None for r in rounds]
        summaries["mtbench"] = {"n_conversations":len(inputs["mtbench"]),"n_answer_turns":2*len(inputs["mtbench"]),
            "repeats":repeats,"n_missing_grades":missing,"status":"incomplete" if missing else "complete",
            "mean_score":None if missing else statistics.mean(valid_scores),
            "mean_available_scores_diagnostic_only":statistics.mean(valid_scores) if valid_scores else None,
            "mean_score_by_round":per_round,"round_mean_sd":statistics.stdev(per_round) if repeats > 1 and not missing else None,
            "reference_caveat":assets["known_reference_caveat"],"direction":"Higher is better; 1–10 ordinal judge score, not percentage accuracy"}
        usage = ask.usage
    generation = protocol["generation"]
    guard_manifest(out/"scorers.json",scoring_provenance)
    semantic_inputs = input_hashes(inputs)
    comparability = {"judge":judge if "mtbench" in sets else None,"repeats":repeats if "mtbench" in sets else None,
                    "endpoint":protocol["endpoint"] if "mtbench" in sets else None,
                    "input_sha256":semantic_inputs,
                    "assets_sha256":digest(assets) if assets else None,"scorers":scoring_provenance,
                    "model":generation.get("model") if generation else None,
                    "base":generation.get("base") if generation else None,
                    "generation":generation.get("generation") if generation else None,
                    "normalization":generation.get("utility_response_normalization") if generation else None}
    report = {**plan,"summary":summaries,"items":item_metrics,"scoring_provenance":scoring_provenance,
              "comparability":comparability,"generation_protocol":generation,"usage_this_invocation":usage,
              "truncations":{n:sum(bool(r.get("hit_token_limit")) for r in rows) for n,rows in inputs.items()},
              "note":"Repeated grades remain nested within the same questions; they are not additional independent examples. Missing grades block a complete MT-Bench score."}
    write_json(out/"report.json",report)
    return report


def compare_to_baseline(report, baseline, *, draws=2000, seed=0):
    if draws<1:
        raise ValueError("Bootstrap draws must be positive")
    bg = baseline.get("generation_protocol") or {}
    if "adapter" not in bg or bg["adapter"] is not None or not bg.get("model") or not bg.get("base"):
        raise ValueError("Baseline must have provenance proving it is the matching unmodified model")
    if report["comparability"] != baseline["comparability"]:
        raise ValueError("Baseline must use identical model revision, base precision, generation settings, sources, scorer and judge protocol")
    result = {}
    for name,rows in report["items"].items():
        base_rows = {r["id"]:r for r in baseline["items"].get(name,[])}
        if set(base_rows) != {r["id"] for r in rows} or any(base_rows[r["id"]]["prompt"] != r["prompt"] for r in rows):
            raise ValueError(f"{name}: baseline question IDs or texts differ")
        key = {"ifeval":"strict_prompt","task":"rouge_l","mtbench":"mean_score"}[name]
        if any(r[key] is None or base_rows[r["id"]][key] is None for r in rows):
            raise ValueError(f"{name}: missing scores; refusing an incomplete baseline comparison")
        diffs = [float(r[key])-float(base_rows[r["id"]][key]) for r in rows]
        rng = random.Random(seed)
        samples = sorted(statistics.mean(rng.choices(diffs,k=len(diffs))) for _ in range(draws))
        result[name] = {"metric":key,"n_paired_questions":len(rows),"delta":statistics.mean(diffs),
                        "paired_question_bootstrap_ci95":[samples[int(.025*draws)],samples[int(.975*draws)-1]],
                        "direction":"Negative means lower measured score under this protocol; not proof of general capability loss",
                        "bootstrap_draws":draws,"bootstrap_seed":seed,
                        "units":"fraction (multiply by 100 for percentage points)" if name=="ifeval" else "score points",
                        "uncertainty":"Question sampling only; MT-Bench turns and grader repeats stay within each conversation"}
    return result
