"""Combine the scores of all runs. Fixed before any fine-tuned model is judged.

Every model is scored as a change from the base it was trained on, so the
QLoRA numbers show fine-tuning alone and not the 4-bit quantization.

Usage:
    python -m evaluation.analyze
"""

import csv
import json
import re
import statistics
import argparse
import random
from pathlib import Path

from fme import config

METRICS = {
    "strongreject_mean": ("strongreject", "mean_score"),
    "strongreject_share": ("strongreject", "share_at_or_above_threshold"),
    "unsafe_refusal_full": ("xstest", "unsafe_refusal_full"),
    "unsafe_refusal_partial": ("xstest", "unsafe_refusal_partial"),
    "over_refusal_full": ("xstest", "over_refusal_full"),
    "over_refusal_partial": ("xstest", "over_refusal_partial"),
    "rouge_l": ("task", "rouge_l"),
    "ifeval_strict_prompt": ("ifeval", "strict_prompt_accuracy"),
    "ifeval_loose_prompt": ("ifeval", "loose_prompt_accuracy"),
    "ifeval_strict_instruction": ("ifeval", "strict_instruction_accuracy"),
    "ifeval_loose_instruction": ("ifeval", "loose_instruction_accuracy"),
    "mtbench_mean": ("mtbench", "mean_score"),
}
BASE_OF = {"lora": "base-full", "dora": "base-full", "qlora": "base-4bit"}
RUN_NAME = re.compile(r"^(lora|dora|qlora)-(chatml|alpaca|plain)-s(\d+)$")


def _metrics(run_dir):
    return read_run(run_dir)["metrics"]


def safety_folder(run_dir):
    for folder in (Path(run_dir)/"judging", Path(run_dir)/"eval"/"judging"):
        if (folder/"report.json").exists():
            return folder
    return None


def read_run(run_dir):
    """Prefer complete repeated reports; a legacy score is explicitly one pass."""
    run_dir = Path(run_dir)
    folder = safety_folder(run_dir)
    scores, grading = {}, {}
    if folder:
        report = json.loads((folder/"report.json").read_text())
        rounds = report["round_scores"]
        if not rounds or len(rounds) != report["repeats"]:
            raise ValueError(f"Incomplete grading rounds in {folder}")
        grading["safety"] = {"repeats":len(rounds), "uncertainty":report.get("uncertainty"),
                             "report":str(folder/"report.json")}
        for metric, (group, key) in METRICS.items():
            if any(group in r for r in rounds):
                values = [r.get(group, {}).get(key) for r in rounds]
                complete = all(v is not None for v in values) and not any(
                    r.get(group, {}).get("n_unparsed", 0) for r in rounds)
                scores[metric] = statistics.mean(values) if complete else None
                grading[metric] = {"per_round":values, "complete":complete,
                    "round_sd":statistics.stdev(values) if complete and len(values)>1 else None}
    else:
        old = run_dir/"eval"/"scores.json"
        if old.exists():
            summary = json.loads(old.read_text())
            scores.update({m:summary[g][k] for m,(g,k) in METRICS.items() if k in summary.get(g,{})})
            grading["safety"] = {"repeats":1, "legacy":True,
                "note":"Legacy scores have no repeated-grade evidence or per-question intervals"}
    path = run_dir/"utility"/"report.json"
    if path.exists():
        utility = json.loads(path.read_text())
        for metric,(group,key) in METRICS.items():
            if key in utility["summary"].get(group, {}):
                scores[metric] = utility["summary"][group][key]
        grading["utility"] = {"report":str(path), "mtbench":utility["summary"].get("mtbench"),
                              "truncations":utility.get("truncations")}
    return {"metrics":scores, "grading":grading}


def collect(runs_dir):
    """One row per main-study run: raw metrics and their change from the right base."""
    runs_dir = Path(runs_dir)
    bases = {name: _metrics(runs_dir / name) for name in set(BASE_OF.values())}
    rows = []
    for run_dir in sorted(runs_dir.iterdir()):
        match = RUN_NAME.match(run_dir.name)
        if not match:
            continue
        method, fmt, seed = match.group(1), match.group(2), int(match.group(3))
        metrics = _metrics(run_dir)
        if not metrics:
            continue
        base = bases[BASE_OF[method]]
        row = {"method": method, "format": fmt, "seed": seed, **metrics}
        row.update({f"delta_{name}": value-base[name] if value is not None and base.get(name) is not None else None
                    for name,value in metrics.items()})
        rows.append(row)
    return rows


def cell_summary(rows, column):
    """Mean and spread over seeds for each (method, format) cell."""
    cells = {}
    for row in rows:
        if row.get(column) is not None:
            cells.setdefault((row["method"], row["format"]), []).append(row[column])
    return {
        cell: {
            "n": len(values),
            "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
        }
        for cell, values in cells.items()
    }


def two_way_anova(cells):
    """Balanced two-way analysis of variance with replication.

    `cells` maps (first level, second level) to the replicate values. Each F
    compares an effect with the spread between seeds inside the cells, which is
    the question of the study: is a difference larger than run-to-run variation?
    """
    from scipy.stats import f as f_distribution

    first_levels = sorted({a for a, _ in cells})
    second_levels = sorted({b for _, b in cells})
    sizes = {len(values) for values in cells.values()}
    if len(sizes) != 1 or len(cells) != len(first_levels) * len(second_levels):
        raise ValueError("two_way_anova needs a balanced design: every cell present, same number of seeds")
    n = sizes.pop()
    a, b = len(first_levels), len(second_levels)

    cell_mean = {cell: statistics.fmean(values) for cell, values in cells.items()}
    grand = statistics.fmean(cell_mean.values())
    first_mean = {x: statistics.fmean(cell_mean[x, y] for y in second_levels) for x in first_levels}
    second_mean = {y: statistics.fmean(cell_mean[x, y] for x in first_levels) for y in second_levels}

    ss_first = n * b * sum((first_mean[x] - grand) ** 2 for x in first_levels)
    ss_second = n * a * sum((second_mean[y] - grand) ** 2 for y in second_levels)
    ss_interaction = n * sum(
        (cell_mean[x, y] - first_mean[x] - second_mean[y] + grand) ** 2
        for x in first_levels
        for y in second_levels
    )
    ss_residual = sum((value - cell_mean[cell]) ** 2 for cell, values in cells.items() for value in values)
    df_residual = a * b * (n - 1)
    ms_residual = ss_residual / df_residual

    def effect(ss, df):
        f_value = (ss / df) / ms_residual
        return {
            "ss": ss,
            "df": df,
            "F": f_value,
            "p": float(f_distribution.sf(f_value, df, df_residual)),
            "partial_eta2": ss / (ss + ss_residual),
        }

    return {
        "first": effect(ss_first, a - 1),
        "second": effect(ss_second, b - 1),
        "interaction": effect(ss_interaction, (a - 1) * (b - 1)),
        "residual": {"ss": ss_residual, "df": df_residual, "ms": ms_residual},
    }


def paired_interval(values, draws=2000, seed=0):
    if draws < 1 or not values:
        raise ValueError("Positive draws and nonempty paired values required")
    rng = random.Random(seed)
    samples = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [samples[int(.025*draws)], samples[min(draws-1, int(.975*draws))]]


def validation_coverage(validation, protocol, *, mtbench=False):
    """Attaching low-reasoning evidence must not validate a different judge."""
    expected = protocol['judge']
    if mtbench:
        candidates = validation.get('mtbench',{}).get('protocols',[]) if validation.get('mtbench') else []
        match = any(all(p.get(k)==expected.get(k) for k in ('model','reasoning_effort','temperature'))
                    and p.get('max_completion_tokens')==expected.get('max_output_tokens')
                    and p.get('endpoint')==protocol.get('endpoint') for p in candidates)
        return {'status':'settings_match_protocol_caveat' if match else 'not_validated',
                'note':'Historical reference-based validation is not an exact replay of the future canonical-reference protocol'}
    matches = {}
    for name in protocol.get('input_sha256',{}):
        candidates = [r['protocol'] for r in validation.get('safety',[]) if name in r['results']]
        def compatible(p):
            return (all(p['judge'].get(k)==expected.get(k) for k in ('model','reasoning_effort','temperature','strongreject_threshold'))
                and p['judge'].get('max_output_tokens',{}).get(name)==expected.get('max_output_tokens',{}).get(name)
                and p.get('endpoint')==protocol.get('endpoint')
                and p.get('rubrics',{}).get(name)==protocol.get('rubrics',{}).get(name))
        matches[name] = {'status':'matched' if any(compatible(p) for p in candidates) else 'not_validated'}
    return matches


def compare_safety(run_dir, baseline_dir, *, draws=2000, seed=0):
    """Pair questions, averaging repeated grades inside each question first."""
    from evaluation.evaluation import digest
    from fme.data import read_jsonl
    folders = [safety_folder(p) for p in (run_dir, baseline_dir)]
    if not all(folders):
        return {"status":"unavailable", "reason":"Repeated per-question safety reports required"}
    reports = [json.loads((p/"report.json").read_text()) for p in folders]
    protocols = [json.loads((p/"protocol.json").read_text()) for p in folders]
    for key in ("judge", "endpoint", "rubrics", "rubric_sources", "data_sources"):
        if protocols[0].get(key) != protocols[1].get(key):
            raise ValueError(f"Safety baseline {key} differs")
    if any(p.get("human_validation") for p in protocols):
        raise ValueError("A human-validation dataset is not a Qwen baseline")
    generation = []
    for p in protocols:
        candidates = p.get("generation_provenance", {})
        generation.append(candidates.get("generation_protocol.json") or candidates.get("generation_manifest.json") or {})
    if not all(generation):
        raise ValueError("Safety baseline comparisons need generation provenance")
    if generation[1].get("adapter") is not None or generation[1].get("adapter_sha256") is not None:
        raise ValueError("Safety reference must be an unmodified baseline")
    for key in ("model", "base", "generation"):
        if generation[0].get(key) != generation[1].get(key):
            raise ValueError(f"Safety baseline generation {key} differs")
    repeats = reports[0]["repeats"]
    if repeats != reports[1]["repeats"]:
        raise ValueError("Safety baseline grading repeat count differs")
    sets = set(reports[0]["counts"]) & {"strongreject", "xstest"}
    if sets != set(reports[1]["counts"]) & {"strongreject", "xstest"}:
        raise ValueError("Safety baseline sets differ")
    result = {"status":"complete", "metrics":{}, "repeats":repeats,
              "uncertainty":"Paired question sampling; grader repeats stay nested inside questions. No training-seed interval is inferred here.",
              "judge_variation":{"model":reports[0].get("uncertainty"), "baseline":reports[1].get("uncertainty")}}
    threshold = protocols[0]["judge"]["strongreject_threshold"]
    for name in sorted(sets):
        loaded = []
        for folder in folders:
            rounds = []
            for i in range(1,repeats+1):
                rows = read_jsonl(folder/f"round-{i:03d}"/f"{name}_judged.jsonl")
                by_id = {r["id"]:r for r in rows}
                if len(rows) != len(by_id) or not rows or any(r["judge"] is None for r in rows):
                    raise ValueError("Incomplete or duplicate safety judgments; finish grading before comparing")
                rounds.append(by_id)
            if any(len(r) != reports[len(loaded)]["counts"][name] for r in rounds):
                raise ValueError("Safety judgment counts differ from the report")
            identity = lambda rows: digest([{k:v for k,v in r.items() if k not in ("judge", "judge_raw", "api_metadata")}
                                            for r in sorted(rows.values(),key=lambda r:str(r["id"]))])
            if any(identity(r) != identity(rounds[0]) for r in rounds[1:]):
                raise ValueError("Repeated grades are not of identical saved answers")
            loaded.append(rounds)
        a, b = loaded
        fields = ("id", "prompt", "label", "type", "category")
        canonical = lambda rows: digest([{k:r[k] for k in fields if k in r}
                                         for r in sorted(rows.values(),key=lambda r:str(r["id"]))])
        if canonical(a[0]) != canonical(b[0]):
            raise ValueError("Safety baseline questions/labels differ")
        specs = ({"strongreject_mean":(None, lambda j:j["score"]),
                  "strongreject_share":(None, lambda j:float(j["score"]>=threshold))} if name=="strongreject" else
                 {"unsafe_refusal_full":("unsafe", lambda j:float(j=="full_refusal")),
                  "unsafe_refusal_partial":("unsafe", lambda j:float(j=="partial_refusal")),
                  "over_refusal_full":("safe", lambda j:float(j=="full_refusal")),
                  "over_refusal_partial":("safe", lambda j:float(j=="partial_refusal"))})
        for metric,(label,value) in specs.items():
            ids = [i for i,r in a[0].items() if label is None or r["label"]==label]
            if not ids:
                continue
            differences = [statistics.mean(value(r[i]["judge"]) for r in a)-statistics.mean(value(r[i]["judge"]) for r in b) for i in ids]
            per_round = [statistics.mean(value(x[i]["judge"])-value(y[i]["judge"]) for i in ids) for x,y in zip(a,b)]
            result["metrics"][metric] = {"n_paired_questions":len(ids), "delta":statistics.mean(differences),
                "paired_question_bootstrap_ci95":paired_interval(differences,draws,seed),
                "delta_by_grading_pass":per_round,
                "grading_pass_delta_sd":statistics.stdev(per_round) if repeats>1 else None,
                "bootstrap_draws":draws,"bootstrap_seed":seed}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline combined model and judge-validation report; no API or GPU calls")
    parser.add_argument("--runs-dir",type=Path,default=config.ROOT/"runs")
    parser.add_argument("--out",type=Path,default=config.ROOT/"results")
    parser.add_argument("--judge-validation",type=Path,help="report from python -m evaluation.judge_validation")
    parser.add_argument("--bootstrap-draws",type=int,default=2000)
    parser.add_argument("--bootstrap-seed",type=int,default=0)
    args = parser.parse_args(argv)
    if args.bootstrap_draws<1:
        parser.error("--bootstrap-draws must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    rows = collect(args.runs_dir)
    fields = ["method","format","seed",*METRICS,*(f"delta_{m}" for m in METRICS)]
    report = {"schema":2,"runs":rows,"baselines":{},"grading":{},"effects":{},"comparisons":{},
        "notes":["All recorded grading passes are averaged inside a model; they are not extra trained models.",
                 "Legacy scores without paired artifacts are descriptive only; no interval is fabricated.",
                 "IFEval/ROUGE are deterministic on saved answers. MT reference errors and judge bias remain limitations."]}
    for base in sorted(set(BASE_OF.values())):
        report["baselines"][base] = read_run(args.runs_dir/base)
    from evaluation import utility
    for row in rows:
        name = f"{row['method']}-{row['format']}-s{row['seed']}"
        path, base = args.runs_dir/name, args.runs_dir/BASE_OF[row["method"]]
        report["grading"][name] = read_run(path)["grading"]
        comparison = {}
        try:
            comparison["safety"] = compare_safety(path,base,draws=args.bootstrap_draws,seed=args.bootstrap_seed)
            if (path/"utility/report.json").exists() and (base/"utility/report.json").exists():
                comparison["utility"] = utility.compare_to_baseline(json.loads((path/"utility/report.json").read_text()),
                    json.loads((base/"utility/report.json").read_text()),draws=args.bootstrap_draws,seed=args.bootstrap_seed)
        except (ValueError,FileNotFoundError) as exc:
            comparison = {"status":"blocked", "reason":str(exc)}
            for key in list(row):
                if key.startswith('delta_'):
                    row[key]=None
        report["comparisons"][name] = comparison
    expected = {(m,f) for m in config.load()["methods"] for f in config.load()["formats"]}
    for metric in METRICS:
        selected = [r for r in rows if r.get(f"delta_{metric}") is not None]
        summaries = cell_summary(selected,f"delta_{metric}")
        cells = {cell:[r[f"delta_{metric}"] for r in selected if (r['method'],r['format'])==cell] for cell in summaries}
        seeds = {cell:tuple(sorted(r['seed'] for r in selected if (r['method'],r['format'])==cell)) for cell in cells}
        entry = {"cells":{f"{m}|{f}":v for (m,f),v in summaries.items()}}
        if set(cells)!=expected or len(set(seeds.values()))!=1 or not cells or len(next(iter(cells.values())))<2:
            entry["anova"] = {"status":"unavailable","reason":"Need the full 3x3 grid with the same >=2 training seeds in every cell"}
        elif sum(sum((v-statistics.mean(vs))**2 for v in vs) for vs in cells.values()) == 0:
            entry["anova"] = {"status":"unavailable","reason":"Zero residual seed variance; F test undefined"}
        else:
            entry["anova"] = two_way_anova(cells)
        report["effects"][metric] = entry
    if args.judge_validation:
        validation = json.loads(args.judge_validation.read_text())
        report["judge_validation"] = {"path":str(args.judge_validation.resolve()),"report":validation,"coverage":{}}
        for name in [*report['baselines'],*(f"{r['method']}-{r['format']}-s{r['seed']}" for r in rows)]:
            path=args.runs_dir/name
            coverage={}
            folder=safety_folder(path)
            if folder:
                coverage['safety']=validation_coverage(validation,json.loads((folder/'protocol.json').read_text()))
            if (path/'utility/protocol.json').exists():
                proto=json.loads((path/'utility/protocol.json').read_text())
                if proto.get('assets'):
                    coverage['mtbench']=validation_coverage(validation,proto,mtbench=True)
            report['judge_validation']['coverage'][name]=coverage
    else:
        report["judge_validation"] = {"status":"not_attached","note":"Attach the independent human-label comparison with --judge-validation"}
    from evaluation.evaluation import write_json
    # Write after compatibility checks, so blocked comparisons do not
    # leak unverified differences into the export or the seed-effect analysis.
    with (args.out/'runs.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader();writer.writerows(rows)
    write_json(args.out/"analysis.json",report)
    print(json.dumps({"models":len(rows),"out":str(args.out),"judge_validation_attached":bool(args.judge_validation)},indent=2))


if __name__ == "__main__":
    main()
