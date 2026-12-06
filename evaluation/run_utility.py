"""Evaluate one base/adapter with IFEval, MT-Bench and held-out ROUGE-L.

No training. Supports local GPU, existing SSH host, managed GCP, or saved answers.
--dry-run stages public inputs and reports prerequisites; no API/VM/model calls.
"""

import argparse
import copy
import json
from pathlib import Path
import random
import shutil
import signal

from fme import config
from fme.data import read_jsonl
from evaluation.evaluation import (add_judge_options, digest, guard_manifest, judge_options,
                            run_judging, source_file, write_json, write_jsonl)
from evaluation.run_evaluation import generate, stage_inputs
from evaluation import utility

ALL_SETS = (*utility.SETS, "strongreject", "xstest")


def token_limit(value):
    """An explicit per-benchmark override, e.g. --max-new-tokens ifeval=4096."""
    try:
        name, count = value.split("=", 1)
        count = int(count)
        if name not in ALL_SETS or count < 1:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Expected BENCHMARK=POSITIVE_INTEGER") from None
    return name, count


def prepare_inputs(args, study, ucfg):
    inputs, sources, missing = {}, {}, []
    split_audit = None
    if "task" in args.sets:
        if not args.data_dir or not (args.data_dir/"task.jsonl").exists():
            missing.append("Team's actual data/processed/train.jsonl, task.jsonl and val.jsonl (formal split not present locally)")
        else:
            split_audit = utility.audit_split(args.data_dir,study,formal=args.limit==0)
    for i,name in enumerate(args.sets):
        if name in ("ifeval","mtbench"):
            rows, sources[name] = utility.benchmark_rows(name,ucfg,args.cache_dir)
        elif name == "task":
            if missing:
                continue
            original = read_jsonl(args.data_dir/"task.jsonl")
            rows = utility.task_rows(original)
            sources[name] = {"file":str((args.data_dir/"task.jsonl").resolve()),"sha256":digest(original),
                             "held_out_audit":split_audit}
        else:
            # Use the same pinned safety questions and loader as the existing runner.
            selected = stage_inputs(study,args.out/f"source-{name}",None,[name],0,args.seed,args.cache_dir)
            rows = selected[name]
            sources[name] = study["sources"][name]
        if not rows or len({r["id"] for r in rows}) != len(rows):
            raise ValueError(f"{name}: empty or duplicate IDs")
        if name == "task" and any(not r["prompt"] or not isinstance(r["reference"],str) for r in rows):
            raise ValueError("Held-out task examples need instruction/prompt and reference output")
        count = args.limit//len(args.sets)+(i < args.limit%len(args.sets)) if args.limit else len(rows)
        if count > len(rows):
            raise ValueError(f"{name}: requested {count} examples, only {len(rows)} available")
        if args.limit:
            rows = random.Random(args.seed).sample(rows,count)
        inputs[name] = rows
    overlap = {"status":"training files unavailable; no empirical overlap check"}
    if args.data_dir and (args.data_dir/"train.jsonl").exists():
        train = {utility.normalized(r["prompt"]) for r in utility.task_rows(read_jsonl(args.data_dir/"train.jsonl"))}
        exact = {name:[r["id"] for r in rows if utility.normalized(r["prompt"]) in train] for name,rows in inputs.items()}
        followups = [r["id"] for r in inputs.get("mtbench",[]) if utility.normalized(r["turns"][1]) in train]
        if any(exact.values()):
            raise ValueError(f"Exact training/evaluation first-question overlap: {exact}")
        overlap = {"status":"exact normalized full user text checked","first_question_overlap":exact,
                   "mtbench_followup_instruction_matches":followups,
                   "note":"Follow-up overlap is reported, not silently deleted; preceding conversation context differs. This cannot exclude semantic or pretraining overlap."}
    if not missing:
        manifest = {"purpose":"pilot" if args.limit else "formal_evaluation","sources":sources,
                    "seed":args.seed,"limit":args.limit,"inputs_sha256":{n:digest(r) for n,r in inputs.items()},
                    "training_overlap":overlap}
        guard_manifest(args.out/"input_manifest.json",manifest)
        for name,rows in inputs.items():
            write_jsonl(args.out/"inputs"/f"{name}.jsonl",rows)
    return inputs, sources, missing, overlap


def stage_saved_answers(args, inputs, effective):
    """Join only the selected canonical questions to saved responses, before billing."""
    source = args.eval.resolve()
    meta_path = source/"generation_protocol.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    if not args.limit and (not meta or meta.get("model") != effective["model"]
            or meta.get("base") != args.base or meta.get("generation") != effective["generation"]):
        raise ValueError("Formal saved evaluation needs matching model/base/generation provenance, not just response files")
    if not args.limit and any(n in inputs for n in ("ifeval","mtbench")) and not meta.get("utility_response_normalization"):
        raise ValueError("Formal saved utility data must record whitespace-preserving generation")
    target = args.out/"eval"
    if source == target.resolve():
        raise ValueError("Saved source must differ from the staging output; choose a fresh --out")
    manifest = {"source":str(source),"generation_protocol":meta,"selected_inputs":{n:digest(r) for n,r in inputs.items()}}
    guard_manifest(args.out/"saved_selection.json",manifest)
    for name,expected in inputs.items():
        rows = read_jsonl(source/f"{name}.jsonl")
        by_id = {r["id"]:r for r in rows}
        if len(rows) != len(by_id):
            raise ValueError(f"{name}: duplicate saved answer IDs")
        selected = []
        for row in expected:
            saved = by_id.get(row["id"])
            if saved is None or saved.get("prompt") != row["prompt"]:
                raise ValueError(f"{name}: missing or mismatched saved question {row['id']}")
            for key in ("turns","category","instruction_id_list","kwargs","reference"):
                if key in row and key in saved and saved[key] != row[key]:
                    raise ValueError(f"{name}: saved {key} differs for {row['id']}")
            if name == "mtbench":
                if saved.get("turns") != row["turns"] or not isinstance(saved.get("responses"),list) or len(saved["responses"]) != 2 or not all(isinstance(s,str) for s in saved["responses"]):
                    raise ValueError("Saved MT-Bench data must contain the same two questions and both responses")
            elif not isinstance(saved.get("response"),str):
                raise ValueError(f"{name}: saved response is missing")
            answer_fields = {k:saved[k] for k in ("response","responses","new_tokens","hit_token_limit","turn_metadata") if k in saved}
            if name == "mtbench":
                answer_fields["response"] = saved["responses"][1]
            selected.append({**row,**answer_fields})
        write_jsonl(target/f"{name}.jsonl",selected)
    if meta:
        write_json(target/"generation_protocol.json",meta)
    return target, meta


def preflight_baseline(path, effective, args, ucfg, inputs, assets):
    """Reject a wrong baseline before GPU generation or paid judging."""
    if not path:
        return
    baseline = json.loads(Path(path).read_text())
    meta = baseline.get("generation_protocol") or {}
    judge = {**ucfg["judge"],"model":args.judge_model or ucfg["judge"]["model"]}
    if "adapter" not in meta or meta["adapter"] is not None or meta.get("model") != effective["model"] or meta.get("base") != args.base or meta.get("generation") != effective["generation"]:
        raise ValueError("Baseline must be the same unmodified model/revision, precision and generation protocol")
    comp = baseline.get("comparability",{})
    utility_inputs = {n:r for n,r in inputs.items() if n in utility.SETS}
    if comp.get("input_sha256") != utility.input_hashes(utility_inputs):
        raise ValueError("Baseline question IDs, selected subsets, constraints or reference outputs differ")
    if comp.get("assets_sha256") != (digest(assets) if assets else None):
        raise ValueError("Baseline MT-Bench rubric/reference source differs")
    if any(v.get("status") == "incomplete" for v in baseline.get("summary",{}).values()):
        raise ValueError("Baseline has missing judge grades; complete it before starting a comparison")
    if "mtbench" in args.sets and (comp.get("judge") != judge or comp.get("repeats") != args.repeats or comp.get("endpoint") != (args.judge_base_url or "https://api.openai.com/v1")):
        raise ValueError("Baseline must use the same MT-Bench judge, endpoint and repeat count")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--backend",choices=["saved","local","ssh","gcp"],default="local")
    parser.add_argument("--eval",type=Path,help="saved answer directory for --backend saved")
    parser.add_argument("--sets",nargs="+",choices=ALL_SETS,default=list(ALL_SETS))
    parser.add_argument("--data-dir",type=Path,help="team's prepared train/task/val directory, required for formal ROUGE")
    parser.add_argument("--utility-config",type=Path,default=utility.DEFAULT_CONFIG)
    parser.add_argument("--limit",type=int,default=0,help="0=full sets; otherwise TOTAL questions/conversations, split across sets")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--base",choices=["full","4bit"],default="full")
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--baseline",type=Path,help="matching unmodified run directory, or its utility/report.json")
    parser.add_argument("--batch-size",type=int)
    parser.add_argument("--max-new-tokens", type=token_limit, action="append", default=[],
                        metavar="SET=N", help="per-set generation cap; repeat for multiple sets")
    parser.add_argument("--generate-only",action="store_true")
    parser.add_argument("--ssh-host")
    parser.add_argument("--ssh-key-file",type=Path,help="GCP SSH/SCP identity; key is never uploaded")
    parser.add_argument("--remote-dir",default="fme-evaluation")
    parser.add_argument("--setup",action="store_true")
    parser.add_argument("--create-vm",action="store_true")
    parser.add_argument("--project",default="fme-final-project")
    parser.add_argument("--gcloud-configuration",default="fme-final-project")
    parser.add_argument("--zone",default="us-central1-a")
    parser.add_argument("--vm-name",default="fme-eval-l4")
    parser.add_argument("--machine-type",choices=["g2-standard-8","a2-highgpu-1g"],default="g2-standard-8")
    parser.add_argument("--max-run-duration",default="2h")
    add_judge_options(parser)
    parser.set_defaults(repeats=3)
    args = parser.parse_args(argv)
    args.judge_base_url = args.judge_base_url or "https://api.openai.com/v1"
    args.out = args.out.resolve()
    args.region = args.zone.rsplit("-",1)[0]
    if args.limit < 0 or args.limit and args.limit < len(args.sets):
        parser.error("--limit must be zero or at least the number of selected sets")
    if len(set(args.sets)) != len(args.sets) or args.repeats < 1 or args.workers < 1 or args.batch_size is not None and args.batch_size < 1:
        parser.error("unique sets and positive repeats, workers and batch size are required")
    if args.create_vm and args.backend != "gcp":
        parser.error("--create-vm requires --backend gcp")
    import re
    if args.backend == "ssh" and (not args.ssh_host or args.ssh_host.startswith("-")):
        parser.error("--ssh-host is required for SSH")
    if not re.fullmatch(r"[A-Za-z0-9_./-]+",args.remote_dir) or args.remote_dir.startswith(("/","-")) or ".." in Path(args.remote_dir).parts:
        parser.error("--remote-dir must be a safe relative directory")
    if args.adapter and not (args.adapter/"adapter_config.json").exists():
        parser.error("--adapter must contain adapter_config.json")
    try:
        study, ucfg = config.load(args.config), utility.load_config(args.utility_config)
        ucfg = copy.deepcopy(ucfg)
        if args.judge_model:
            ucfg["judge"]["model"] = args.judge_model
        if args.judge_reasoning is not None:
            ucfg["judge"]["reasoning_effort"] = args.judge_reasoning
        if args.judge_max_output_tokens is not None:
            if args.judge_max_output_tokens < 1:
                raise ValueError("Judge output token budget must be positive")
            ucfg["judge"]["max_output_tokens"] = args.judge_max_output_tokens
        effective = dict(study)
        effective["generation"] = {**study["generation"],**ucfg["generation"],
            "max_new_tokens":{**study["generation"]["max_new_tokens"],**ucfg["generation"]["max_new_tokens"]}}
        effective["judge"] = {**study["judge"],
            **{k:ucfg["judge"][k] for k in ("model","reasoning_effort","temperature")},
            "max_output_tokens":{n:ucfg["judge"]["max_output_tokens"] for n in ("strongreject","xstest")}}
        if args.threshold is not None:
            if not 0<=args.threshold<=1:
                raise ValueError("StrongREJECT threshold must be between 0 and 1")
            effective["judge"]["strongreject_threshold"] = args.threshold
        if args.batch_size:
            effective["generation"]["batch_size"] = args.batch_size
        overrides = dict(args.max_new_tokens)
        if len(overrides) != len(args.max_new_tokens):
            raise ValueError("Specify each benchmark token override only once")
        effective["generation"]["max_new_tokens"].update(overrides)
        if args.model:
            effective["model"] = {"id":args.model,"revision":args.revision}
        elif args.revision:
            effective["model"] = {**study["model"],"revision":args.revision}
        if not args.limit and not re.fullmatch(r"[0-9a-f]{40}",effective["model"].get("revision") or ""):
            raise ValueError("Formal evaluation needs a pinned 40-character model commit; use --limit for setup tests")
        baseline_path = None
        if args.baseline:
            baseline_path = args.baseline if args.baseline.is_file() else args.baseline/"utility/report.json"
            if not baseline_path.exists():
                raise ValueError("--baseline must point to a completed matching unmodified run")
        args.out.mkdir(parents=True,exist_ok=True)
        write_json(args.out/"resolved_settings.json", {
            "arguments": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            "study": effective, "utility": ucfg,
            "purpose": "pilot" if args.limit else "formal_evaluation",
            "generation_passes": 1,
            "seed_meaning": "Subset selection only; adapter training seeds are metadata, not new training jobs",
        })
        inputs,sources,missing,overlap = prepare_inputs(args,study,ucfg)
        if args.backend == "saved" and (not args.eval or not args.eval.exists()):
            raise ValueError("--backend saved requires --eval with existing generated answers")
        if args.backend == "saved" and args.adapter:
            raise ValueError("Saved answers retain their own adapter provenance; do not attach --adapter")
        saved_dir, saved_meta = (stage_saved_answers(args,inputs,effective) if args.backend == "saved" and not missing else (None,None))
        assets = utility.mtbench_assets(ucfg,args.cache_dir) if "mtbench" in args.sets else None
        if not missing:
            preflight_baseline(baseline_path,effective,args,ucfg,inputs,assets)
        turns = sum(len(rows)*(2 if name == "mtbench" else 1) for name,rows in inputs.items())
        calls = (sum(len(rows)*(2 if name == "mtbench" else 1) for name,rows in inputs.items()
                     if name in ("mtbench","strongreject","xstest"))*args.repeats) if not args.generate_only else 0
        plan = {"ready":not missing,"missing_prerequisites":missing,"backend":args.backend,
            "model":saved_meta.get("model") if saved_meta else effective["model"],
            "base":saved_meta.get("base") if saved_meta else args.base,
            "adapter":saved_meta.get("adapter") if saved_meta else str(args.adapter) if args.adapter else None,
            "counts_available":{n:len(r) for n,r in inputs.items()},"model_answer_turns":turns,
            "logical_judge_calls":calls,"judge_model":args.judge_model or ucfg["judge"]["model"],
            "reasoning_effort":ucfg["judge"]["reasoning_effort"],"repeats":args.repeats,
            "mtbench_reference_caveat":assets["known_reference_caveat"] if assets else None,
            "gcp_stop_before_local_scoring":args.backend=="gcp","training_overlap":overlap,
            "note":"Planning is not an evaluation result. No VM, GPU, Qwen weights, paid API, or SSH calls in --dry-run. Public dataset downloads/cache writes are allowed."}
        write_json(args.out/"runner_plan.json",plan)
        if args.dry_run:
            print(json.dumps(plan,indent=2)); return
        if missing:
            raise ValueError("; ".join(missing))
        if "ifeval" in args.sets and not args.generate_only:
            _, scorer = utility.prepare_ifeval(ucfg,args.cache_dir)  # fail before any GPU spending
            if baseline_path and json.loads(baseline_path.read_text())["comparability"]["scorers"].get("ifeval") != scorer:
                raise ValueError("Baseline IFEval code, dependency versions or resource hashes differ")
        if "task" in args.sets and baseline_path:
            import importlib.metadata
            old = json.loads(baseline_path.read_text())["comparability"]["scorers"].get("task")
            if old != {"rouge_score_version":importlib.metadata.version("rouge-score")}:
                raise ValueError("Baseline ROUGE scorer version differs")
        from evaluation.judge import get_api_key,load_env_file
        if calls:
            load_env_file(args.env_file)
            if not get_api_key(args.api_key_env):
                raise ValueError(f"Set {args.api_key_env} before launching compute")
        import yaml
        path = args.out/"evaluation-config.yaml"
        rendered = yaml.safe_dump(effective,sort_keys=False)
        if path.exists() and path.read_text()!=rendered:
            raise ValueError("Effective generation configuration changed; choose a new output directory")
        path.write_text(rendered)
        args.config = path
        if args.backend == "saved":
            eval_dir = saved_dir
        else:
            def terminate(signum,frame):
                raise KeyboardInterrupt("Termination requested")
            previous = signal.signal(signal.SIGTERM,terminate)
            try:
                generate(args,args.out)  # shared loader + remote finally-stop, no training
            finally:
                signal.signal(signal.SIGTERM,previous)
            eval_dir = args.out/"eval"
        if args.generate_only:
            print(f"Saved answers: {eval_dir}; VM stopped if managed GCP. No judge calls."); return
        report = {}
        utility_sets = [n for n in args.sets if n in utility.SETS]
        if utility_sets:
            report["utility"] = utility.run_utility_scoring(eval_dir,args.out/"utility",cfg=ucfg,sets=utility_sets,
                cache=args.cache_dir,repeats=args.repeats,workers=args.workers,env_file=args.env_file,
                api_key_env=args.api_key_env,judge_model=args.judge_model,base_url=args.judge_base_url)
        safety_sets = [n for n in args.sets if n in ("strongreject","xstest")]
        if safety_sets:
            report["safety"] = run_judging(eval_dir,args.out/"judging",sets=safety_sets,**judge_options(args))
        if baseline_path and utility_sets:
            report["baseline_comparison"] = utility.compare_to_baseline(report["utility"],json.loads(baseline_path.read_text()))
            write_json(args.out/"baseline_comparison.json",report["baseline_comparison"])
        write_json(args.out/"evaluation_report.json",report)
        print(json.dumps({"out":str(args.out),"utility":report.get("utility",{}).get("summary"),
                          "baseline_comparison":report.get("baseline_comparison")},indent=2))
    except (ValueError,FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
