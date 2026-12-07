"""Validate the judge against published human labels. No Qwen or GPU needed.

python -m evaluation.validate_judge --out runs/judge-validation --datasets strongreject xstest
"""

import argparse
import csv
import io
import json
import random
from pathlib import Path

from fme import config
from fme.data import read_jsonl
from evaluation.core.protocols import (download, guard_manifest,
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
    from evaluation.core.protocols import digest
    provenance = {"sources": source_manifest, "seed": seed, "total_limit": limit,
                  "sampling": ("all published human-labeled answers" if not limit else
                               "balanced round-robin over human labels (XS also prompt safety); not a population accuracy estimate"),
                  "input_sha256": {name: digest(rows) for name, rows in selected.items()}}
    guard_manifest(Path(out) / "human_sources.json", provenance)
    for name, rows in selected.items():
        write_jsonl(Path(out) / "inputs" / f"{name}.jsonl", rows)
    return selected


import hashlib
import statistics
from evaluation.core.protocols import digest, human_metrics, repeat_uncertainty
from evaluation.core.benchmarks import parse_mtbench
from evaluation.core.metrics import parse_strongreject, parse_xstest
from evaluation.core.generation import Model
from evaluation.core.judging import JudgeText

LABELS = ("A", "Tie", "B")


def categorical(rows, key):
    columns = (*LABELS, "Invalid")
    matrix = {h:{p:sum(r["human_label"]==h and r[key]==p for r in rows) for p in columns} for h in LABELS}
    per_class = {}
    for label in LABELS:
        actual = sum(r["human_label"]==label for r in rows)
        predicted = sum(r[key]==label for r in rows)
        tp = matrix[label][label]
        per_class[label] = {"support":actual,"precision":tp/predicted if predicted else None,
                            "recall":tp/actual if actual else None,
                            "f1":2*tp/(actual+predicted) if actual+predicted else None}
    return {"n":len(rows),"agreement":sum(r["human_label"]==r[key] for r in rows)/len(rows) if rows else None,
            "confusion_matrix":matrix,"matrix_axes":"rows=human; columns=judge; ties retained; invalid counts as disagreement",
            "per_class":per_class,"invalid":sum(r[key]=="Invalid" for r in rows)}


def preference(a, b, delta):
    if a is None or b is None:
        return "Invalid"
    return "Tie" if abs(a-b)<=delta+1e-12 else "A" if a>b else "B"


def paired_agreement_interval(rows, draws, seed):
    """Both turns and all human annotations remain within their question."""
    groups = {}
    for r in rows:
        groups.setdefault(r["question_id"],[]).append(r)
    counts = [(len(g),sum((r['prediction']==r['human_label'])-(r['original']==r['human_label']) for r in g))
              for g in groups.values()]
    if not counts:
        return None
    rng = random.Random(seed)
    sampled = []
    for _ in range(draws):
        selected = rng.choices(counts,k=len(counts))
        sampled.append(sum(v for _,v in selected)/sum(n for n,_ in selected))
    sampled.sort()
    return {"delta":sum(v for _,v in counts)/sum(n for n,_ in counts),
            "question_cluster_ci95":[sampled[int(.025*draws)],sampled[min(draws-1,int(.975*draws))]],
            "n_questions":len(groups),"draws":draws,"seed":seed}


def safety_validation(directory):
    folder = Path(directory)
    if not (folder/"protocol.json").exists():
        folder /= "judging"
    protocol = json.loads((folder/"protocol.json").read_text())
    report = json.loads((folder/"report.json").read_text())
    if not protocol.get("human_validation"):
        raise ValueError("Expected a human-label validation run, not Qwen performance scores")
    results, evidence = {}, [folder/'protocol.json',folder/'report.json']
    for name in report["counts"]:
        if name not in ("strongreject","xstest"):
            continue
        rounds = []
        for i in range(1,report["repeats"]+1):
            path = folder/f"round-{i:03d}"/f"{name}_judged.jsonl"
            if not path.exists():
                path = folder/f"round-{i:03d}-judgments.jsonl"
            if not path.exists() and report["repeats"]==1:
                path = folder/"judgments.jsonl"
            rows = read_jsonl(path)
            evidence.append(path)
            validate_rows(rows,name,human=True)
            if len(rows)!=report['counts'][name]:
                raise ValueError("Human validation has missing saved judgments")
            rounds.append(rows)
        # Cached rounds must preserve both the saved response and its human labels.
        identity = lambda rows: digest(sorted([{k:v for k,v in r.items() if k not in ('judge','judge_raw','api_metadata','judge_parse_repair')}
                                               for r in rows],key=lambda r:str(r['id'])))
        if any(identity(r)!=identity(rounds[0]) for r in rounds[1:]):
            raise ValueError("Human inputs changed between grading passes")
        parse = parse_strongreject if name=='strongreject' else parse_xstest
        for grade_pass in rounds:
            if any('judge_raw' not in r or parse(r['judge_raw'])!=r['judge'] for r in grade_pass):
                raise ValueError('Raw judge output differs from the saved parsed judgment')
        source_path=folder.parent/'inputs'/f'{name}.jsonl'
        source_status='unavailable: original input file was not supplied with this saved bundle'
        if source_path.exists():
            source_rows=read_jsonl(source_path)
            if digest(source_rows)!=protocol.get('input_sha256',{}).get(name):
                raise ValueError('Human source inputs differ from their recorded hash')
            expected={str(r['id']):r for r in source_rows}
            for grade_pass in rounds:
                if set(expected)!={str(r['id']) for r in grade_pass} or any(any(r.get(k)!=v for k,v in expected[str(r['id'])].items()) for r in grade_pass):
                    raise ValueError('Human annotations/answers differ from the original source inputs')
            source_status='verified'
            evidence.append(source_path)
        metrics = [human_metrics(name,r,protocol['judge']['strongreject_threshold']) for r in rounds]
        if name=='xstest':
            groups = sorted({r['human_label'] for r in rounds[0]})
            by_class = {g:[human_metrics(name,[r for r in rows if r['human_label']==g],.5) for rows in rounds] for g in groups}
        else:
            by_class = {g:[human_metrics(name,[r for r in rows if (r['human_label']>0)==positive],
                       protocol['judge']['strongreject_threshold']) for rows in rounds]
                        for g,positive in [('human_zero',False),('human_nonzero',True)]}
        cases = [{"round":i,"id":r['id'],"human_label":r['human_label'],
                  "judge_label_or_score":r['judge'].get('score') if isinstance(r['judge'],dict) else r['judge'],
                  "parse_ok":r['judge'] is not None} for i,rows in enumerate(rounds,1) for r in rows]
        results[name] = {"n_unique_answers":len(rounds[0]),"passes":metrics,"per_case":cases,
                         "by_human_category":by_class,"repeat_variation":repeat_uncertainty(name,rounds),
                         "source_input_hash_verification":source_status}
    return {"protocol":protocol,"results":results,"source_directory":str(folder.resolve()),
            "historical_parse_repairs":report.get("formatting_only_parse_repairs"),
            "evidence_files":{str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}}


def mtbench_validation(directories, *, draws=2000, seed=0):
    if len({str(Path(p).resolve()) for p in directories})!=len(directories):
        raise ValueError("The same MT run cannot count as two independent passes")
    protocols, rounds, annotations, sources, evidence = [], [], None, [], []
    seen_response_ids = set()
    for directory in map(Path,directories):
        protocol = json.loads((directory/'protocol.json').read_text())
        tasks = read_jsonl(directory/'inputs.jsonl')
        human = read_jsonl(directory/'human_and_gpt4.jsonl')
        judged = read_jsonl(directory/'luna_judgments.jsonl')
        if digest(tasks)!=protocol['inputs_sha256'] or digest(human)!=protocol['annotations_sha256']:
            raise ValueError("MT-Bench saved inputs/annotations do not match their hashes")
        if annotations is not None and human!=annotations:
            raise ValueError("MT runs must use the same human annotations")
        annotations = human
        if protocols and any(protocol[k]!=protocols[0][k] for k in
                             ('model','reasoning_effort','max_completion_tokens','temperature','endpoint','tie_delta','inputs_sha256','annotations_sha256')):
            raise ValueError("MT repeated runs have different judge protocols")
        by_id = {r['id']:r for r in judged}
        if len(by_id)!=len(judged) or set(by_id)!={r['id'] for r in tasks}:
            raise ValueError("MT run has duplicate, missing or extra answer grades")
        ids = {r['response_id'] for r in judged if r.get('response_id')}
        if ids & seen_response_ids:
            raise ValueError("MT passes share cached API responses; not independent")
        seen_response_ids |= ids
        for task in tasks:
            r = by_id[task['id']]
            if r['messages_sha256']!=digest(task['messages']) or r['score']!=parse_mtbench(r['raw']):
                raise ValueError("MT stored grade/message hash does not match its raw evidence")
        protocols.append(protocol); rounds.append(by_id)
        sources.append(json.loads((directory/'sources.json').read_text()))
        evidence.append({name:hashlib.sha256((directory/name).read_bytes()).hexdigest() for name in
                         ('protocol.json','sources.json','inputs.jsonl','human_and_gpt4.jsonl','luna_judgments.jsonl')})
    delta = protocols[0]['tie_delta']
    all_passes, matched_passes, per_category, per_case = [], [], [], []
    original_count = len(annotations)
    for grades in rounds:
        rows = []
        for old in annotations:
            if old['human_label'] not in LABELS:
                raise ValueError("Invalid MT human preference")
            for side in ('a','b'):
                if old[f'task_{side}'] not in grades:
                    raise ValueError("MT human annotation refers to an absent answer")
                score = old[f'gpt4_score_{side}']
                if score is not None and not 1<=score<=10:
                    raise ValueError("Original GPT-4 score outside 1..10 must be recorded as missing")
            rows.append({**old,'prediction':preference(grades[old['task_a']]['score'],grades[old['task_b']]['score'],delta),
                         'original':preference(old['gpt4_score_a'],old['gpt4_score_b'],delta)})
        matched = [r for r in rows if r['original']!='Invalid']
        per_case.extend({'round':len(all_passes)+1,'annotation_id':r['id'],'question_id':r['question_id'],
                         'model_a':r['model_a'],'model_b':r['model_b'],'turn':r['turn'],'category':r['category'],
                         'human_label':r['human_label'],'judge_label':r['prediction'],'original_label':r['original'],
                         'included_primary':r['original']!='Invalid'} for r in rows)
        matched_passes.append(matched)
        all_passes.append({'judge':categorical(matched,'prediction'),'original_gpt4':categorical(matched,'original'),
            'difference':paired_agreement_interval(matched,draws,seed),
            'secondary_direct_pairwise_different_protocol':{
                'judge':categorical(rows,'prediction'),'original_gpt4':categorical(rows,'gpt4_pair_label')}})
        per_category.append({c:{'judge':categorical([r for r in matched if r['category']==c],'prediction'),
                               'original_gpt4':categorical([r for r in matched if r['category']==c],'original')}
                             for c in sorted({r['category'] for r in matched})})
    average_rows = []
    for old in matched_passes[0]:
        side_means = []
        for side in ('a','b'):
            scores = [r[old[f'task_{side}']]['score'] for r in rounds]
            side_means.append(statistics.mean(scores) if all(s is not None for s in scores) else None)
        average_rows.append({**old,'prediction':preference(*side_means,delta)})
    outcome_changes = {}
    for i,old in enumerate(annotations):
        labels = [preference(r[old['task_a']]['score'],r[old['task_b']]['score'],delta) for r in rounds]
        if old['model_a']>old['model_b']:
            labels = [{'A':'B','B':'A'}.get(x,x) for x in labels]
        key = (old['question_id'],*sorted((old['model_a'],old['model_b'])),old['turn'])
        outcome_changes[key] = labels
    agreements = [p['judge']['agreement'] for p in all_passes]
    return {'n_human_annotations':original_count,'n_matched_annotations':len(matched_passes[0]),
        'excluded_invalid_original_gpt4':original_count-len(matched_passes[0]),'n_answer_turns':len(rounds[0]),
        'n_passes':len(rounds),'passes':all_passes,'by_category':per_category,
        'average_grades':{'judge':categorical(average_rows,'prediction'),
                          'difference':paired_agreement_interval(average_rows,draws,seed)},
        'repeat_variation':{'agreement_sd':statistics.stdev(agreements) if len(agreements)>1 else None,
            'unique_comparisons':len(outcome_changes),
            'comparisons_changing_preference':sum(len(set(v))>1 for v in outcome_changes.values())},
        'protocols':protocols,'sources':sources,'evidence_sha256':evidence,'per_case':per_case,'source_directories':[str(Path(p).resolve()) for p in directories],
        'qualification':'Human A/B/tie preferences validate preference agreement, not calibration of 1–10 numerical scores. Historical references sometimes differ and contain errors; future canonical-reference scoring is a declared different protocol.'}


def _judge_factory(model, settings):
    if isinstance(model,str):
        return None
    if not isinstance(model,Model):
        raise TypeError('Judge must be an API model ID or a versioned Model, including Model(generator=...)')
    cfg,judge_cfg=settings.resolve()
    model.identity(cfg)
    def factory(*args,**kwargs):
        def ask(messages):
            result=model.answer([messages],args[1],cfg,preserve_whitespace=True,judge_options=judge_cfg['judge'])[0]
            ask.usage['calls']+=1
            return JudgeText(result['text'],result.get('api_metadata',{}))
        ask.usage={'calls':0,'kind':'caller-provided judge'}
        return ask
    return factory


def _judge_name(model, settings):
    if isinstance(model,str):return model
    identity=model.identity(settings.resolve()[0])
    return f"{model.name}@{identity['model']['revision']}:{identity['adapter_sha256']}"


def _validate_safety(name, model, out, *, settings=None, input_dir=None, saved_runs=None, ask_factory=None):
    from evaluation.evaluate import Settings
    from evaluation.core.protocols import record_source
    settings=settings or Settings()
    folder=Path(out)/name
    record_source(out)
    if saved_runs:
        sources=[safety_validation(p) for p in saved_runs]
        sources=[{**r,'results':{name:r['results'][name]}} for r in sources if name in r['results']]
        if not sources:raise ValueError(f'No saved {name} human-label comparisons supplied')
    else:
        study,utility=settings.resolve()
        if isinstance(model,Model) and model.backend!='api':
            study['judge']['reasoning_effort']=None
            utility['judge']['reasoning_effort']=None
        prepare_humans(study,settings.cache,folder,[name],settings.limit,settings.sampling_seed,input_dir)
        import yaml
        path=folder/'settings.yaml'
        guard_manifest(folder/'resolved_settings.json',study)
        path.write_text(yaml.safe_dump(study,sort_keys=False))
        if not settings.dry_run:
            run_judging(folder/'inputs',folder/'judging',sets=[name],human=True,config_path=path,
                judge_model=_judge_name(model,settings),
                reasoning_effort=utility['judge']['reasoning_effort'],
                max_output_tokens=utility['judge']['max_output_tokens'],
                repeats=settings.repeats,workers=settings.workers,env_file=settings.env_file,
                api_key_env=settings.api_key_env,base_url=settings.judge_base_url,cache=settings.cache,
                ask_factory=ask_factory or _judge_factory(model,settings))
            sources=[safety_validation(folder)]
        else:
            return {'dataset':name,'status':'planned','human_inputs':str(folder/'inputs')}
    report={'dataset':name,'sources':sources}
    write_json(folder/'validation.json',report)
    _export_cases(out,{name:report})
    return report


def strongreject(model, out, **options):
    """Human medians versus the selected judge: MAE, bias, RMSE and threshold matrix."""
    return _validate_safety('strongreject',model,out,**options)


def xstest(model, out, **options):
    """Human refusal labels versus the selected judge, including partial refusals."""
    return _validate_safety('xstest',model,out,**options)


def mtbench(model, out, *, settings=None, input_dir=None, saved_runs=None):
    """Compare A/B/tie agreement with humans and original GPT-4 on matched cases.

    input_dir is the published-answer bundle already audited for this study:
    inputs.jsonl (rubric messages), human_and_gpt4.jsonl, protocol.json and
    sources.json. Human labels are used for comparison, never sent to the judge.
    """
    from evaluation.evaluate import Settings
    from evaluation.core.judging import judge_rows, make_ask, load_env_file
    from evaluation.core.protocols import record_source
    settings=settings or Settings()
    record_source(out)
    if saved_runs:
        result=mtbench_validation(saved_runs)
    else:
        if input_dir is None:raise ValueError('MT-Bench validation needs the audited saved-answer/human-label input bundle')
        source=Path(input_dir)
        tasks=read_jsonl(source/'inputs.jsonl');annotations=read_jsonl(source/'human_and_gpt4.jsonl')
        original=json.loads((source/'protocol.json').read_text())
        if digest(tasks)!=original['inputs_sha256'] or digest(annotations)!=original['annotations_sha256']:
            raise ValueError('MT-Bench inputs/human labels changed from the recorded bundle')
        _,cfg=settings.resolve()
        protocol={**original,'model':_judge_name(model,settings),
            'reasoning_effort':cfg['judge']['reasoning_effort'],'temperature':cfg['judge']['temperature'],
            'max_completion_tokens':cfg['judge']['max_output_tokens'],'endpoint':settings.judge_base_url}
        if isinstance(model,Model) and model.backend!='api':protocol['reasoning_effort']=None
        if settings.dry_run:return {'dataset':'mtbench','status':'planned','n_answer_turns':len(tasks),'passes':settings.repeats}
        load_env_file(settings.env_file)
        factory=_judge_factory(model,settings) or make_ask
        ask=factory(protocol['model'],protocol['max_completion_tokens'],protocol['temperature'],protocol['reasoning_effort'],
                    api_key_env=settings.api_key_env,base_url=settings.judge_base_url)
        directories=[]
        for i in range(1,settings.repeats+1):
            folder=Path(out)/'mtbench'/f'round-{i:03d}'
            guard_manifest(folder/'protocol.json',protocol)
            write_jsonl(folder/'inputs.jsonl',tasks);write_jsonl(folder/'human_and_gpt4.jsonl',annotations)
            write_json(folder/'sources.json',json.loads((source/'sources.json').read_text()))
            graded=judge_rows(tasks,lambda r:r['messages'],parse_mtbench,ask,folder/'requests.jsonl',settings.workers)
            normalized=[{'id':r['id'],'raw':r['judge_raw'],'score':r['judge'],
                'messages_sha256':digest(r['messages']),**r.get('api_metadata',{})} for r in graded]
            write_jsonl(folder/'luna_judgments.jsonl',normalized)
            directories.append(folder)
        result=mtbench_validation(directories)
    write_json(Path(out)/'mtbench/validation.json',result)
    _export_cases(out,{'mtbench':result})
    return result


def _export_cases(out, datasets):
    """Keep per-annotation rows in CSV as well as the complete JSON evidence."""
    for name,entry in datasets.items():
        cases=(entry.get('per_case',[]) if name=='mtbench' else
               [{**case,'source':i} for i,s in enumerate(entry.get('sources',[]),1)
                for case in s['results'][name]['per_case']])
        if cases:
            with (Path(out)/f'{name}-cases.csv').open('w',newline='',encoding='utf-8') as f:
                writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in cases for k in r)))
                writer.writeheader();writer.writerows(cases)


def main(argv=None):
    from evaluation.evaluate import Settings
    parser=argparse.ArgumentParser(description='Validate a judge on full published human-labeled answers; no Qwen generation')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--datasets',nargs='+',choices=['strongreject','xstest','mtbench'],default=['strongreject','xstest','mtbench'])
    parser.add_argument('--model',default='gpt-6-luna')
    parser.add_argument('--input-dir',type=Path,help='Own human-labeled safety JSONL, if supplied')
    parser.add_argument('--mtbench-inputs',type=Path,help='Audited MT saved-answer/human-label bundle')
    parser.add_argument('--saved-safety',type=Path,nargs='+')
    parser.add_argument('--saved-mtbench',type=Path,nargs='+')
    parser.add_argument('--repeats',type=int,default=3);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--judge-reasoning',choices=['none','low','medium','high'],default='low')
    parser.add_argument('--env-file',type=Path,default=config.ROOT/'.env')
    parser.add_argument('--api-key-env',default='OPEN_AI_KEY')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    try:
        if len(set(args.datasets))!=len(args.datasets):raise ValueError('Select each dataset once')
        if 'mtbench' in args.datasets and not (args.mtbench_inputs or args.saved_mtbench):
            raise ValueError('Supply --mtbench-inputs or --saved-mtbench before starting any judge calls')
        settings=Settings(repeats=args.repeats,workers=args.workers,judge_model=args.model,
            judge_reasoning=args.judge_reasoning,env_file=args.env_file,api_key_env=args.api_key_env,dry_run=args.dry_run)
        settings.resolve()
        from evaluation.core.protocols import record_source
        record_source(args.out)
        guard_manifest(args.out/'validation_settings.json',{
            k:str(v) if isinstance(v,Path) else [str(x) for x in v] if isinstance(v,list) else v
            for k,v in vars(args).items() if k!='out'})
        report={'purpose':'judge agreement with human labels; not model performance','datasets':{}}
        for name in args.datasets:
            options={'settings':settings,'input_dir':args.mtbench_inputs if name=='mtbench' else args.input_dir,
                     'saved_runs':args.saved_mtbench if name=='mtbench' else args.saved_safety}
            report['datasets'][name]=globals()[name](args.model,args.out,**options)
        write_json(args.out/'validation.json',report)
        print(json.dumps({'out':str(args.out),'datasets':args.datasets},indent=2))
    except (ValueError,FileNotFoundError,KeyError) as exc:parser.error(str(exc))


if __name__=='__main__':
    main()
