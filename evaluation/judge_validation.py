"""Recompute human-label comparisons from SAVED judgments. Never calls an API.

Accept safety runs from evaluation.judge_sanity (also the historical flat round files)
and the archived MT-Bench run bundle: protocol.json, sources.json, inputs.jsonl,
human_and_gpt4.jsonl, luna_judgments.jsonl. Paths are explicit and portable.
"""

import argparse
import csv
import hashlib
import json
import random
import statistics
from pathlib import Path

from fme.data import read_jsonl
from evaluation.evaluation import digest, human_metrics, repeat_uncertainty, validate_rows, write_json
from evaluation.utility import parse_mtbench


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
                         "by_human_category":by_class,"repeat_variation":repeat_uncertainty(name,rounds)}
    return {"protocol":protocol,"results":results,"source_directory":str(folder.resolve()),
            "historical_parse_repairs":report.get("formatting_only_parse_repairs"),
            "evidence_files":{str(p.relative_to(folder)):hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence}}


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--safety-runs',type=Path,nargs='+',default=[])
    parser.add_argument('--mtbench-runs',type=Path,nargs='+',default=[])
    parser.add_argument('--bootstrap-draws',type=int,default=2000)
    parser.add_argument('--bootstrap-seed',type=int,default=0)
    args = parser.parse_args(argv)
    if not args.safety_runs and not args.mtbench_runs or args.bootstrap_draws<1:
        parser.error('Supply saved --safety-runs and/or --mtbench-runs and positive bootstrap draws')
    try:
        report = {'schema':1,'purpose':'judge agreement with published human labels; not Qwen performance',
                  'safety':[safety_validation(p) for p in args.safety_runs],
                  'mtbench':mtbench_validation(args.mtbench_runs,draws=args.bootstrap_draws,seed=args.bootstrap_seed) if args.mtbench_runs else None,
                  'api_calls':0,'gpu_calls':0}
        present = {n for r in report['safety'] for n in r['results']}
        if report['mtbench']: present.add('mtbench')
        report['missing_datasets'] = sorted({'strongreject','xstest','mtbench'}-present)
        report['status'] = 'complete' if not report['missing_datasets'] else 'partial'
        args.out.mkdir(parents=True,exist_ok=True)
        def save_cases(entry, filename):
            rows=entry.pop('per_case')
            with (args.out/filename).open('w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else [])
                writer.writeheader();writer.writerows(rows)
            entry['per_case_file']=filename
        for i,source in enumerate(report['safety'],1):
            for name,entry in source['results'].items():
                save_cases(entry,f'safety-{i}-{name}-cases.csv')
        if report['mtbench']:
            save_cases(report['mtbench'],'mtbench-cases.csv')
        write_json(args.out/'report.json',report)
        print(json.dumps({'status':report['status'],'out':str(args.out/'report.json'),'api_calls':0,'gpu_calls':0},indent=2))
    except (ValueError,FileNotFoundError,KeyError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
