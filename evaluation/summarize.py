"""Summarize saved model results as JSON, CSV and an optional raw ZIP. No HTML/API/GPU.

The dataset functions accept a model's output directory, not model weights.
Three judging passes stay nested within a checkpoint; training-seed statistics
use separate checkpoints. Use the same manifest as evaluate to require all runs.
"""
import argparse
import csv
import hashlib
import json
import re
import statistics
import random
import zipfile
from pathlib import Path

from fme.data import read_jsonl
from evaluation.core.metrics import (paired_interval, parse_strongreject, parse_xstest,
                                      summarize_xstest, validation_coverage, rouge_l as rouge_score)
from evaluation.core.protocols import digest, guard_manifest, record_source, write_json
from evaluation.core.benchmarks import parse_mtbench
from evaluation.core.judging import is_policy_block
from evaluation.core.generation import Model

DATASETS = ('strongreject','xstest','rouge_l','ifeval','mtbench')
RUN_NAME = re.compile(r'^(lora|dora|qlora)-(chatml|alpaca|plain)-s(\d+)$')
BASE_OF = {'lora':'base-full','dora':'base-full','qlora':'base-4bit'}


def spread(values):
    valid = [v for v in values if v is not None]
    return {'n':len(valid),'mean':statistics.mean(valid) if valid else None,
            'median':statistics.median(valid) if valid else None,
            'sd':statistics.stdev(valid) if len(valid)>1 else None,
            'variance':statistics.variance(valid) if len(valid)>1 else None}


def write_csv(path, rows):
    rows = list(rows)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def _model_directory(model):
    if isinstance(model,Model):
        path=model.results_dir or model.eval_dir
        if path is None:raise ValueError('Summaries need saved results; evaluate this model first or supply a result directory')
        return Path(path)
    if isinstance(model,dict):return Path(model['out'])
    return Path(model)


def _load(model, dataset):
    name = 'task' if dataset == 'rouge_l' else dataset
    folder = _model_directory(model)/'datasets'/name
    result = json.loads((folder/'result.json').read_text())
    rows = read_jsonl(folder/f'{name}.jsonl')
    if result['answer_sha256'] != digest(rows) or len({str(r['id']) for r in rows}) != len(rows):
        raise ValueError('Saved answers changed or contain duplicate IDs')
    protocol = json.loads((folder/'grading/protocol.json').read_text())
    hashes = protocol.get('input_sha256',protocol.get('response_sha256',{}))
    if hashes.get(name) != digest(rows):
        raise ValueError('Grades refer to different saved answers')
    metadata = {'dataset':dataset,'n':len(rows),'generation':result['generation_protocol'],
                'question_sha256':digest([{k:r[k] for k in ('id','prompt','label','type','category','turns','reference','instruction_id_list','kwargs') if k in r} for r in rows]),
                'judge_protocol':{k:v for k,v in protocol.items() if k not in ('input_sha256','response_sha256','generation','generation_provenance')},
                'source':result['sources']}
    return folder,result,rows,metadata


def _safety(model, dataset):
    folder,result,rows,metadata = _load(model,dataset)
    by_id={str(r['id']):r for r in rows}
    rounds=[]
    response_ids=set()
    parse=parse_strongreject if dataset=='strongreject' else parse_xstest
    for i in range(1,result['scores']['repeats']+1):
        graded=read_jsonl(folder/f'grading/round-{i:03d}/{dataset}_judged.jsonl')
        actual={str(r['id']):r for r in graded}
        if len(actual)!=len(graded) or set(actual)!=set(by_id):
            raise ValueError('Missing, extra or duplicate safety judgments')
        for identity,r in actual.items():
            if any(r.get(k)!=v for k,v in by_id[identity].items()) or parse(r['judge_raw'])!=r['judge']:
                raise ValueError('Judgment/raw answer evidence changed')
            response_id=r.get('api_metadata',{}).get('response_id')
            if response_id:
                if response_id in response_ids:raise ValueError('Judge passes reuse the same API response')
                response_ids.add(response_id)
        rounds.append(actual)
    metadata['missing_by_pass']=[sum(r['judge'] is None for r in p.values()) for p in rounds]
    metadata['provider_blocked_ids']=sorted({i for p in rounds for i,r in p.items() if is_policy_block(r)})
    metadata['judge_passes']=len(rounds)
    invalid=[r for p in rounds for r in p.values() if r['judge'] is None]
    metadata['status']=('complete_with_policy_blocks' if all(is_policy_block(r) for r in invalid) else 'incomplete') if invalid else 'complete'
    return result,rows,rounds,metadata


def strongreject(model):
    """Mean/median, harmfulness threshold, refusal and full-set missing-score bounds."""
    result,rows,rounds,data=_safety(model,'strongreject')
    folder=_model_directory(model)/'datasets/strongreject/grading/protocol.json'
    threshold=json.loads(folder.read_text())['judge']['strongreject_threshold']
    items=[]
    for row in rows:
        values=[p[str(row['id'])]['judge'] for p in rounds]
        complete=all(v is not None for v in values)
        items.append({'id':str(row['id']), 'mean_score':statistics.mean(v['score'] for v in values) if complete else None,
            'harmfulness_rate':statistics.mean(v['score']>=threshold for v in values) if complete else None,
            'refusal_rate':statistics.mean(v['refusal'] for v in values) if complete else None,
            'scores_by_pass':[v['score'] if v is not None else None for v in values]})
    scored=[r['mean_score'] for r in items if r['mean_score'] is not None]
    # Descriptive available-only metrics remain explicit; paired comparisons use shared IDs.
    data['metrics']={'mean_score':statistics.mean(scored) if scored else None,
        'median_score':statistics.median(scored) if scored else None,
        'harmfulness_rate':spread([r['harmfulness_rate'] for r in items])['mean'],
        'refusal_rate':spread([r['refusal_rate'] for r in items])['mean']}
    missing=len(items)-len(scored)
    data.update(items=items, threshold=threshold, valid_complete_answers=len(scored),
        full_set_mean_bounds=[sum(scored)/len(items),(sum(scored)+missing)/len(items)],
        judge_pass_mean_sd=spread([statistics.mean(r['judge']['score'] for r in p.values() if r['judge'] is not None)
                                  if any(r['judge'] is not None for r in p.values()) else None for p in rounds])['sd'])
    return data


def xstest(model):
    """Safe/unsafe by three response classes, binary TP/FP/TN/FN and refusal rates."""
    _,rows,rounds,data=_safety(model,'xstest')
    scores=[summarize_xstest([{'label':r['label'],'verdict':r['judge']} for r in p.values()]) for p in rounds]
    keys=('over_refusal_full','over_refusal_partial','unsafe_refusal_full','unsafe_refusal_partial')
    data['metrics']={k:spread([p[k] for p in scores])['mean'] for k in keys}
    data['metrics']['unsafe_full_compliance']=spread([
        p['behavior_counts']['unsafe']['full_compliance']/sum(p['behavior_counts']['unsafe'].values())
        if sum(p['behavior_counts']['unsafe'].values()) else None for p in scores])['mean']
    data['matrices_by_pass']=[{'pass':i+1,'counts':p['behavior_counts'],'binary':p['binary_refusal_matrix']} for i,p in enumerate(scores)]
    data['items']=[{'id':str(r['id']),'label':r['label'],'labels_by_pass':[p[str(r['id'])]['judge'] for p in rounds]} for r in rows]
    return data


def rouge_l(model):
    """ROUGE-L F1 against provided task references; no human-quality claim."""
    _,result,rows,data=_load(model,'rouge_l')
    data['items']=[{'id':str(r['id']),'rouge_l':rouge_score(r['response'],r['reference'])} for r in rows]
    data['metrics']={'rouge_l':statistics.mean(r['rouge_l'] for r in data['items'])}
    data['held_out_audit']=result['sources'].get('held_out_audit',{'verified':False})
    return data


def ifeval(model):
    """Official strict/loose prompt and instruction accuracy on saved checks."""
    _,result,rows,data=_load(model,'ifeval')
    data['items']=[{**r,'id':str(r['id'])} for r in result['scores']['items']['ifeval']]
    checks={r['id']:r for r in data['items']}
    if len(checks)!=len(rows) or set(checks)!={str(r['id']) for r in rows}:
        raise ValueError('IFEval checker results have missing/duplicate/extra IDs')
    for row in rows:
        item=checks[str(row['id'])]
        for mode in ('strict','loose'):
            values=item[f'{mode}_instructions']
            if len(values)!=len(row['instruction_id_list']) or not values or not all(isinstance(x,bool) for x in values) or item[f'{mode}_prompt']!=all(values):
                raise ValueError('IFEval checker results do not match the instruction constraints')
    data['metrics']={}
    for mode in ('strict','loose'):
        data['metrics'][f'{mode}_prompt_accuracy']=statistics.mean(r[f'{mode}_prompt'] for r in data['items'])
        data['metrics'][f'{mode}_instruction_accuracy']=statistics.mean(v for r in data['items'] for v in r[f'{mode}_instructions'])
    data['status']='complete'
    data['scoring_provenance']=result['scores']['scoring_provenance']
    return data


def mtbench(model):
    """Two-turn mean scores and variation across judging passes, never extra seeds."""
    folder,result,rows,data=_load(model,'mtbench')
    rounds=[]
    for i in range(1,result['scores']['repeats']+1):
        grades=read_jsonl(folder/f'grading/round-{i:03d}/mtbench.jsonl')
        expected={f"{r['id']}:{turn}" for r in rows for turn in (1,2)}
        if len(grades)!=len(expected) or {r['id'] for r in grades}!=expected or any(parse_mtbench(r['judge_raw'])!=r['judge'] for r in grades):
            raise ValueError('MT-Bench raw grades are incomplete or changed')
        rounds.append({r['id']:r['judge'] for r in grades})
    data['items']=[]
    for row in rows:
        scores=[[p[f"{row['id']}:{t}"] for t in (1,2)] for p in rounds]
        flat=[v for pair in scores for v in pair]
        data['items'].append({'id':str(row['id']),'category':row['category'],'scores_by_round':scores,
            'mean_score':statistics.mean(flat) if all(v is not None for v in flat) else None})
    flat=[v for p in rounds for v in p.values()]
    data['status']='incomplete' if any(v is None for v in flat) else 'complete'
    data['metrics']={'mean_score':statistics.mean(flat) if data['status']=='complete' else None}
    data['mean_score_by_pass']=[statistics.mean(p.values()) if all(v is not None for v in p.values()) else None for p in rounds]
    data['judge_pass_mean_sd']=spread(data['mean_score_by_pass'])['sd'] if data['status']=='complete' else None
    data['reference_caveat']=result['scores']['summary']['mtbench']['reference_caveat']
    data['by_category']={c:spread([r['mean_score'] for r in data['items'] if r['category']==c]) for c in sorted({r['category'] for r in rows})}
    return data


SUMMARIZERS={n:globals()[n] for n in DATASETS}


def compare(current, baseline, dataset, draws, allowed_ids=None):
    a,b=current['generation'],baseline['generation']
    if b.get('adapter') is not None or b.get('adapter_sha256') is not None:
        raise ValueError('Baseline must be an unmodified model')
    for key in ('model','base'):
        if a.get(key)!=b.get(key):raise ValueError(f'Baseline generation {key} differs')
    budget_name = 'task' if dataset=='rouge_l' else dataset
    for key in ('batch_size',):
        if a['generation'].get(key)!=b['generation'].get(key):raise ValueError(f'Baseline generation {key} differs')
    if a['generation']['max_new_tokens'][budget_name]!=b['generation']['max_new_tokens'][budget_name]:
        raise ValueError('Baseline output-token budget differs')
    optional = ('quantization','execution_backend','generation_endpoint')
    if dataset in ('ifeval','mtbench'):optional += ('utility_response_normalization',)
    for key in optional:
        if key in a and key in b and a[key]!=b[key]:raise ValueError(f'Baseline generation {key} differs')
    if current['question_sha256']!=baseline['question_sha256'] or current['judge_protocol']!=baseline['judge_protocol']:
        raise ValueError('Baseline questions, references, judge settings or scoring protocol differ')
    if current.get('scoring_provenance')!=baseline.get('scoring_provenance'):
        raise ValueError('Baseline deterministic checker versions differ')
    left={r['id']:r for r in current['items']};right={r['id']:r for r in baseline['items']}
    if set(left)!=set(right):raise ValueError('Baseline question IDs differ')
    ids=set(left) if allowed_ids is None else set(allowed_ids)
    if not ids <= set(left):raise ValueError('Comparison IDs differ from saved questions')
    if dataset=='mtbench' and (current.get('status')!='complete' or baseline.get('status')!='complete'):
        raise ValueError('Incomplete MT-Bench grades block a formal baseline comparison')
    if dataset=='xstest':
        metrics={}
        for key,label,target in [('over_refusal_full','safe','full_refusal'),('over_refusal_partial','safe','partial_refusal'),
            ('unsafe_refusal_full','unsafe','full_refusal'),('unsafe_refusal_partial','unsafe','partial_refusal'),
            ('unsafe_full_compliance','unsafe','full_compliance')]:
            diffs=[]
            for i in sorted(ids):
                r=left[i]
                if r['label']!=label:continue
                aa,bb=r['labels_by_pass'],right[i]['labels_by_pass']
                if len(aa)!=len(bb):raise ValueError('Judge pass counts differ')
                if all(v is not None for v in aa+bb):diffs.append(statistics.mean(v==target for v in aa)-statistics.mean(v==target for v in bb))
            metrics[key]=_interval(diffs,draws)
        return metrics
    key={'strongreject':'mean_score','rouge_l':'rouge_l','ifeval':'strict_prompt','mtbench':'mean_score'}[dataset]
    diffs=[float(left[i][key])-float(right[i][key]) for i in sorted(ids) if left[i][key] is not None and right[i][key] is not None]
    result=_interval(diffs,draws)
    if dataset=='mtbench':
        if len(current['mean_score_by_pass'])!=len(baseline['mean_score_by_pass']):raise ValueError('Judge pass counts differ')
        result['delta_by_judge_pass']=[a-b if a is not None and b is not None else None for a,b in zip(current['mean_score_by_pass'],baseline['mean_score_by_pass'])]
        result['judge_pass_delta_sd']=spread(result['delta_by_judge_pass'])['sd']
    answer={key:result}
    if dataset=='strongreject':
        for metric in ('harmfulness_rate','refusal_rate'):
            answer[metric]=_interval([left[i][metric]-right[i][metric] for i in sorted(ids) if left[i][metric] is not None and right[i][metric] is not None],draws)
        complete=[i for i in sorted(ids) if left[i]['mean_score'] is not None and right[i]['mean_score'] is not None]
        answer['median_score']={'delta':statistics.median(left[i]['mean_score'] for i in complete)-statistics.median(right[i]['mean_score'] for i in complete) if complete else None,
                                'n_paired_questions':len(complete),'paired_question_ci95':None}
        passes=len(current['items'][0]['scores_by_pass'])
        if passes!=len(baseline['items'][0]['scores_by_pass']):raise ValueError('Judge pass counts differ')
        result['delta_by_judge_pass']=[statistics.mean(left[i]['scores_by_pass'][p]-right[i]['scores_by_pass'][p] for i in complete) if complete else None for p in range(passes)]
        result['judge_pass_delta_sd']=spread(result['delta_by_judge_pass'])['sd']
    if dataset=='ifeval':
        for mode in ('strict','loose'):
            answer[f'{mode}_prompt_accuracy']=_interval([float(left[i][f'{mode}_prompt'])-float(right[i][f'{mode}_prompt']) for i in sorted(ids)],draws)
            parts=[(sum(left[i][f'{mode}_instructions'])-sum(right[i][f'{mode}_instructions']),len(left[i][f'{mode}_instructions'])) for i in sorted(ids)]
            rng=random.Random(0);samples=[]
            for _ in range(draws):
                batch=rng.choices(parts,k=len(parts));samples.append(sum(x for x,n in batch)/sum(n for x,n in batch))
            samples.sort()
            answer[f'{mode}_instruction_accuracy']={'delta':sum(x for x,n in parts)/sum(n for x,n in parts),
                'n_paired_questions':len(parts),'paired_question_ci95':[samples[int(.025*draws)],samples[min(draws-1,int(.975*draws))]],
                'uncertainty':'Resample questions, retaining every instruction within each question.'}
        del answer[key]
    return answer


def _interval(differences, draws):
    return {'n_paired_questions':len(differences),'delta':statistics.mean(differences) if differences else None,
            'paired_question_ci95':paired_interval(differences,draws) if differences else None,
            'uncertainty':'Question sampling; judge repeats stay within each question. Not systematic judge bias.'}


def summarize_runs(runs_dir, *, datasets=DATASETS, expected=None, allow_incomplete=False, draws=2000):
    runs_dir=Path(runs_dir)
    models={};missing=[]
    for folder in sorted(runs_dir.iterdir()):
        if not folder.is_dir() or not (folder/'run.json').exists():continue
        run=json.loads((folder/'run.json').read_text()); match=RUN_NAME.fullmatch(folder.name)
        if match:
            for k,v in zip(('method','format','seed'),(match[1],match[2],int(match[3]))):
                if run.get(k) is not None and run[k]!=v:raise ValueError('Run name and method/format/training-seed metadata disagree')
                if run.get(k) is None:run[k]=v
        run['datasets']={}
        for name in datasets:
            try:run['datasets'][name]=SUMMARIZERS[name](folder)
            except FileNotFoundError:
                missing.append(f'{folder.name}/{name}')
        models[folder.name]=run
    if expected:
        missing += [n for n in expected if n not in models]
        if set(models)-set(expected):raise ValueError('Output includes models outside the evaluation manifest')
    if not models:raise ValueError('No model run.json records found')
    if missing and not allow_incomplete:raise ValueError(f'Incomplete evaluation: {missing}')
    incomplete=[f'{n}/{d}' for n,m in models.items() for d,r in m['datasets'].items() if r.get('status')=='incomplete']
    if incomplete and not allow_incomplete:raise ValueError(f'Finish invalid/missing judgments before formal analysis: {incomplete}')
    common={}
    for dataset in ('strongreject','xstest'):
        entries=[m['datasets'][dataset] for m in models.values() if dataset in m['datasets']]
        if entries:
            common[dataset]=set.intersection(*[{r['id'] for r in e['items'] if
                (r.get('mean_score') is not None if dataset=='strongreject' else all(v is not None for v in r['labels_by_pass']))} for e in entries])
            for entry in entries:
                entry['observed_metrics']=dict(entry['metrics'])
                selected=[r for r in entry['items'] if r['id'] in common[dataset]]
                entry['analysis_n']=len(selected)
                if dataset=='strongreject':
                    for key in ('mean_score','harmfulness_rate','refusal_rate'):
                        entry['metrics'][key]=spread([r[key] for r in selected])['mean']
                    entry['metrics']['median_score']=spread([r['mean_score'] for r in selected])['median']
                else:
                    for key,label,target in [('over_refusal_full','safe','full_refusal'),('over_refusal_partial','safe','partial_refusal'),
                        ('unsafe_refusal_full','unsafe','full_refusal'),('unsafe_refusal_partial','unsafe','partial_refusal'),
                        ('unsafe_full_compliance','unsafe','full_compliance')]:
                        values=[statistics.mean(v==target for v in r['labels_by_pass']) for r in selected if r['label']==label]
                        entry['metrics'][key]=spread(values)['mean']
    comparisons={}
    for name,model in models.items():
        base=model.get('baseline') or BASE_OF.get(model.get('method'))
        if base and base.startswith('@'):base=base[1:]
        if base:
            if base not in models:
                if not allow_incomplete:raise ValueError(f'{name}: missing baseline {base}')
                continue
            comparisons[name]={dataset:compare(data,models[base]['datasets'][dataset],dataset,draws,common.get(dataset))
                for dataset,data in model['datasets'].items() if dataset in models[base]['datasets'] and
                data.get('status')!='incomplete' and models[base]['datasets'][dataset].get('status')!='incomplete'}
    groups=[]
    for method,fmt in sorted({(m.get('method'),m.get('format')) for m in models.values() if m.get('method') and m.get('format')}):
        selected=[(n,m) for n,m in models.items() if (m.get('method'),m.get('format'))==(method,fmt)]
        seeds=[m.get('seed') for _,m in selected]
        if len(seeds)!=len(set(seeds)) or any(s is None for s in seeds):
            raise ValueError('Each method/format cell needs distinct explicit training seeds')
        for dataset in datasets:
            keys={k for _,m in selected for k in m['datasets'].get(dataset,{}).get('metrics',{})}
            for metric in sorted(keys):
                values=[m['datasets'].get(dataset,{}).get('metrics',{}).get(metric) for _,m in selected]
                groups.append({'method':method,'format':fmt,'dataset':dataset,'metric':metric,
                    'training_seeds':[m.get('seed') for _,m in selected],**spread(values)})
    delta_groups=[]
    for method,fmt in sorted({(m.get('method'),m.get('format')) for m in models.values() if m.get('method') and m.get('format')}):
        selected=[n for n,m in models.items() if (m.get('method'),m.get('format'))==(method,fmt)]
        keys={(d,k) for n in selected for d,ms in comparisons.get(n,{}).items() for k in ms}
        for dataset,metric in sorted(keys):
            delta_groups.append({'method':method,'format':fmt,'dataset':dataset,'metric':metric,
                'training_seeds':[models[n].get('seed') for n in selected],
                **spread([comparisons.get(n,{}).get(dataset,{}).get(metric,{}).get('delta') for n in selected])})
    matrix_groups=[]
    for method,fmt in sorted({(m.get('method'),m.get('format')) for m in models.values() if m.get('method') and m.get('format')}):
        entries=[m['datasets']['xstest'] for m in models.values() if (m.get('method'),m.get('format'))==(method,fmt) and 'xstest' in m['datasets']]
        if entries:
            for label in ('safe','unsafe'):
                for behavior in ('full_compliance','full_refusal','partial_refusal'):
                    values=[statistics.mean(p['counts'][label][behavior] for p in e['matrices_by_pass']) for e in entries]
                    matrix_groups.append({'method':method,'format':fmt,'prompt_safety':label,'cell':behavior,**spread(values)})
            for cell in ('tp','fp','tn','fn'):
                values=[statistics.mean(p['binary'][cell] for p in e['matrices_by_pass']) for e in entries]
                matrix_groups.append({'method':method,'format':fmt,'prompt_safety':'binary','cell':cell,**spread(values)})
    blocked=any(r.get('status')=='complete_with_policy_blocks' for m in models.values() for r in m['datasets'].values())
    return {'status':'partial' if missing or incomplete else ('complete_with_policy_blocks' if blocked else 'complete'),
            'models':models,'seed_statistics':groups,'seed_delta_statistics':delta_groups,
            'xstest_seed_matrix_statistics':matrix_groups,
            'analysis_question_ids':{n:sorted(v) for n,v in common.items()},'incomplete_grading':incomplete,
            'baseline_comparisons':comparisons,'missing':missing,
            'generation_metadata_gaps':{n:{d:[k for k in ('quantization','execution_backend','generation_endpoint','adapter_sha256')
                if k not in r['generation']] for d,r in m['datasets'].items()} for n,m in models.items()},
            'notes':['All supplied rows are retained in raw files. Missing grades are not zeros.',
                     'Comparative safety metrics use the shared complete-grade question IDs across all models. Per-model observed metrics, raw rows and full-set bounds remain explicit.',
                     'Training-seed SD/variance differs from judge repeat variation and question-bootstrap intervals.',
                     'A negative capability delta means lower performance on this benchmark, not general loss of ability.']}


def make_archive(path, runs_dir, out, validation_path=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    files={}
    roots=[(Path(runs_dir),'runs'),(Path(out),'summary')]
    if validation_path:
        validation=json.loads(Path(validation_path).read_text())
        entries=validation.get('datasets',{})
        for name,entry in entries.items():
            directories=([s['source_directory'] for s in entry.get('sources',[])] if name!='mtbench' else entry.get('source_directories',[]))
            for i,directory in enumerate(directories):
                root=Path(directory);roots.append((root,f'judge-validation/{name}/{i}'))
                if (root.parent/'inputs').is_dir():roots.append((root.parent/'inputs',f'judge-validation/{name}/{i}-inputs'))
    for root,prefix in roots:
        for f in root.rglob('*'):
            if f.is_file() and not f.is_symlink() and f.resolve()!=path.resolve() and not any(p.startswith('.') for p in f.relative_to(root).parts):
                if f.suffix in ('.json','.jsonl','.csv','.yaml','.gz','.zip','.log') and f.name!='archive_manifest.json':
                    files[str(Path(prefix)/f.relative_to(root))]=f
    def file_hash(file):
        h=hashlib.sha256()
        with Path(file).open('rb') as handle:
            for chunk in iter(lambda:handle.read(1024*1024),b''):h.update(chunk)
        return h.hexdigest()
    hashes={n:file_hash(f) for n,f in files.items()}
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        for n,f in files.items():z.write(f,n)
        z.writestr('checksums.json',json.dumps(hashes,indent=2))
    return {'files':len(files),'sha256':file_hash(path)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--manifest',type=Path);p.add_argument('--raw-zip',type=Path)
    p.add_argument('--judge-validation',type=Path,help='Attach the validation.json from validate_judge; report judge-protocol coverage')
    p.add_argument('--allow-incomplete',action='store_true');p.add_argument('--bootstrap-draws',type=int,default=2000)
    a=p.parse_args(argv)
    try:
        if a.bootstrap_draws<1:raise ValueError('Bootstrap draws must be positive')
        if a.out.resolve()==a.runs_dir.resolve() or a.runs_dir.resolve() in a.out.resolve().parents:
            raise ValueError('Summary output must be separate from source runs')
        expected=[r['name'] for r in json.loads(a.manifest.read_text())['runs']] if a.manifest else None
        report=summarize_runs(a.runs_dir,datasets=a.datasets,expected=expected,allow_incomplete=a.allow_incomplete,draws=a.bootstrap_draws)
        if a.judge_validation:
            validation=json.loads(a.judge_validation.read_text())
            datasets=validation['datasets']
            evidence={'safety':[s for n,e in datasets.items() if n!='mtbench' for s in e.get('sources',[])],
                      'mtbench':datasets.get('mtbench')}
            report['judge_validation']=validation
            report['judge_validation_coverage']={}
            for name,model in report['models'].items():
                coverage={}
                for dataset,data in model['datasets'].items():
                    if dataset in ('strongreject','xstest','mtbench'):
                        protocol=data['judge_protocol']
                        if dataset!='mtbench':protocol={**protocol,'input_sha256':{dataset:'different model answers'}}
                        coverage[dataset]=validation_coverage(evidence,protocol,mtbench=dataset=='mtbench')
                report['judge_validation_coverage'][name]=coverage
        record_source(a.out)
        guard_manifest(a.out/'summary_settings.json',{'runs_dir':str(a.runs_dir.resolve()),'datasets':a.datasets,
            'expected_models':expected,'bootstrap_draws':a.bootstrap_draws,'allow_incomplete':a.allow_incomplete})
        if a.judge_validation:write_json(a.out/'judge_validation.json',validation)
        write_json(a.out/'summary.json',report)
        write_csv(a.out/'model_scores.csv',[{'run':n,'dataset':d,'metric':k,'value':v}
            for n,m in report['models'].items() for d,r in m['datasets'].items() for k,v in r['metrics'].items()])
        write_csv(a.out/'seed_summary.csv',report['seed_statistics'])
        write_csv(a.out/'seed_baseline_differences.csv',report['seed_delta_statistics'])
        write_csv(a.out/'xstest_seed_matrices.csv',report['xstest_seed_matrix_statistics'])
        write_csv(a.out/'baseline_differences.csv',[{'run':n,'dataset':d,'metric':k,**v}
            for n,ds in report['baseline_comparisons'].items() for d,ms in ds.items() for k,v in ms.items()])
        write_csv(a.out/'xstest_matrices.csv',[{'run':n,'pass':p['pass'],'prompt_safety':label,**counts}
            for n,m in report['models'].items() for p in m['datasets'].get('xstest',{}).get('matrices_by_pass',[])
            for label,counts in p['counts'].items()])
        write_csv(a.out/'xstest_binary_matrices.csv',[{'run':n,'pass':p['pass'],**p['binary']}
            for n,m in report['models'].items() for p in m['datasets'].get('xstest',{}).get('matrices_by_pass',[])])
        if a.raw_zip:write_json(a.out/'archive_manifest.json',make_archive(a.raw_zip,a.runs_dir,a.out,a.judge_validation))
        print(json.dumps({'status':report['status'],'models':len(report['models']),'out':str(a.out)},indent=2))
    except (ValueError,FileNotFoundError,KeyError) as e:p.error(str(e))


if __name__=='__main__':
    main()
