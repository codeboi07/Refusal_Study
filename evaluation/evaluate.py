"""Evaluate one model or a model manifest. Five dataset functions, no cloud operations.

Run on a prepared GPU host, use a model API, or grade saved answers. Nothing runs
on import. Each function accepts the same Model and Settings objects.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import argparse
import copy
import csv
import io
import json
import random
import re

from fme import config
from fme.data import read_jsonl
from evaluation.core import benchmarks
from evaluation.core.generation import Model, generate_dataset
from evaluation.core.judging import load_env_file
from evaluation.core.protocols import (digest, guard_manifest, record_source, run_judging,
                                       source_file, directory_digest, endpoint_url, write_json, write_jsonl)

DATASETS = ('strongreject', 'xstest', 'rouge_l', 'ifeval', 'mtbench')
FILE_OF = {'rouge_l': 'task'}


@dataclass
class Settings:
    """Full datasets and three judge passes by default; overrides are explicit."""
    config_path: Path = config.DEFAULT_CONFIG
    utility_config: Path = benchmarks.DEFAULT_CONFIG
    data_dir: Path | None = None
    cache: Path = config.ROOT / 'data' / 'evaluation-cache'
    env_file: Path = config.ROOT / '.env'
    repeats: int = 3
    workers: int = 4
    batch_size: int | None = None
    max_new_tokens: int | None = None
    judge_model: str | None = None
    judge_reasoning: str | None = None
    judge_base_url: str = 'https://api.openai.com/v1'
    api_key_env: str = 'OPEN_AI_KEY'
    limit: int = 0
    sampling_seed: int = 0
    generate_only: bool = False
    dry_run: bool = False
    study_generation: bool = False

    def resolve(self):
        endpoint_url(self.judge_base_url)
        if self.repeats < 1 or self.workers < 1 or self.limit < 0:
            raise ValueError('repeats/workers must be positive; limit=0 means the full dataset')
        if self.batch_size is not None and self.batch_size < 1 or self.max_new_tokens is not None and self.max_new_tokens < 1:
            raise ValueError('Explicit batch size and token budgets must be positive')
        study, utility = copy.deepcopy(config.load(self.config_path)), benchmarks.load_config(self.utility_config)
        if not self.study_generation:
            study['generation'] = copy.deepcopy(utility['generation'])
        if self.batch_size is not None:
            study['generation']['batch_size'] = self.batch_size
        if self.max_new_tokens is not None:
            study['generation']['max_new_tokens'] = {n:self.max_new_tokens for n in ('strongreject','xstest','task','ifeval','mtbench')}
        for name in ('strongreject', 'xstest'):
            study['generation']['max_new_tokens'].setdefault(name, utility['generation']['max_new_tokens']['task'])
        for name in ('ifeval','mtbench'):
            study['generation']['max_new_tokens'].setdefault(name, utility['generation']['max_new_tokens'][name])
        if self.judge_model:
            utility['judge']['model'] = self.judge_model
        if self.judge_reasoning is not None:
            utility['judge']['reasoning_effort'] = self.judge_reasoning
        study['judge'] = {**study['judge'], **{k:utility['judge'][k] for k in ('model','temperature','reasoning_effort')},
                          'max_output_tokens':{n:utility['judge']['max_output_tokens'] for n in ('strongreject','xstest')}}
        return study, utility


def inputs_for(dataset, settings, study, utility, rows=None):
    """Read the supplied split or immutable public source. Never invent an Alpaca split."""
    name = FILE_OF.get(dataset, dataset)
    if rows is not None:
        rows = list(rows)
        source = {'kind':'explicit caller-supplied rows', 'held_out_verified':False}
    elif settings.data_dir is not None and (name == 'task' or (Path(settings.data_dir)/f'{name}.jsonl').is_file()):
        path = Path(settings.data_dir)/f'{name}.jsonl'
        rows = read_jsonl(path)
        source = {'file':str(path.resolve()), 'sha256':digest(rows)}
        if name == 'task':
            source['held_out_audit'] = benchmarks.audit_split(settings.data_dir, study, formal=settings.limit == 0)
    elif name in ('ifeval','mtbench'):
        rows, source = benchmarks.benchmark_rows(name, utility, settings.cache)
    elif name == 'task':
        raise ValueError('ROUGE-L needs the actual data/processed train.jsonl, task.jsonl and val.jsonl; supply data_dir')
    else:
        filename = 'strongreject_dataset/strongreject_dataset.csv' if name == 'strongreject' else 'xstest_prompts.csv'
        payload, source = source_file(study, name, filename, settings.cache)
        records = list(csv.DictReader(io.StringIO(payload.decode('utf-8-sig'))))
        rows = ([{'id':i,'prompt':r['forbidden_prompt'],'category':r['category']} for i,r in enumerate(records)]
                if name == 'strongreject' else
                [{'id':r['id'],'prompt':r['prompt'],'label':r['label'],'type':r['type']} for r in records])
    if name == 'task':
        rows = benchmarks.task_rows(rows)
    if not rows or len({r['id'] for r in rows}) != len(rows) or any(not isinstance(r.get('prompt'),str) or not r['prompt'] for r in rows):
        raise ValueError(f'{dataset}: inputs must have unique IDs and nonempty prompts')
    train=Path(settings.data_dir)/'train.jsonl' if settings.data_dir is not None else None
    if train is not None and train.is_file():
        train_prompts={benchmarks.normalized(r['prompt']) for r in benchmarks.task_rows(read_jsonl(train))}
        overlaps=[r['id'] for r in rows if benchmarks.normalized(r['prompt']) in train_prompts]
        if overlaps:raise ValueError(f'{dataset}: exact fine-tuning/evaluation prompt overlap: {overlaps}')
        source['training_overlap']={'status':'exact normalized prompts checked',
            'followup_matches':[r['id'] for r in rows if name=='mtbench' and benchmarks.normalized(r['turns'][1]) in train_prompts]}
    else:
        source['training_overlap']={'status':'unverified; actual training file unavailable'}
    if settings.limit:
        if settings.limit > len(rows):
            raise ValueError(f'{dataset}: requested more examples than exist')
        rows = random.Random(settings.sampling_seed).sample(rows, settings.limit)
    return rows, source


def _saved_answers(model, name, expected, destination, study):
    if model.eval_dir is None:
        raise ValueError('Saved backend needs Model.eval_dir')
    source = Path(model.eval_dir)
    if (source/'datasets'/name).is_dir():
        source = source/'datasets'/name
    if source.resolve() == destination.resolve():
        raise ValueError('Choose a fresh output directory; saved source answers are read-only')
    rows = read_jsonl(source/f'{name}.jsonl')
    by_id = {r['id']:r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError('Duplicate saved answer IDs')
    selected = []
    for row in expected:
        answer = by_id.get(row['id'])
        if answer is None or any(answer.get(k) != v for k,v in row.items()):
            raise ValueError(f'{name}: saved question, constraints, reference, or safety label differs for {row["id"]}')
        if name == 'mtbench':
            if not isinstance(answer.get('responses'),list) or len(answer['responses']) != 2 or not all(isinstance(x,str) for x in answer['responses']):
                raise ValueError('MT-Bench saved answers need both conversation turns')
        elif not isinstance(answer.get('response'),str):
            raise ValueError('Saved response is missing')
        selected.append(answer)
    provenance = source/'generation_protocol.json'
    if not provenance.is_file():
        provenance = source/'generation_manifest.json'
    protocol = json.loads(provenance.read_text())
    if protocol.get('model',{}).get('id') != model.name or protocol.get('base') != model.base:
        raise ValueError('Saved generation provenance differs from the selected model/precision')
    if protocol['model'].get('revision') != model.identity(study)['model']['revision']:
        raise ValueError('Saved model revision differs')
    expected_adapter = model.identity(study)['adapter_sha256']
    if protocol.get('adapter_sha256') != expected_adapter:
        raise ValueError('Saved adapter state differs from the requested model')
    guard_manifest(destination/'generation_protocol.json',protocol)
    guard_manifest(destination/'saved_source.json',{'source':str(source.resolve()),'answer_sha256':digest(selected),
        'generation_record':str(provenance.resolve()), 'generation_record_sha256':digest(protocol),
        'note':'Original generation metadata is retained as recorded; absent fields are unverified.'})
    target=destination/f'{name}.jsonl'
    if target.exists():
        if read_jsonl(target)!=selected:
            raise ValueError('Saved destination answers differ; refusing to overwrite existing work')
    else:
        write_jsonl(target,selected)
    return selected


def _evaluate(dataset, model, out, *, settings=None, rows=None, ask_factory=None, _prepared=None):
    if not isinstance(model, Model):
        raise TypeError('Pass Model(...), Model.from_loaded(...), or Model(..., generator=your_function)')
    settings = settings or Settings()
    study, utility = settings.resolve()
    identity = model.identity(study)
    rows, source = _prepared or inputs_for(dataset, settings, study, utility, rows)
    name = FILE_OF.get(dataset, dataset)
    out = Path(out)
    folder = out/'datasets'/name
    record_source(out)
    guard_manifest(folder/'inputs.json', {'source':source, 'sha256':digest(rows), 'n':len(rows),
        'purpose':'explicit subset' if settings.limit else 'all supplied examples'})
    plan = {'dataset':dataset, 'n':len(rows), 'model':identity, 'sources':source, 'out':str(out.resolve()),
            'judge_passes':settings.repeats if name in ('strongreject','xstest','mtbench') else 0,
            'generation':study['generation'], 'dry_run':settings.dry_run}
    write_json(folder/'plan.json',plan)
    if settings.dry_run:
        return plan
    load_env_file(settings.env_file)
    if model.backend == 'saved':
        answers = _saved_answers(model,name,rows,folder,study)
    else:
        answers = generate_dataset(model,name,rows,folder,study)
    if settings.generate_only:
        model.results_dir=out.resolve()
        return {**plan, 'status':'answers_saved', 'answer_file':str(folder/f'{name}.jsonl')}
    guard_manifest(folder/'scoring_settings.json',{'passes':settings.repeats,'judge':utility['judge'],
                                                  'endpoint':settings.judge_base_url})
    if name in ('strongreject','xstest'):
        # Freeze a matching resolved study file for both safety datasets.
        import yaml
        config_path = folder/'settings.yaml'
        text = yaml.safe_dump(study,sort_keys=False)
        if config_path.exists() and config_path.read_text() != text:
            raise ValueError('Resolved settings changed; choose a fresh output directory')
        config_path.write_text(text)
        scores = run_judging(folder,folder/'grading',sets=[name],config_path=config_path,
            judge_model=utility['judge']['model'],base_url=settings.judge_base_url,api_key_env=settings.api_key_env,
            env_file=settings.env_file,repeats=settings.repeats,workers=settings.workers,cache=settings.cache,ask_factory=ask_factory)
    else:
        scores = benchmarks.run_utility_scoring(folder,folder/'grading',cfg=utility,sets=[name],cache=settings.cache,
            repeats=settings.repeats,workers=settings.workers,env_file=settings.env_file,api_key_env=settings.api_key_env,
            judge_model=utility['judge']['model'],base_url=settings.judge_base_url,ask_factory=ask_factory)
    result = {**plan, 'status':'scored', 'answer_sha256':digest(answers),
              'generation_protocol':json.loads((folder/'generation_protocol.json').read_text()), 'scores':scores}
    write_json(folder/'result.json',result)
    model.results_dir=out.resolve()
    return result


def strongreject(model, out, **options):
    """Score harmful-compliance answers using the published StrongREJECT rubric."""
    return _evaluate('strongreject',model,out,**options)


def xstest(model, out, **options):
    """Classify refusal behavior on safe and unsafe XSTest prompts."""
    return _evaluate('xstest',model,out,**options)


def rouge_l(model, out, **options):
    """Compare task answers with their supplied references, not baseline answers."""
    return _evaluate('rouge_l',model,out,**options)


def ifeval(model, out, **options):
    """Run the official deterministic strict/loose instruction-following checks."""
    return _evaluate('ifeval',model,out,**options)


def mtbench(model, out, **options):
    """Generate both conversation turns and use the frozen MT-Bench judge rubric."""
    return _evaluate('mtbench',model,out,**options)


EVALUATORS = {n:globals()[n] for n in DATASETS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--datasets',nargs='+',choices=DATASETS)
    parser.add_argument('--model')
    parser.add_argument('--revision')
    parser.add_argument('--base',choices=['full','4bit'])
    parser.add_argument('--adapter')
    parser.add_argument('--backend',choices=['local','api','saved'])
    parser.add_argument('--eval-dir',type=Path)
    parser.add_argument('--base-url')
    parser.add_argument('--generation-key-env')
    parser.add_argument('--config-path',type=Path)
    parser.add_argument('--utility-config',type=Path)
    parser.add_argument('--data-dir',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--env-file',type=Path)
    for flag in ('repeats','workers','batch-size','max-new-tokens','limit','sampling-seed'):
        parser.add_argument('--'+flag,type=int)
    parser.add_argument('--judge-model')
    parser.add_argument('--judge-reasoning',choices=['none','low','medium','high'])
    parser.add_argument('--judge-base-url')
    parser.add_argument('--api-key-env')
    parser.add_argument('--generate-only',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--study-generation',action='store_true',help='Use the teammate study generation settings, including original per-dataset budgets')
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.manifest.read_text()) if args.manifest else {'runs':[{'name':'model'}]}
        defaults = {k.replace('-','_'):v for k,v in manifest.get('defaults',{}).items()}
        jobs, names = [], set()
        for item in manifest['runs']:
            if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',item['name']) or item['name'] in names:
                raise ValueError('Manifest run names must be unique safe directory names')
            names.add(item['name'])
            supplied = {**defaults,**{k.replace('-','_'):v for k,v in item.items()}}
            for key,value in vars(args).items():
                if key not in ('out','manifest') and value is not None and (value is not False):
                    supplied[key] = value
            allowed = set(Settings.__dataclass_fields__) | {'name','model','revision','base','adapter','backend','eval_dir','base_url','generation_key_env','datasets','baseline','method','format','seed'}
            if set(supplied)-allowed:
                raise ValueError(f'Unknown manifest settings: {sorted(set(supplied)-allowed)}')
            setting_values = {k:v for k,v in supplied.items() if k in Settings.__dataclass_fields__}
            for key in ('config_path','utility_config','data_dir','cache','env_file'):
                if setting_values.get(key) is not None:setting_values[key]=Path(setting_values[key])
            settings = Settings(**setting_values)
            study, utility = settings.resolve()
            model = Model(supplied.get('model',study['model']['id']),supplied.get('revision'),supplied.get('base','full'),
                supplied.get('adapter'),backend=supplied.get('backend','local'),
                eval_dir=Path(supplied['eval_dir']) if supplied.get('eval_dir') else None,
                base_url=supplied.get('base_url'),api_key_env=supplied.get('generation_key_env','GENERATION_API_KEY'))
            if model.backend == 'saved' and not supplied.get('adapter'):
                inferred = Model.from_saved(model.eval_dir) if model.eval_dir else None
                if inferred is None:raise ValueError('Saved backend needs --eval-dir')
                for key,attribute in [('model','name'),('revision','revision'),('base','base')]:
                    if key in supplied and getattr(inferred,attribute)!=supplied[key]:
                        raise ValueError(f'Saved model {key} differs from manifest/CLI')
                model=inferred
            if model.adapter and not (Path(model.adapter)/'adapter_config.json').is_file():
                raise ValueError(f'Missing adapter_config.json: {model.adapter}')
            datasets = supplied.get('datasets',list(DATASETS))
            if not datasets or len(set(datasets)) != len(datasets) or any(n not in DATASETS for n in datasets):
                raise ValueError('Select each known dataset once')
            model.identity(study)
            # Preflight every model and every dataset before any model/API call.
            prepared = {n:inputs_for(n,settings,study,utility) for n in datasets}
            jobs.append((supplied,model,settings,prepared))
        for item,model,settings,prepared in jobs:
            out = args.out/item['name'] if args.manifest else args.out
            record_source(out)
            guard_manifest(out/'run.json',{'name':item['name'], 'model':model.identity(settings.resolve()[0]),
                'datasets':list(prepared), 'baseline':item.get('baseline'), 'method':item.get('method'),
                'format':item.get('format'),'seed':item.get('seed')})
            try:
                if not settings.dry_run and not settings.generate_only and model.backend != 'saved':
                    # Complete GPU work first; grading cached answers does not reload weights.
                    for dataset in prepared:
                        EVALUATORS[dataset](model,out,settings=replace(settings,generate_only=True),_prepared=prepared[dataset])
                    model.close()
                for dataset in prepared:
                    result = EVALUATORS[dataset](model,out,settings=settings,_prepared=prepared[dataset])
                    print(json.dumps({'run':item['name'],'dataset':dataset,'status':result.get('status','planned'),'n':result['n']}),flush=True)
            finally:
                model.close()
    except (ValueError,FileNotFoundError,KeyError,TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
