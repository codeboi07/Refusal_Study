"""Run an explicit model manifest through the existing evaluation runner.

No training commands are supported. Entries execute sequentially and resume via
the individual runner's checkpoints. Use --dry-run to inspect without compute.
"""

import argparse
import json
import re
from pathlib import Path

from evaluation import run_utility
from evaluation.evaluation import digest, write_json


def build_jobs(manifest, out, overrides=None):
    allowed = {'backend','eval','sets','data-dir','utility-config','config','limit','seed','model','revision',
        'base','adapter','baseline','batch-size','max-new-tokens','generate-only','ssh-host','ssh-key-file','remote-dir','setup',
        'create-vm','project','gcloud-configuration','zone','vm-name','machine-type','max-run-duration',
        'judge-model','judge-base-url','api-key-env','env-file','repeats','workers','threshold','cache-dir',
        'judge-reasoning','judge-max-output-tokens'}
    jobs, names = [], set()
    defaults = manifest.get('defaults',{})
    if not manifest.get('runs'):
        raise ValueError('Manifest must list at least one evaluation run')
    for record in manifest['runs']:
        name = record.get('name','')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',name) or name in names:
            raise ValueError('Run names must be unique, safe directory names')
        names.add(name)
        settings = {**defaults,**{k:v for k,v in record.items() if k!='name'},**(overrides or {})}
        if set(settings)-allowed:
            raise ValueError(f'Unknown evaluation settings: {sorted(set(settings)-allowed)}')
        argv = ['--out',str(Path(out)/name)]
        for key,value in settings.items():
            if key=='baseline' and isinstance(value,str) and value.startswith('@'):
                target=value[1:]
                if target not in names or target==name:
                    raise ValueError('An @baseline must name an earlier manifest entry')
                value=str(Path(out)/target)
            if value is True:
                argv.append('--'+key)
            elif value is not False and value is not None:
                if key=='max-new-tokens':
                    for item in value:
                        argv.extend(['--max-new-tokens',str(item)])
                else:
                    argv.extend(['--'+key,*map(str,value)] if isinstance(value,list) else ['--'+key,str(value)])
        jobs.append({'name':name,'arguments':argv})
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--repeats',type=int)
    parser.add_argument('--backend',choices=['saved','local','ssh','gcp'])
    parser.add_argument('--sets',nargs='+',choices=run_utility.ALL_SETS)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args(argv)
    try:
        manifest=json.loads(args.manifest.read_text())
        overrides={k:getattr(args,k) for k in ('limit','repeats','backend','sets') if getattr(args,k) is not None}
        jobs=build_jobs(manifest,args.out,overrides)
        args.out.mkdir(parents=True,exist_ok=True)
        write_json(args.out/'batch_plan.json',{'manifest':manifest,'manifest_sha256':digest(manifest),
                   'overrides':overrides,'jobs':jobs,'dry_run':args.dry_run})
        for job in jobs:
            command=list(job['arguments'])
            command.append('--dry-run')
            # Plan every job before any compute. A future baseline's dependency
            # is recorded now and checked again once the earlier job produces it.
            if '--baseline' in command:
                i=command.index('--baseline'); baseline=Path(command[i+1])
                if not baseline.is_file() and not (baseline/'utility/report.json').exists():
                    del command[i:i+2]
            run_utility.main(command)
            plan_path=args.out/job['name']/'runner_plan.json'
            if not args.dry_run and (not plan_path.exists() or not json.loads(plan_path.read_text())['ready']):
                raise ValueError(f"{job['name']} is not ready; no compute launched for this batch")
        if not args.dry_run:
            completed=[]
            for job in jobs:
                try:
                    run_utility.main(job['arguments'])
                except BaseException:
                    write_json(args.out/'batch_status.json',{'status':'failed','failed_run':job['name'],'completed':completed})
                    raise
                completed.append(job['name'])
        write_json(args.out/'batch_status.json',{'status':'planned' if args.dry_run else 'completed',
                                              'runs':[j['name'] for j in jobs]})
    except (ValueError,FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
