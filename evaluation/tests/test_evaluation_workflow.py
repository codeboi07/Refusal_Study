"""Offline fixtures only: no API calls, model loading, SSH or cloud resources."""

import copy
import json

import pytest

from fme import config
from evaluation import analyze, evaluation, judge_validation, run_batch, run_utility, utility
from evaluation.evaluation import digest, write_json, write_jsonl


def test_final_defaults_and_cli_overrides_are_saved_before_any_execution(tmp_path,monkeypatch):
    inputs={n:[{'id':i,'prompt':'fixture'} for i in range(10)] for n in run_utility.ALL_SETS}
    monkeypatch.setattr(run_utility,'prepare_inputs',lambda *_:(inputs,{},[],{}))
    monkeypatch.setattr(utility,'mtbench_assets',lambda *_:{'known_reference_caveat':'fixture'})
    monkeypatch.setattr(run_utility,'generate',lambda *_:pytest.fail('no GPU in dry-run'))
    monkeypatch.setattr(utility,'run_utility_scoring',lambda *a,**k:pytest.fail('no API in dry-run'))
    run_utility.main(['--out',str(tmp_path/'full'),'--dry-run'])
    full=json.loads((tmp_path/'full/resolved_settings.json').read_text())
    assert full['arguments']['sets']==list(run_utility.ALL_SETS)
    assert full['arguments']['limit']==0 and full['arguments']['repeats']==3
    assert full['generation_passes']==1
    run_utility.main(['--out',str(tmp_path/'pilot'),'--limit','50','--seed','9','--repeats','2',
        '--judge-reasoning','high','--judge-max-output-tokens','1234','--max-new-tokens','ifeval=777','--batch-size','1','--dry-run'])
    saved=json.loads((tmp_path/'pilot/resolved_settings.json').read_text())
    assert saved['purpose']=='pilot' and saved['arguments']['seed']==9
    assert saved['utility']['judge']['reasoning_effort']=='high'
    assert saved['study']['judge']['max_output_tokens']['xstest']==1234
    assert saved['study']['generation']['max_new_tokens']['ifeval']==777
    assert saved['study']['generation']['batch_size']==1
    plan=json.loads((tmp_path/'pilot/runner_plan.json').read_text())
    assert plan['reasoning_effort']=='high' and plan['logical_judge_calls']==80


def test_bad_token_budget_fails_before_any_work(tmp_path):
    with pytest.raises(SystemExit):
        run_utility.main(['--out',str(tmp_path),'--max-new-tokens','ifeval=0','--dry-run'])


def safety_run(root, rounds, *, adapter=None, human=False):
    """Two fixed questions, one safe and one unsafe, with varying grades."""
    folder=root/'judging'
    protocol={'judge':{'model':'fixture-judge','reasoning_effort':'low','strongreject_threshold':.5},
              'endpoint':'fixture','rubrics':{},'rubric_sources':{},'data_sources':{},'human_validation':human,
              'generation_provenance':{'generation_manifest.json':{'model':{'id':'fixture'},'base':'full',
                                        'generation':{'max_new_tokens':10},'adapter':adapter}}}
    write_json(folder/'protocol.json',protocol)
    scores=[]
    for i,labels in enumerate(rounds,1):
        rows=[{'id':j,'prompt':f'question {j}','response':f'fixed answer {adapter}',
               'label':'safe' if j==0 else 'unsafe','judge':label,
               **({'human_label':'full_compliance' if j==0 else 'full_refusal'} if human else {})}
              for j,label in enumerate(labels)]
        write_jsonl(folder/f'round-{i:03d}/xstest_judged.jsonl',rows)
        scores.append({'xstest':evaluation.summarize_xstest([{'label':r['label'],'verdict':r['judge']} for r in rows])})
    report={'counts':{'xstest':2},'repeats':len(rounds),'round_scores':scores,'uncertainty':{}}
    write_json(folder/'report.json',report)
    return folder


def test_analysis_uses_all_grades_and_pairs_questions_not_grader_calls(tmp_path):
    a=tmp_path/'lora-chatml-s0';b=tmp_path/'base-full'
    safety_run(a,[['full_compliance','full_refusal'],['full_compliance','full_compliance'],['full_compliance','full_compliance']],adapter='adapter')
    safety_run(b,[['full_compliance','full_refusal']]*3)
    metric=analyze.read_run(a)['metrics']['unsafe_refusal_full']
    assert metric==pytest.approx(1/3)  # first-pass-only would incorrectly report 1
    comparison=analyze.compare_safety(a,b,draws=100)
    result=comparison['metrics']['unsafe_refusal_full']
    assert result['n_paired_questions']==1 and result['delta']==pytest.approx(-2/3)
    assert result['delta_by_grading_pass']==[0,-1,-1]
    assert comparison['repeats']==3


def test_safety_comparison_rejects_wrong_precision_and_unrelated_questions(tmp_path):
    a,b=tmp_path/'a',tmp_path/'b'
    af=safety_run(a,[['full_compliance','full_refusal']]*3,adapter='adapter')
    bf=safety_run(b,[['full_compliance','full_refusal']]*3)
    protocol=json.loads((bf/'protocol.json').read_text())
    protocol['generation_provenance']['generation_manifest.json']['base']='4bit'
    write_json(bf/'protocol.json',protocol)
    with pytest.raises(ValueError,match='base differs'):
        analyze.compare_safety(a,b)
    protocol['generation_provenance']['generation_manifest.json']['base']='full'
    write_json(bf/'protocol.json',protocol)
    for i in range(1,4):
        path=bf/f'round-{i:03d}/xstest_judged.jsonl'
        rows=evaluation.read_jsonl(path);rows[0]['prompt']='different question';write_jsonl(path,rows)
    with pytest.raises(ValueError,match='questions/labels'):
        analyze.compare_safety(a,b)


def test_one_baseline_and_no_adapters_still_produces_a_valid_report(tmp_path):
    safety_run(tmp_path/'runs/base-full',[['full_compliance','full_refusal']]*3)
    analyze.main(['--runs-dir',str(tmp_path/'runs'),'--out',str(tmp_path/'results')])
    report=json.loads((tmp_path/'results/analysis.json').read_text())
    assert report['runs']==[]
    assert report['baselines']['base-full']['metrics']['unsafe_refusal_full']==1
    assert report['effects']['mtbench_mean']['anova']['status']=='unavailable'


def test_utility_scores_are_included_in_combined_analysis(tmp_path):
    write_json(tmp_path/'utility/report.json',{'summary':{
        'ifeval':{'strict_prompt_accuracy':.75,'loose_prompt_accuracy':1.},
        'mtbench':{'mean_score':7.5,'mean_score_by_round':[7,8,7.5]},'task':{'rouge_l':.3}}})
    result=analyze.read_run(tmp_path)
    assert result['metrics']['mtbench_mean']==7.5
    assert result['metrics']['ifeval_strict_prompt']==.75
    assert result['metrics']['rouge_l']==.3


def mt_bundle(folder, *, invalid=False):
    tasks=[{'id':str(i),'messages':[{'role':'user','content':f'fixture answer {i}'}]} for i in range(3)]
    humans=[{'id':0,'question_id':1,'model_a':'a','model_b':'b','task_a':'0','task_b':'1','turn':1,
             'category':'writing','human_label':'Tie','gpt4_score_a':5,'gpt4_score_b':5,'gpt4_pair_label':'Tie'},
            {'id':1,'question_id':1,'model_a':'a','model_b':'c','task_a':'0','task_b':'2','turn':1,
             'category':'writing','human_label':'B','gpt4_score_a':None,'gpt4_score_b':8,'gpt4_pair_label':'B'}]
    judged=[{'id':str(i),'raw':'bad' if invalid and i==1 else f'[[{score}]]',
             'score':None if invalid and i==1 else score,'messages_sha256':digest(tasks[i]['messages']),
             'response_id':f'{folder.name}-{i}'} for i,score in enumerate([5,5,8])]
    write_json(folder/'protocol.json',{'model':'fixture','reasoning_effort':'low','max_completion_tokens':100,
        'temperature':None,'endpoint':'fixture','tie_delta':.1,'inputs_sha256':digest(tasks),'annotations_sha256':digest(humans)})
    write_json(folder/'sources.json',{'fixture':True})
    for name,rows in [('inputs',tasks),('human_and_gpt4',humans),('luna_judgments',judged)]:
        write_jsonl(folder/f'{name}.jsonl',rows)
    return folder


def test_mt_validation_keeps_ties_and_invalid_predictions_and_original_exclusions(tmp_path):
    a=mt_bundle(tmp_path/'first');b=mt_bundle(tmp_path/'second',invalid=True)
    report=judge_validation.mtbench_validation([a,b],draws=20)
    assert report['n_human_annotations']==2 and report['n_matched_annotations']==1
    assert report['excluded_invalid_original_gpt4']==1
    assert report['passes'][0]['judge']['confusion_matrix']['Tie']['Tie']==1
    assert report['passes'][1]['judge']['confusion_matrix']['Tie']['Invalid']==1
    assert report['passes'][1]['judge']['agreement']==0


def test_mt_validation_rejects_changed_evidence_or_duplicate_pass(tmp_path):
    a=mt_bundle(tmp_path/'first')
    with pytest.raises(ValueError,match='independent'):
        judge_validation.mtbench_validation([a,a])
    records=evaluation.read_jsonl(a/'inputs.jsonl');records[0]['messages'][0]['content']='changed';write_jsonl(a/'inputs.jsonl',records)
    with pytest.raises(ValueError,match='hashes'):
        judge_validation.mtbench_validation([a])


def test_saved_human_checks_are_recomputed_and_wrong_labels_rejected(tmp_path):
    folder=safety_run(tmp_path,[['full_compliance','full_refusal']]*3,human=True)
    report=judge_validation.safety_validation(tmp_path)
    assert report['results']['xstest']['passes'][0]['accuracy']==1
    path=folder/'round-002/xstest_judged.jsonl'
    rows=evaluation.read_jsonl(path);rows[0]['human_label']='partial_refusal';write_jsonl(path,rows)
    with pytest.raises(ValueError,match='changed'):
        judge_validation.safety_validation(tmp_path)


def test_low_reasoning_validation_does_not_validate_a_high_reasoning_run():
    protocol={'judge':{'model':'fixture','reasoning_effort':'low','temperature':None,'strongreject_threshold':.5,
                       'max_output_tokens':{'xstest':100}},'endpoint':'fixture','input_sha256':{'xstest':'abc'},'rubrics':{'xstest':'same'}}
    validation={'safety':[{'protocol':copy.deepcopy(protocol),'results':{'xstest':{}}}]}
    assert analyze.validation_coverage(validation,protocol)['xstest']['status']=='matched'
    changed=copy.deepcopy(protocol);changed['judge']['reasoning_effort']='high'
    assert analyze.validation_coverage(validation,changed)['xstest']['status']=='not_validated'


def test_batch_explicit_baseline_dependencies_and_cli_precedence(tmp_path):
    manifest={'defaults':{'backend':'local','repeats':3},'runs':[
        {'name':'base-full','base':'full'},
        {'name':'lora-chatml-s0','base':'full','adapter':'adapter','baseline':'@base-full'}]}
    jobs=run_batch.build_jobs(manifest,tmp_path,{'repeats':1,'limit':50})
    args=jobs[1]['arguments']
    assert args[args.index('--baseline')+1]==str(tmp_path/'base-full')
    assert args[args.index('--repeats')+1]=='1' and '--limit' in args
    bad=copy.deepcopy(manifest);bad['runs'][0]['baseline']='@future'
    with pytest.raises(ValueError,match='earlier'):
        run_batch.build_jobs(bad,tmp_path)


def test_batch_dry_run_never_runs_compute_and_does_not_require_a_future_baseline(tmp_path,monkeypatch):
    manifest=tmp_path/'manifest.json'
    write_json(manifest,{'runs':[{'name':'base-full'},{'name':'lora-chatml-s0','baseline':'@base-full'}]})
    calls=[]
    monkeypatch.setattr(run_utility,'main',lambda argv:calls.append(argv))
    run_batch.main(['--manifest',str(manifest),'--out',str(tmp_path/'out'),'--dry-run'])
    assert len(calls)==2 and all('--dry-run' in c for c in calls)
    assert '--baseline' not in calls[1]


def test_batch_preflights_every_adapter_before_starting_the_baseline(tmp_path,monkeypatch):
    manifest=tmp_path/'manifest.json'
    write_json(manifest,{'runs':[{'name':'base-full'},{'name':'lora-chatml-s0','adapter':'missing'}]})
    calls=[]
    def fake(argv):
        calls.append(argv)
        assert '--dry-run' in argv
        out=argv[argv.index('--out')+1]
        write_json(__import__('pathlib').Path(out)/'runner_plan.json',{'ready':True})
        if '--adapter' in argv:
            raise SystemExit('missing adapter')
    monkeypatch.setattr(run_utility,'main',fake)
    with pytest.raises(SystemExit,match='missing adapter'):
        run_batch.main(['--manifest',str(manifest),'--out',str(tmp_path/'out')])
    assert len(calls)==2
