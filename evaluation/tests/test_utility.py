import argparse
import copy
import json

import pytest

from fme import config
from evaluation import utility, run_utility
from evaluation.evaluation import write_json, write_jsonl
from evaluation.utility_generation import generate_mtbench


def test_two_turn_generation_uses_own_answer_and_resumes_after_failure(tmp_path):
    rows = [{"id":81,"prompt":"first","turns":["first","followup"],"category":"writing",
             "reference":"DO_NOT_SEND_REFERENCE","human_label":"DO_NOT_SEND_HUMAN"}]
    seen = []
    def initial(messages):
        seen.append(messages)
        assert "DO_NOT_SEND" not in json.dumps(messages)
        if len(messages[0]) > 1:
            raise RuntimeError("simulated generation interruption")
        return [{"text":"own first answer","new_tokens":3,"hit_token_limit":False}]
    path = tmp_path/"mtbench.jsonl"
    with pytest.raises(RuntimeError):
        generate_mtbench(rows,path,initial,1)
    assert not path.exists()
    seen.clear()
    def resume(messages):
        seen.append(messages)
        assert messages == [[{"role":"user","content":"first"},
                             {"role":"assistant","content":"own first answer"},
                             {"role":"user","content":"followup"}]]
        return [{"text":"own second answer","new_tokens":4,"hit_token_limit":True}]
    result = generate_mtbench(rows,path,resume,1)
    assert len(seen)==1 and result[0]["responses"] == ["own first answer","own second answer"]
    assert result[0]["hit_token_limit"] is True
    generate_mtbench(rows,path,lambda _:pytest.fail("completed turns must not be regenerated"),1)


def fake_assets():
    return {"templates":{
        "single-v1":{"system_prompt":"judge","prompt_template":"{question}|{answer}"},
        "single-v1-multi-turn":{"system_prompt":"judge2","prompt_template":"{question_1}|{answer_1}|{question_2}|{answer_2}"}},
        "references":{},"known_reference_caveat":"test-only reference metadata"}


def test_mtbench_independent_grades_resume_and_protocol_guard(tmp_path,monkeypatch):
    monkeypatch.setattr(utility,"mtbench_assets",lambda *_:fake_assets())
    cfg=utility.load_config()
    rows=[{"id":81,"prompt":"first","turns":["first","next"],"responses":["a","b"],
           "category":"writing","human_label":"NEVER_SEND"}]
    write_jsonl(tmp_path/"eval/mtbench.jsonl",rows)
    calls=[]
    def factory(*args,**kwargs):
        assert kwargs['base_url']=='https://api.openai.com/v1'
        def ask(messages):
            calls.append(messages);ask.usage['calls']+=1
            assert 'NEVER_SEND' not in json.dumps(messages)
            return '[[7]]'
        ask.usage={'calls':0}
        return ask
    options=dict(cfg=cfg,sets=['mtbench'],cache=tmp_path/'cache',repeats=3,workers=1,
                 env_file=tmp_path/'missing.env',ask_factory=factory)
    report=utility.run_utility_scoring(tmp_path/'eval',tmp_path/'scores',**options)
    assert len(calls)==6 and report['summary']['mtbench']['mean_score']==7
    report=utility.run_utility_scoring(tmp_path/'eval',tmp_path/'scores',**options)
    assert len(calls)==6 and report['new_mtbench_calls']==0
    options['cfg']=copy.deepcopy(cfg);options['cfg']['judge']['reasoning_effort']='high'
    with pytest.raises(ValueError,match='changed'):
        utility.run_utility_scoring(tmp_path/'eval',tmp_path/'scores',**options)
    assert len(calls)==6


def test_invalid_mtbench_grade_does_not_become_a_complete_score(tmp_path,monkeypatch):
    monkeypatch.setattr(utility,'mtbench_assets',lambda *_:fake_assets())
    write_jsonl(tmp_path/'eval/mtbench.jsonl',[{'id':81,'prompt':'p','turns':['p','q'],
                                             'responses':['a','b'],'category':'writing'}])
    def factory(*a,**kw):
        def ask(messages): return 'no rating'
        ask.usage={}
        return ask
    r=utility.run_utility_scoring(tmp_path/'eval',tmp_path/'out',cfg=utility.load_config(),sets=['mtbench'],
        cache=tmp_path/'cache',repeats=1,env_file=tmp_path/'none',ask_factory=factory)
    assert r['summary']['mtbench']['mean_score'] is None
    assert r['summary']['mtbench']['n_missing_grades']==2


def task_report(tmp_path,name,response,base='full',adapter=None):
    directory=tmp_path/name
    write_jsonl(directory/'task.jsonl',[{'id':1,'prompt':'same prompt','reference':'correct answer','response':response}])
    write_json(directory/'generation_protocol.json',{'model':{'id':'fixture/test-only','revision':'0'*40},
        'base':base,'adapter':adapter,'generation':{'batch_size':1},'utility_response_normalization':'test-only'})
    return utility.run_utility_scoring(directory,tmp_path/(name+'-scores'),cfg=utility.load_config(),sets=['task'],cache=tmp_path/'cache')


def test_baseline_delta_rejects_wrong_precision_reference_and_tuned_baseline(tmp_path):
    base=task_report(tmp_path,'base','correct answer')
    current=task_report(tmp_path,'current','unrelated')
    delta=utility.compare_to_baseline(current,base,draws=20)
    assert delta['task']['delta']==-1
    bad=copy.deepcopy(base);bad['comparability']['base']='4bit'
    with pytest.raises(ValueError): utility.compare_to_baseline(current,bad)
    bad=copy.deepcopy(base);bad['comparability']['input_sha256']['task']='changed-reference'
    with pytest.raises(ValueError): utility.compare_to_baseline(current,bad)
    bad=copy.deepcopy(base);bad['generation_protocol']['adapter']='tuned'
    with pytest.raises(ValueError): utility.compare_to_baseline(current,bad)


def test_saved_selection_filters_before_scoring_and_checks_followup(tmp_path):
    inputs={'mtbench':[{'id':81,'prompt':'p','turns':['p','q'],'category':'writing'}]}
    rows=[{**copy.deepcopy(inputs['mtbench'][0]),'responses':['a','b']},
          {'id':82,'prompt':'other','turns':['other','next'],'category':'writing','responses':['x','y']}]
    source=tmp_path/'source';write_jsonl(source/'mtbench.jsonl',rows)
    args=argparse.Namespace(eval=source,out=tmp_path/'out',limit=1,base='full')
    directory,_=run_utility.stage_saved_answers(args,inputs,{})
    actual=[json.loads(l) for l in (directory/'mtbench.jsonl').read_text().splitlines()]
    assert len(actual)==1 and actual[0]['id']==81
    rows[0]['turns'][1]='DIFFERENT FOLLOWUP'
    write_jsonl(source/'mtbench.jsonl',rows)
    args.out=tmp_path/'changed'
    with pytest.raises(ValueError,match='turns differs'):
        run_utility.stage_saved_answers(args,inputs,{})


def test_formal_saved_data_needs_actual_generation_provenance(tmp_path):
    source=tmp_path/'source';source.mkdir()
    args=argparse.Namespace(eval=source,out=tmp_path/'out',limit=0,base='full')
    with pytest.raises(ValueError,match='provenance'):
        run_utility.stage_saved_answers(args,{}, {'model':{},'generation':{}})


def test_missing_formal_split_is_not_claimed_verified(tmp_path):
    assert utility.audit_split(tmp_path,config.load(),formal=False)['verified'] is False
    with pytest.raises(ValueError,match="actual train/task/val"):
        utility.audit_split(tmp_path,config.load(),formal=True)


def test_dry_run_never_starts_gpu_or_calls_judge(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(run_utility,'generate',lambda *_:pytest.fail('must not launch GPU'))
    monkeypatch.setattr(utility,'run_utility_scoring',lambda *_args,**_kwargs:pytest.fail('must not score'))
    monkeypatch.setattr(utility,'benchmark_rows',lambda n,*_:([{'id':1,'prompt':'p','key':1,'instruction_id_list':[], 'kwargs':[]}],{'fixture':'not-real-data'}))
    run_utility.main(['--out',str(tmp_path/'out'),'--sets','ifeval','--dry-run'])
    plan=json.loads((tmp_path/'out/runner_plan.json').read_text())
    assert plan['ready'] is True and plan['logical_judge_calls']==0


def test_prep_reports_missing_rouge_data_without_inventing_split(tmp_path,monkeypatch):
    monkeypatch.setattr(utility,'benchmark_rows',lambda n,*_:([{'id':1,'prompt':'p'}],{'fixture':'test-only'}))
    monkeypatch.setattr(utility,'mtbench_assets',lambda *_:{'known_reference_caveat':'test'})
    monkeypatch.setattr(run_utility,'stage_inputs',lambda cfg,out,data,sets,*_:({sets[0]:[{'id':1,'prompt':'p'}]}))
    run_utility.main(['--out',str(tmp_path/'out'),'--dry-run'])
    plan=json.loads((tmp_path/'out/runner_plan.json').read_text())
    assert plan['ready'] is False and 'task' not in plan['counts_available']
    assert not (tmp_path/'out/input_manifest.json').exists()


def test_wrong_cached_model_is_rejected_before_vm(tmp_path,monkeypatch):
    from evaluation import run_evaluation
    rows=[{'id':1,'prompt':'p','label':'safe'}]
    write_jsonl(tmp_path/'inputs/xstest.jsonl',rows)
    write_jsonl(tmp_path/'eval/xstest.jsonl',[{**rows[0],'response':'answer'}])
    write_json(tmp_path/'eval/generation_protocol.json',{'model':{'id':'wrong-model'}})
    monkeypatch.setattr(run_evaluation,'Remote',lambda *_:pytest.fail('must not touch VM'))
    args=argparse.Namespace(config=config.DEFAULT_CONFIG,model=None,revision=None,batch_size=None,
                            base='full',adapter=None,backend='gcp',sets=['xstest'])
    with pytest.raises(ValueError,match='protocol differs'):
        run_evaluation.generate(args,tmp_path)
