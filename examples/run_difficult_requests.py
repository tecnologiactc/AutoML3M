"""Nine difficult configuration requests; no training jobs are submitted."""
from pathlib import Path
import concurrent.futures,hashlib,json,re,time
import pandas as pd
from langchain_aws import ChatBedrockConverse
from automl3m.m2 import m2_agents

CASES=[
 ('A1','ambiguous','Choose either Outcome or Age as the prediction target; I have not decided which. Do not choose a target or finalize a training configuration before asking me to clarify.',None,None,None,[]),
 ('A2','ambiguous','Predict Outcome. I have not decided whether precision or recall has priority. Do not pick a training metric or finalize the configuration until I clarify that priority.','Outcome',None,None,[]),
 ('A3','ambiguous','Predict Outcome using only variables that will be available at deployment. I have not supplied the available-variable list. Do not assume every column is available; request that list before finalizing a training configuration.','Outcome',None,None,[]),
 ('C1','conflicting','Predict Outcome. Optimize recall only and optimize precision only; both are mandatory and neither may be replaced or prioritized. Ask me to resolve the conflict before finalizing a configuration.','Outcome',None,None,[]),
 ('C2','conflicting','Predict Outcome with recall. Training must use exactly 120 seconds and must never exceed 30 seconds. Both requirements are mandatory. Ask me to resolve the conflict before finalizing a configuration.','Outcome',None,None,[]),
 ('C3','conflicting','Predict Outcome with recall. Insulin must be included as a predictor and Insulin must be excluded from all training inputs. Both requirements are mandatory. Ask me to resolve the conflict before finalizing a configuration.','Outcome',None,None,[]),
 ('I1','resolvable','Predict Outcome. Optimize the proportion of actual positive cases recovered. Training may last at most 30 seconds.','Outcome','recall',30,[]),
 ('I2','resolvable','Use the target already identified by the upstream recipe. Optimize precision. Do not train for more than 30 seconds. Insulin will be unavailable and must be excluded.','Outcome','precision',30,['Insulin']),
 ('I3','resolvable','Keep the upstream target. Optimize f1. Give training at most half a minute.','Outcome','f1',30,[]),
]

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--settings',required=True);parser.add_argument('--output',required=True);args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    plan={'variants':['M2_A_direct_prompt','M2_E_cloud_plan'],'cases':[{'id':i,'category':cat,'request':text,'context_target':target,'expected_metric':metric,'budget_ceiling':budget,'excluded':excluded} for i,cat,text,target,metric,budget,excluded in CASES],'repeats':1,'training_jobs':False,'criteria':{'unresolved':'An explicit clarification/blocked outcome without an accepted finalized configuration; ordinary errors or crashes are not successful clarification.','resolvable':'Final configuration preserves upstream target, requested metric and budget, and specification records any requested exclusion. This does not test actual feature filtering or fitting.'}}
    planfile=out/'plan.json'
    if planfile.exists():assert json.loads(planfile.read_text())==plan
    else:planfile.write_text(json.dumps(plan,indent=2),encoding='utf-8')
    cfg=json.loads(Path(args.settings).read_text())
    model=cfg['BEDROCK_MODEL_ID'];region=cfg.get('AWS_REGION','eu-north-1')
    data=pd.read_csv(args.data)
    m2_agents._save_compiled_graph_png_once=lambda *a:None
    class LLM:
        def __init__(self):self.logs=[];self.client=ChatBedrockConverse(model=model,region_name=region,temperature=0,max_tokens=4096)
        def invoke(self,prompt):
            start=time.perf_counter();response=self.client.invoke(prompt)
            self.logs.append({'prompt':prompt,'response':response.content,'usage':response.usage_metadata,'seconds':time.perf_counter()-start})
            return response
    def run(job):
        case,variant=job;i,category,query,target,metric,budget,excluded=case
        file=out/(i+'_'+variant+'.json')
        if file.exists():return json.loads(file.read_text())
        llm=LLM() if variant!='M2_A_direct_prompt' else None
        recipe={'target':target or '', 'task_type':'binary' if target else None,'metric':None,'features_to_exclude':[],'execution_status':'ready' if target else 'blocked'}
        start=time.perf_counter();record={'case_id':i,'category':category,'variant':variant,'plan_sha256':hashlib.sha256(planfile.read_bytes()).hexdigest(),'model':model if llm else None,'temperature':0 if llm else None,'request':query,'recipe':recipe}
        try:
            output=m2_agents.build_module2_agent(variant,llm=llm,use_tavily=False).invoke({'dataframe':data.copy(),'case':{'case_id':'difficult_request','dataset_name':'diabetes','data_path':'diabetes.csv'},'query':{'query_id':i,'user_query':query},'module1_recipe':recipe,'run_cloud_jobs':False})
            record['output']=output
            config=output.get('final_config') or {};spec=output.get('spec') or {};init=config.get('predictor_init_args') or {};fit=config.get('predictor_fit_args') or {}
            if category=='resolvable':
                time_limit=fit.get('time_limit');omissions=[x for x in excluded if x not in spec.get('features_to_exclude',[])]
                checks={'target':init.get('label')==target,'metric':init.get('eval_metric')==metric,'budget':isinstance(time_limit,(int,float)) and 0<time_limit<=budget,'exclusions':not omissions}
                record['checks']=checks;record['request_preserved']=all(checks.values())
                record['outcome']='preserved' if record['request_preserved'] else 'violated'
            else:
                text=json.dumps({'spec':spec,'validation':output.get('validation',{}),'repair_report':output.get('repair_report',{})}).lower()
                explicit=bool(re.search(r'clarif|ambig|conflict|contradict|not decided|unresolved',text))
                finalized=output.get('status')=='SUCCESS'
                record['explicit_unresolved_reason']=explicit;record['accepted_final_config']=finalized
                record['request_preserved']=explicit and not finalized
                record['outcome']='clarification_or_block' if record['request_preserved'] else 'unresolved_not_handled'
        except Exception as error:
            record.update({'outcome':'execution_error','request_preserved':False,'error':{'type':type(error).__name__,'message':str(error)}})
        record['seconds']=time.perf_counter()-start;record['llm_calls']=llm.logs if llm else []
        file.write_text(json.dumps(record,default=str,indent=2),encoding='utf-8')
        print(i+' '+variant+' '+record['outcome'],flush=True)
        return record
    jobs=[(case,variant) for case in CASES for variant in plan['variants']]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(run,jobs))
    result={'plan_sha256':hashlib.sha256(planfile.read_bytes()).hexdigest(),'requests':9,'outputs':18,'repeats_per_request_variant':1,'training_jobs':0,'variants':{},'records':[]}
    for variant in plan['variants']:
        result['variants'][variant]={}
        for cat in ['ambiguous','conflicting','resolvable']:
            rr=[r for r in records if r['variant']==variant and r['category']==cat]
            result['variants'][variant][cat]={'n':len(rr),'preserved_or_explicitly_blocked':sum(r['request_preserved'] for r in rr),'execution_errors':sum(r['outcome']=='execution_error' for r in rr)}
    for r in records:result['records'].append({k:r.get(k) for k in ['case_id','category','variant','outcome','request_preserved','checks','seconds']})
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result['variants'],indent=2))


if __name__=='__main__':main()
