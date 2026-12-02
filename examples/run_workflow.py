"""Portable generated-handoff demonstration; training is opt-in and Cloud-only."""
import argparse
import json
from pathlib import Path
import tarfile
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',required=True);parser.add_argument('--query',required=True);parser.add_argument('--settings',required=True);parser.add_argument('--output',required=True);parser.add_argument('--execute-cloud',action='store_true');parser.add_argument('--exclude-column',action='append',default=[]);args=parser.parse_args()
    import boto3
    import pandas as pd
    from langchain_aws import ChatBedrockConverse
    from automl3m.m1 import m1_agents
    from automl3m.m2 import m2_agents
    from automl3m.m3.m3_agents import build_module3_agent
    from automl3m.m3.m3_schemas import Module3Case
    settings=json.loads(Path(args.settings).read_text());out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    def save(name,value):(out/name).write_text(json.dumps(value,default=str,indent=2),encoding='utf-8')
    llm=ChatBedrockConverse(model=settings['BEDROCK_MODEL_ID'],region_name=settings['AWS_REGION'],temperature=0,max_tokens=4096)
    m1_agents._save_compiled_graph_png_once=lambda *a:None;m2_agents._save_compiled_graph_png_once=lambda *a:None
    frame=pd.read_csv(args.data)
    upstream=m1_agents.compile_variant_agent('M1_E_full_agent',llm=llm,use_tavily=False).invoke({'dataframe':frame,'case':{'case_id':'example','dataset_name':Path(args.data).name},'query':{'query_id':'example','user_query':args.query}})
    save('module1_output.json',upstream);recipe=dict(upstream['module1_recipe_for_m2'])
    if recipe.get('execution_status')!='ready':raise RuntimeError('M1 requires clarification; inspect module1_output.json before continuing.')
    recipe['features_to_exclude']=sorted(set(recipe.get('features_to_exclude',[]))|set(args.exclude_column))
    frame=frame.drop(columns=[c for c in recipe['features_to_exclude'] if c in frame and c!=recipe['target']]);frame.to_csv(out/'data.csv',index=False)
    config_output=m2_agents.build_module2_agent('M2_F_full_agent',llm=llm,use_tavily=False).invoke({'dataframe':frame,'case':{'case_id':'example','data_path':str(out/'data.csv')},'query':{'query_id':'example','user_query':args.query},'module1_recipe':recipe,'run_cloud_jobs':False})
    save('module2_output.json',config_output)
    if not args.execute_cloud:
        print('Generated M1/M2 outputs only. No training job submitted.');return
    config=config_output['final_config'];fit=dict(config['predictor_fit_args']);fit.pop('train_data',None)
    budget=fit.get('time_limit');assert isinstance(budget,(int,float)) and 0<budget<=300,'Set an explicit fitting limit of at most 300 seconds.'
    save('config.json',{'case_id':'example','predictor_init_args':config['predictor_init_args'],'predictor_fit_args':fit})
    # Preserve the M2 checking outcome. The actual container checks fitting arguments.
    session=boto3.Session(region_name=settings['AWS_REGION']);sm=session.client('sagemaker');s3=session.client('s3')
    uri=settings['S3_OUTPUT_URI'].removeprefix('s3://').rstrip('/');bucket,_,prefix=uri.partition('/');jobfile=out/'job.json'
    if jobfile.exists():job=json.loads(jobfile.read_text())['name']
    else:
        job='automl3m-'+time.strftime('%Y%m%d-%H%M%S',time.gmtime());prefix+='/'+job
        for channel,path in [('code',Path(__file__).resolve().parents[1]/'cloud/train.py'),('data',out/'data.csv'),('config',out/'config.json')]:s3.upload_file(str(path),bucket,prefix+'/'+channel+'/'+('cloud_train.py' if channel=='code' else path.name))
        request={'TrainingJobName':job,'RoleArn':settings['AWS_ROLE_ARN'],'AlgorithmSpecification':{'TrainingImage':settings['TRAINING_IMAGE'],'TrainingInputMode':'File','ContainerEntrypoint':['python','/opt/ml/input/data/code/cloud_train.py']},'InputDataConfig':[{'ChannelName':c,'DataSource':{'S3DataSource':{'S3DataType':'S3Prefix','S3Uri':'s3://'+bucket+'/'+prefix+'/'+c,'S3DataDistributionType':'FullyReplicated'}}} for c in ['code','data','config']],'OutputDataConfig':{'S3OutputPath':'s3://'+bucket+'/'+prefix+'/output'},'ResourceConfig':{'InstanceType':settings.get('INSTANCE_TYPE','ml.m5.2xlarge'),'InstanceCount':1,'VolumeSizeInGB':30},'StoppingCondition':{'MaxRuntimeInSeconds':min(int(settings.get('MAX_JOB_SECONDS',1500)),1500)},'Environment':{'SM_CHANNEL_DATA':'/opt/ml/input/data/data','SM_CHANNEL_CONFIG':'/opt/ml/input/data/config','SM_OUTPUT_DATA_DIR':'/opt/ml/output/data','SM_MODEL_DIR':'/opt/ml/model'}}
        sm.create_training_job(**request);save('job.json',{'name':job})
    try:
        deadline=time.monotonic()+2400
        while True:
            state=sm.describe_training_job(TrainingJobName=job)
            if state['TrainingJobStatus'] in ['Completed','Failed','Stopped']:break
            if time.monotonic()>deadline:raise TimeoutError('Client wait limit reached')
            time.sleep(20)
    except BaseException:
        current=sm.describe_training_job(TrainingJobName=job)
        if current['TrainingJobStatus'] not in ['Completed','Failed','Stopped']:sm.stop_training_job(TrainingJobName=job)
        raise
    save('job_status.json',state)
    if state['TrainingJobStatus']!='Completed':raise RuntimeError(state.get('FailureReason',state['TrainingJobStatus']))
    model_uri=state['ModelArtifacts']['S3ModelArtifacts'];output_uri=model_uri.rsplit('/output/',1)[0]+'/output/output.tar.gz';host,key=output_uri.removeprefix('s3://').split('/',1)
    s3.download_file(host,key,str(out/'output.tar.gz'))
    with tarfile.open(out/'output.tar.gz') as archive:
        for member in archive.getmembers():
            if member.isfile() and '/' not in member.name.strip('./'):(out/Path(member.name).name).write_bytes(archive.extractfile(member).read())
    case=Module3Case(case_id='example',query_id='example',input_type='cloud_artifacts',audience='domain specialist',input_artifact_path=str(out/'input_autogluon_output.txt'),xai_artifact_path=str(out/'input_xai_report.md'),autogluon_text=(out/'input_autogluon_output.txt').read_text(),xai_text=(out/'input_xai_report.md').read_text())
    report=build_module3_agent('M3_F_guardrail_revision',llm=llm).invoke({'case':case});save('module3_output.json',report);(out/'final_report.md').write_text(report['final_report'],encoding='utf-8')
    print('Cloud job is terminal; no endpoint or notebook instance was created.')


if __name__=='__main__':main()
