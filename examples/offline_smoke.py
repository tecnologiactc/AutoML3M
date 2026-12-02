"""Synthetic offline smoke check: no LLM, AWS calls, or fitting."""
import pandas as pd
from automl3m.m1.m1_tools import dataframe_profile_tool
from automl3m.m2 import m2_agents
from automl3m.m3.m3_agents import build_module3_agent
from automl3m.m3.m3_schemas import Module3Case

frame=pd.DataFrame({'feature':[1,2,3,4],'Outcome':[0,1,0,1]})
profile=dataframe_profile_tool.invoke({'df':frame})
assert profile
m2_agents._save_compiled_graph_png_once=lambda *args:None
output=m2_agents.build_module2_agent('M2_A_direct_prompt').invoke({'dataframe':frame,'case':{'case_id':'synthetic','data_path':'synthetic.csv'},'query':{'user_query':'Predict Outcome'},'module1_recipe':{'target':'Outcome','task_type':'binary','metric':'recall','features_to_exclude':[]},'run_cloud_jobs':False})
assert output['final_config']['predictor_init_args']['label']=='Outcome'
case=Module3Case(case_id='synthetic',query_id='synthetic',input_type='text',audience='domain specialist',input_artifact_path='',xai_artifact_path='',autogluon_text='Selected model: SyntheticModel\nOptimized metric: recall\nValidation value: 0.8\n',xai_text='Synthetic surrogate, not causal. feature: 1.0')
report=build_module3_agent('M3_A_deterministic_baseline').invoke({'case':case})
assert report['final_report']
print('Offline synthetic smoke passed. No training, network, or LLM calls.')
