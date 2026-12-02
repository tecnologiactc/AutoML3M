"""REMOTE ENTRY POINT. Never run locally: AutoGluon + surrogate fitting in SageMaker."""
import os,json,time,hashlib,platform
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor,export_text
from sklearn.metrics import accuracy_score,r2_score,mean_absolute_error,mean_squared_error

def main():
    assert os.environ.get('SM_CHANNEL_DATA'), 'This entry point is cloud-only.'
    from autogluon.tabular import TabularPredictor
    import autogluon.tabular
    out=Path(os.environ.get('SM_OUTPUT_DATA_DIR','/opt/ml/output/data'));out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((Path(os.environ['SM_CHANNEL_CONFIG'])/'config.json').read_text())
    frame=pd.read_csv(Path(os.environ['SM_CHANNEL_DATA'])/'data.csv')
    init=dict(cfg['predictor_init_args']);label=init['label'];reg=init.get('problem_type')=='regression'
    frame=frame.dropna(subset=[label]);indices=np.arange(len(frame));strat=None if reg else frame[label]
    train,rest=train_test_split(indices,test_size=.4,random_state=20261127,stratify=strat)
    sf,fh=train_test_split(rest,test_size=.5,random_state=20261128,stratify=None if reg else frame.iloc[rest][label])
    split=pd.DataFrame({'row_id':indices,'partition':['training' if i in set(train) else 'surrogate_fit' if i in set(sf) else 'fidelity_holdout' for i in indices]})
    split.to_csv(out/'split_manifest.csv',index=False)
    init['path']=os.environ.get('SM_MODEL_DIR','/opt/ml/model')
    fit=dict(cfg['predictor_fit_args']);fit['train_data']=frame.iloc[train].copy()
    start=time.perf_counter();predictor=TabularPredictor(**init).fit(**fit);training_seconds=time.perf_counter()-start
    features=predictor.features();xfit=frame.iloc[sf][features].copy();xtest=frame.iloc[fh][features].copy()
    yfit=predictor.predict(xfit);ytest=predictor.predict(xtest)
    cat=xfit.select_dtypes(exclude=['number','bool']).columns.tolist();num=[x for x in features if x not in cat]
    for col in cat:xfit[col]=xfit[col].fillna('[missing]').astype(str);xtest[col]=xtest[col].fillna('[missing]').astype(str)
    encoder=ColumnTransformer([('numeric',SimpleImputer(strategy='median',keep_empty_features=True),num),('categorical',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),cat)],remainder='drop')
    tree=DecisionTreeRegressor(max_depth=3,random_state=42) if reg else DecisionTreeClassifier(max_depth=3,random_state=42)
    start=time.perf_counter();surrogate=make_pipeline(encoder,tree).fit(xfit,yfit);surrogate_seconds=time.perf_counter()-start
    approx=surrogate.predict(xtest)
    fidelity={'r2':float(r2_score(ytest,approx)),'mae':float(mean_absolute_error(ytest,approx)),'rmse':float(np.sqrt(mean_squared_error(ytest,approx)))} if reg else {'agreement':float(accuracy_score(ytest,approx))}
    predictions=pd.DataFrame({'row_id':fh,'automl_prediction':np.asarray(ytest),'surrogate_prediction':approx,'observed_target':frame.iloc[fh][label].to_numpy()});predictions.to_csv(out/'heldout_predictions.csv',index=False)
    board=predictor.leaderboard(silent=True);board.to_csv(out/'leaderboard.csv',index=False)
    selected=str(getattr(predictor,'model_best',board.iloc[0]['model']));metric=str(predictor.eval_metric.name)
    best=board[board['model']==selected].iloc[0]
    result={'case_id':cfg['case_id'],'status':'completed','autogluon_version':autogluon.tabular.__version__,'python':platform.python_version(),'selected_model':selected,'metric':metric,'validation_score_signed':float(best['score_val']),'validation_score_natural':float(best['score_val'])*predictor.eval_metric._sign,'n_total':len(frame),'n_training':len(train),'n_surrogate_fit':len(sf),'n_fidelity_holdout':len(fh),'split_seed':[20261127,20261128],'features':features,'surrogate_depth':tree.get_depth(),'surrogate_max_depth':3,'surrogate_nodes':tree.tree_.node_count,'fidelity_against':'AutoGluon predictions on rows excluded from both model training and surrogate fitting','fidelity':fidelity,'training_seconds':training_seconds,'surrogate_fit_seconds':surrogate_seconds,'feature_importances':dict(zip(num+cat,map(float,tree.feature_importances_))),'ground_truth_test_metrics':{k:float(v) for k,v in predictor.evaluate(frame.iloc[fh],silent=True).items()}}
    (out/'result.json').write_text(json.dumps(result,indent=2))
    rules=export_text(tree,feature_names=num+cat);(out/'surrogate_rules.txt').write_text(rules)
    xai=f"# Depth-three surrogate\nFit rows: {len(sf)}; disjoint fidelity holdout: {len(fh)}.\nFidelity to AutoGluon predictions: {json.dumps(fidelity)}.\nThis is an approximation of model behavior, not a causal explanation.\nFeature importance: {json.dumps(result['feature_importances'])}\n\n{rules}"
    (out/'input_xai_report.md').write_text(xai)
    (out/'input_autogluon_output.txt').write_text(f"Selected model: {selected}\nOptimized metric: {metric}\nValidation value (natural metric direction): {result['validation_score_natural']}\nAutoGluon internal validation, not independent test performance.\n"+board.to_string(index=False))
    print('AUTOML3M_RESULT '+json.dumps(result))
if __name__=='__main__':main()
