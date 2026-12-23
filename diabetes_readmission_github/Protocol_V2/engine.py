"""Protocol V2 pilot: fixed common holdout, traceable pre-inner SMOTENC."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import sys,json,time,warnings,tempfile,hashlib,gc,subprocess
from pathlib import Path
from itertools import combinations
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(OLD))
import numpy as np,pandas as pd,joblib,psutil
from sklearn.model_selection import GroupShuffleSplit,train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from lightgbm import LGBMClassifier
from preparation import FixedPreparation,NUMERIC,CATS,SCHEMA
from provenance import TracedSMOTENC
from assignment import assigned_lineage
from calibration_v2 import fit_all,apply,cal_stats
from day01 import require,digest,load_raw,cohort,partition
from day03 import publish
from final_test import safe_rates
MODE=os.environ.get('V2_MODE','main');require(MODE in ['main','sensitivity'],'Invalid mode')
CONFIG=ROOT/f'config/protocol_v2_{MODE}.json'
def cfg():return json.loads(CONFIG.read_text(encoding='utf8'))
def state():
 import importlib.metadata as md
 files=[CONFIG,Path(__file__),*sorted((ROOT/'src').glob('*.py')),OLD/'data/raw/diabetic_data.csv',OLD/'data/raw/IDS_mapping.csv']
 return {'hashes':{str(p.relative_to(OLD)):digest(p) for p in files},'versions':{x:md.version(x) for x in ['numpy','pandas','scipy','scikit-learn','imbalanced-learn','lightgbm','joblib']}}
def build_splits(seed):
 dest=ROOT/f'artifacts/{MODE}_seed_{seed}/splits'
 if dest.exists():return audit_folder(dest)
 c=cfg();raw=load_raw(OLD/'data/raw/diabetic_data.csv',{'max_input_mb':200});df=cohort(raw,{'exclude_discharge_codes':c['main_excludes_discharge_codes'],'target_positive':'<30'})
 outer=partition(df,seed);outer['development']=outer.pop('train');dev=outer['development'].reset_index(drop=True)
 ep,ei=train_test_split(np.arange(len(dev)),test_size=.25,random_state=seed+3,stratify=dev.target)
 pi,pj=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+3).split(dev,groups=dev.patient_nbr))
 dest.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_split_') as td:
  td=Path(td)
  for n,x in outer.items():x.to_csv(td/f'{n}.csv',index=False)
  membership=dev[['encounter_id','patient_nbr','target']].copy();membership['encounter_partition']='Internal Test';membership.loc[ep,'encounter_partition']='Train';membership['patient_partition']='Internal Test';membership.loc[pi,'patient_partition']='Train';membership.to_csv(td/'inner_membership.csv',index=False)
  pairs=[]
  for (a,x),(b,y) in combinations(outer.items(),2):
   po=len(set(x.patient_nbr)&set(y.patient_nbr));eo=len(set(x.encounter_id)&set(y.encounter_id));require(po==0 and eo==0,'Outer overlap');pairs.append({'a':a,'b':b,'patient_overlap':po,'encounter_overlap':eo})
  pd.DataFrame(pairs).to_csv(td/'outer_overlap.csv',index=False)
  for col in ['encounter_partition','patient_partition']:
   train=membership[membership[col]=='Train'];internal=membership[membership[col]=='Internal Test'];require(not set(train.encounter_id)&set(internal.encounter_id),'Inner encounter overlap')
   if col=='patient_partition':require(not set(train.patient_nbr)&set(internal.patient_nbr),'Inner patient overlap')
  (td/'manifest.json').write_text(json.dumps({'state':state(),'outputs':{f.name:digest(f) for f in td.iterdir()}},indent=2));publish(td,dest)
 audit_folder(dest)
def audit_folder(dest):
 m=json.loads((dest/'manifest.json').read_text());require(m['state']==state(),'Source/config/environment changed')
 for n,h in m['outputs'].items():require(digest(dest/n)==h,f'Changed {dest.name}/{n}')
def read_split(seed,n):return pd.read_csv(ROOT/f'artifacts/{MODE}_seed_{seed}/splits/{n}.csv',keep_default_na=False,na_values=[''],dtype={'patient_nbr':'string','encounter_id':'string','payer_code':'string'},low_memory=False)
def evaluation(y,p):
 from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,confusion_matrix,brier_score_loss
 y=np.asarray(y);p=np.asarray(p);z=p>=.5;tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
 return {'ROC_AUC':float(roc_auc_score(y,p)) if len(set(y))==2 else np.nan,'Average_Precision':float(average_precision_score(y,p)) if y.sum() else np.nan,'Precision':float(precision_score(y,z,zero_division=0)) if z.sum() else np.nan,'Recall':float(recall_score(y,z,zero_division=0)) if y.sum() else np.nan,'F1':float(f1_score(y,z,zero_division=0)) if y.sum()+z.sum() else np.nan,'Brier':float(brier_score_loss(y,p)),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),**cal_stats(y,p)}
def worker(seed,s,model):
 from scipy import sparse
 c=cfg();dest=ROOT/f'artifacts/{MODE}_seed_{seed}/{s}/{model}';dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():return audit_folder(dest)
 dev=read_split(seed,'development');mem=read_split(seed,'inner_membership');require(dev.encounter_id.tolist()==mem.encounter_id.tolist(),'Membership order drift')
 col='encounter_partition' if s in ['A','A_prime'] else 'patient_partition';train=mem[col]=='Train';internal=~train
 prep=FixedPreparation().fit(dev.loc[train]);Xdev=prep.transform(dev);orig=Xdev.loc[train].reset_index(drop=True);y=dev.loc[train,'target'].reset_index(drop=True)
 mapping=mem[['encounter_id','patient_nbr']].copy();mapping['partition']=mem[col];mapping=mapping.set_index('encounter_id');tracer=None;lineage=pd.DataFrame();xb=orig;yb=y
 if s in ['A','B','A_prime','C']:
  source=Xdev.reset_index(drop=True) if s in ['A','B'] else orig
  sy=dev.target.reset_index(drop=True) if s in ['A','B'] else y
  ids=mem[['encounter_id','patient_nbr']].reset_index(drop=True) if s in ['A','B'] else mem.loc[train,['encounter_id','patient_nbr']].reset_index(drop=True)
  tracer=TracedSMOTENC(categorical_features='auto',sampling_strategy=.5,k_neighbors=5,random_state=seed)
  res,ry=tracer.fit_resample(source,sy);lineage=assigned_lineage(tracer.lineage(ids),mapping,s)
  synthetic=res.iloc[len(source):].reset_index(drop=True);synthetic_y=pd.Series(ry).iloc[len(source):].reset_index(drop=True);keep=lineage.assigned_partition.eq('Train').to_numpy()
  xb=pd.concat([orig,synthetic.loc[keep]],ignore_index=True);yb=pd.concat([y,synthetic_y.loc[keep]],ignore_index=True)
  require(len(lineage)==len(res)-len(source),'Trace row mismatch')
  if s in ['A_prime','C']:require(not lineage.cross_partition_flag.any(),'Train-only sampling crosses partition')
 encoder=ColumnTransformer([('numeric','passthrough',NUMERIC),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=True,dtype=np.float32),CATS)],sparse_threshold=1.)
 XX=encoder.fit_transform(xb);require(sparse.issparse(XX) and np.isfinite(XX.data).all(),'Nonfinite or dense encoded input')
 parameters=dict(c['model_params'][model]);parameters['random_state']=seed;parameters['class_weight']='balanced' if s=='C0' else None
 if model=='LGBM':parameters['verbosity']=-1
 classifier=(LogisticRegression if model=='LR' else LGBMClassifier)(**parameters);start=time.monotonic()
 with warnings.catch_warnings(record=True) as caught:
  warnings.simplefilter('always');classifier.fit(XX,yb)
 require(not any(issubclass(w.category,ConvergenceWarning) for w in caught),'Classifier failed convergence')
 def base_predict(frame):return classifier.predict_proba(encoder.transform(prep.transform(frame)))[:,1]
 cal=read_split(seed,'calibration');val=read_split(seed,'validation');cp=base_predict(cal);vp=base_predict(val)
 with warnings.catch_warnings(record=True) as calwarnings:
  warnings.simplefilter('always');methods=fit_all(cal.target,cp)
 require(not any(issubclass(w.category,ConvergenceWarning) for w in calwarnings),'Calibration failed convergence')
 comparison=[]
 from sklearn.metrics import brier_score_loss
 for i,(n,m) in enumerate(methods.items()):comparison.append({'method':n,'tie_order':i,'validation_brier':float(brier_score_loss(val.target,apply(m,vp)))})
 selected=pd.DataFrame(comparison).sort_values(['validation_brier','tie_order']).iloc[0]['method']
 bundle={'preprocessor':prep,'encoder':encoder,'classifier':classifier,'calibrators':methods,'selected':selected,'threshold':.5,'scenario':s,'model':model}
 with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_cell_') as td:
  td=Path(td);joblib.dump(bundle,td/'predictor.joblib');frozen=digest(td/'predictor.joblib')
  (td/'decision_lock.json').write_text(json.dumps({'method':selected,'threshold':.5,'selection_scope':'validation','predictor_sha256':frozen},indent=2));pd.DataFrame(comparison).to_csv(td/'calibration_selection.csv',index=False)
  (td/'feature_list.json').write_text(json.dumps({'raw_derived_schema':SCHEMA,'encoded':encoder.get_feature_names_out().tolist(),'source_train_encounters':mem.loc[train,'encounter_id'].tolist()},indent=2))
  (td/'model_parameters.json').write_text(json.dumps(classifier.get_params(),indent=2,default=str))
  for n in ['Train','Internal Test']:mem.loc[mem[col]==n,['encounter_id','patient_nbr','target']].to_csv(td/('membership_'+n.replace(' ','_')+'.csv'),index=False)
  metrics_rows=[];reliability=[];fair=[]
  for level,frame in [('internal_test',dev.loc[internal]),('common_test',read_split(seed,'test'))]:
   # Public outer partition is called test by reused splitter; V2 exposes common_test in prediction schema.
   raw=base_predict(frame);record=frame[['encounter_id','patient_nbr','target']].rename(columns={'target':'y_true'}).reset_index(drop=True);record['seed']=seed;record['scenario']=s;record['model']=model;record['evaluation_level']=level;record['y_prob_raw']=raw;record['y_prob_calibrated']=apply(methods[selected],raw);record['y_pred']=(record.y_prob_calibrated>=.5).astype(int);record['calibration_method']=selected;record['is_synthetic']=False;record['synthetic_id']=None
   for method,m in methods.items():
    score=apply(m,raw);record['prob_'+method]=score;metrics_rows.append({'seed':seed,'scenario':s,'model':model,'evaluation_level':level,'calibration_method':method,'selected':method==selected,**evaluation(frame.target,score)})
    bins=np.minimum((score*10).astype(int),9)
    for b in range(10):
     z=bins==b
     if z.any():reliability.append({'level':level,'method':method,'bin':b,'n':int(z.sum()),'mean_risk':float(score[z].mean()),'observed':float(frame.target.to_numpy()[z].mean())})
   record.to_csv(td/f'{level}_predictions.csv',index=False)
   if level=='common_test':
    for attr in ['age','gender','race']:
     for value,g in frame.assign(**{attr:frame[attr].fillna('__UNKNOWN__')}).groupby(attr):
      pos=frame.index.get_indexer(g.index);pred=record.y_prob_calibrated.to_numpy()[pos];ytrue=g.target.to_numpy();npats=g.patient_nbr.nunique();eligible=npats>=100 and ytrue.sum()>=30 and (1-ytrue).sum()>=30
      fair.append({'attribute':attr,'group':value,'patients':npats,'encounters':len(g),'positives':int(ytrue.sum()),'negatives':int((1-ytrue).sum()),'eligible':bool(eligible),'threshold':.5,**safe_rates(ytrue,pred,.5),**cal_stats(ytrue,pred,eligible)})
  pd.DataFrame(metrics_rows).to_csv(td/'metrics.csv',index=False);pd.DataFrame(reliability).to_csv(td/'reliability.csv',index=False);pd.DataFrame(fair).to_csv(td/'fairness.csv',index=False)
  linecols=['synthetic_id','anchor_encounter_id','anchor_patient_nbr','selected_neighbor_encounter_id','selected_neighbor_patient_nbr','candidate_neighbor_encounter_ids','candidate_neighbor_patient_nbrs','anchor_partition','selected_neighbor_partition','candidate_neighbor_partitions','assigned_partition','cross_partition_flag','cross_partition_source_count','cross_partition_unique_patient_count','cross_partition_patient_ids','selected_neighbor_cross_partition','synthetic_patient_nbr','interpolation_step','scenario']
  if lineage.empty:lineage=pd.DataFrame(columns=linecols)
  lineage.to_csv(td/'synthetic_lineage.csv',index=False)
  retained=lineage[lineage.assigned_partition=='Train'];cross=retained[retained.cross_partition_flag==True]
  foreign=set()
  for v in cross.cross_partition_patient_ids:foreign.update(json.loads(v))
  summary={'original_train':len(orig),'source_pool_rows':len(dev) if s in ['A','B'] else len(orig),'synthetic_generated':len(lineage),'synthetic_train':len(retained),'synthetic_internal_anchor_excluded':len(lineage)-len(retained),'cross_source_train_samples':len(cross),'cross_source_train_fraction':len(cross)/len(retained) if len(retained) else 0.,'cross_source_patients':len(foreign),'selected_neighbor_cross_train_samples':int(retained.selected_neighbor_cross_partition.sum()) if len(retained) else 0,'before':y.value_counts().to_dict(),'after':yb.value_counts().to_dict(),'class_weights':{str(k):float(len(yb)/(2*(yb==k).sum())) for k in [0,1]} if s=='C0' else None,'base_fit_seconds':time.monotonic()-start,'warnings':[str(w.message) for w in list(caught)+list(calwarnings)],'original_inner_patient_disjoint':s not in ['A','A_prime'],'synthetic_graph_patient_disjoint':False if s=='B' else None,'common_original_only':True,'internal_original_only':True,'preprocessor_n_fit':prep.n_fit_}
  (td/'fit_audit.json').write_text(json.dumps(summary,indent=2));require(frozen==digest(td/'predictor.joblib'),'Predictor changed during evaluation')
  (td/'manifest.json').write_text(json.dumps({'state':state(),'outputs':{f.name:digest(f) for f in td.iterdir()}},indent=2));publish(td,dest)
 audit_folder(dest)
def run():
 c=cfg();seed=int(os.environ.get('V2_SEED','100'));build_splits(seed);top=ROOT/f'artifacts/{MODE}_seed_{seed}';context=state();cp=top/'source_lock.json'
 if cp.exists():require(json.loads(cp.read_text())==context,'Pilot source changed')
 else:cp.write_text(json.dumps(context,indent=2))
 for s in c['scenarios']:
  for model in c['models']:
   dest=top/s/model
   if dest.exists():audit_folder(dest);continue
   require(psutil.virtual_memory().available>1024**3,'Insufficient RAM')
   with (top/f'{s}_{model}.log').open('w') as log:
    child=subprocess.Popen([sys.executable,str(Path(__file__)),'worker',str(seed),s,model],stdout=log,stderr=log);start=time.monotonic();peak=0
    try:
     while child.poll() is None:
      try:p=psutil.Process(child.pid);peak=max(peak,p.memory_info().rss+sum(x.memory_info().rss for x in p.children(recursive=True)))
      except psutil.NoSuchProcess:break
      require(peak<3*1024**3,'Worker RAM exceeded');require(psutil.virtual_memory().available>1024**3,'Available RAM below1GiB');require(time.monotonic()-start<600,'Worker timeout');time.sleep(.25)
     require(child.wait()==0,f'Pilot cell failed {s}/{model}, see log')
    except BaseException:
     try:
      for x in psutil.Process(child.pid).children(recursive=True):x.kill()
      child.kill();child.wait()
     except psutil.NoSuchProcess:pass
     raise
   audit_folder(dest);print('PASS PILOT CELL',s,model,'peak MiB',round(peak/2**20,1),flush=True)
 print('SEED FITS COMPLETE: independent audit required before next seed',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3],sys.argv[4])
 else:run()
