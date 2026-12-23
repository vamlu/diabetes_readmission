"""Frozen test evaluation and patient-cluster inference; never fit an estimator."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import json,gc,argparse,time,tempfile
from pathlib import Path
import numpy as np,pandas as pd,joblib
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss
from day01 import ROOT,digest,require,assert_disjoint
from day02 import resources
from day03 import metrics,publish
from calibration_tools import apply_mapping
from preprocessing import FORBIDDEN
PROTO=ROOT/'final_test_protocol.json'
def safe_rates(y,p,threshold,weight=None):
 y=np.asarray(y);p=np.asarray(p);w=np.ones(len(y)) if weight is None else np.asarray(weight);z=p>=threshold
 pos=(w*y).sum();neg=(w*(1-y)).sum();total=w.sum()
 return {'recall':float((w*y*z).sum()/pos) if pos else np.nan,'fpr':float((w*(1-y)*z).sum()/neg) if neg else np.nan,'brier':float((w*(p-y)**2).sum()/total) if total else np.nan}
def summarize(draws):
 a=np.asarray(draws,dtype=float);a=a[np.isfinite(a)]
 return {'lo':float(np.quantile(a,.025)) if len(a) else None,'hi':float(np.quantile(a,.975)) if len(a) else None,'valid_replicates':len(a)}
def inputs(protocol):
 paths=['final_test.py','final_test_protocol.json','calibration_tools.py','preprocessing.py','resampling.py','artifacts/day01/manifest.json','artifacts/pdf_v2_splits/manifest.json']+[f'artifacts/matrix_calibration_{s}_{m}/manifest.json' for s,m in protocol['cells']]
 return {n:digest(ROOT/n) for n in paths}
def load(s,n):
 return pd.read_csv(ROOT/(f'artifacts/pdf_v2_splits/encounter_{n}.csv' if s=='Aprime' else f'artifacts/day01/{n}.csv'),keep_default_na=False,na_values=[''],dtype={'patient_nbr':'string','encounter_id':'string','payer_code':'string'},low_memory=False)
def check_cell(s,m):
 d=ROOT/f'artifacts/matrix_calibration_{s}_{m}';manifest=json.loads((d/'manifest.json').read_text())
 for rel,h in manifest['inputs'].items():require(digest(ROOT/rel)==h,f'Upstream changed: {rel}')
 for rel,h in manifest['outputs'].items():require(digest(d/rel)==h,f'Cell changed: {rel}')
 return d

def audit():
 d=ROOT/'artifacts/final_test_seed42';p=json.loads(PROTO.read_text(encoding='utf-8-sig'));manifest=json.loads((d/'manifest.json').read_text())
 require(inputs(p)==manifest['inputs'],'Final evaluation code/protocol changed: do not rerun evaluation to retune')
 for rel,h in manifest['outputs'].items():require(digest(d/rel)==h,f'Output changed: {rel}')
 require(len(pd.read_csv(d/'test_metrics.csv'))==12,'Incomplete calibrated/raw metrics')
 print('PASS FINAL TEST seed42: six frozen predictors, fixed thresholds, clustered uncertainty, immutable predictions.')
def run():
 p=json.loads(PROTO.read_text(encoding='utf-8-sig'));dest=ROOT/'artifacts/final_test_seed42'
 if dest.exists():return audit()
 resources()
 # Verify every cell and all split constraints before loading test feature values.
 for s,m in p['cells']:check_cell(s,m)
 from day08 import verify
 verify()
 from pdf_v2_splits import run as verify_splits
 verify_splits()
 metrics_rows=[];groups=[];ci_rows=[];pair_rows=[];preds=[];curves=[]
 with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_final_seed42_') as td:
  td=Path(td)
  for s,m in p['cells']:
   resources();d=check_cell(s,m);t=load(s,'test');parts={n:load(s,n) for n in ['train','calibration','validation']}
   for n,x in parts.items():
    require(not set(x.encounter_id)&set(t.encounter_id),'Test encounter overlap')
    if s!='Aprime':require(not set(x.patient_nbr)&set(t.patient_nbr),'Test patient overlap')
   bundle=joblib.load(d/'locked_predictor.joblib');lock=json.loads((d/'decision_lock.json').read_text());th=float(lock['primary_operating_point']['threshold'])
   raw=bundle['base_model'].predict_proba(t.drop(columns=list(FORBIDDEN)))[:,1];prob=apply_mapping(bundle['mapping'],raw)
   require(np.isfinite(prob).all(),'Invalid test predictions')
   for label,score,threshold in [('raw_at_05',raw,.5),('locked_calibration_threshold',prob,th)]:
    mm=metrics(t.target,score,threshold);mm.update(safe_rates(t.target,score,threshold));mm['cost']=(5*mm['fn']+mm['fp'])/len(t)
    metrics_rows.append(dict(scenario=s,model=m,output=label,patients=t.patient_nbr.nunique(),rows=len(t),**mm))
   g=t[['encounter_id','patient_nbr','target','age','gender','race']].copy();g['raw_probability']=raw;g['probability']=prob;g['prediction']=(prob>=th).astype(int);g['threshold']=th;g['scenario']=s;g['model']=m
   g.to_csv(td/f'{s}_{m}_test_predictions.csv',index=False);preds.append(g)
   # Fixed-width reliability bins show both uncalibrated/calibrated probability quality.
   for label,score in [('raw',raw),('calibrated',prob)]:
    bins=np.minimum((score*10).astype(int),9)
    for b in range(10):
     mask=bins==b
     if mask.any():curves.append(dict(scenario=s,model=m,output=label,bin=b,n=int(mask.sum()),mean_prediction=float(score[mask].mean()),observed=float(t.target.to_numpy()[mask].mean())))
   labels={c:g[c].fillna('__UNKNOWN__').astype(str).to_numpy() for c in p['fairness_columns']};subgroups=[]
   for c,lab in labels.items():
    for value in sorted(set(lab)):
     mask=lab==value;y=g.target.to_numpy()[mask];npats=g.loc[mask,'patient_nbr'].nunique();npositive=int(y.sum());nnegative=len(y)-npositive
     row={'scenario':s,'model':m,'attribute':c,'group':value,'encounters':int(mask.sum()),'patients':npats,'positives':npositive,'negatives':nnegative,'small_group':bool(npats<100 or npositive<30 or nnegative<30),**safe_rates(y,prob[mask],th)}
     # Numeric calibration summary; retain reliability data by subgroup too.
     row['mean_risk']=float(prob[mask].mean());row['observed_rate']=float(y.mean());row['calibration_gap']=row['mean_risk']-row['observed_rate'];groups.append(row);subgroups.append((c,value,mask))
     bins=np.minimum((prob[mask]*10).astype(int),9)
     for b in range(10):
      z=bins==b
      if z.any():curves.append(dict(scenario=s,model=m,output=f'{c}={value}',bin=b,n=int(z.sum()),mean_prediction=float(prob[mask][z].mean()),observed=float(y[z].mean())))
   unique,codes=np.unique(g.patient_nbr.to_numpy(),return_inverse=True);rng=np.random.default_rng(p['bootstrap_seed']);draws={k:[] for k in ['average_precision','roc_auc','brier','recall','fpr']};subdraw={(c,v,k):[] for c,v,_ in subgroups for k in ['recall','fpr','brier']}
   y=g.target.to_numpy();negative=1-y
   for i in range(p['bootstrap_replicates']):
    count=np.bincount(rng.integers(0,len(unique),size=len(unique)),minlength=len(unique));w=count[codes]
    rr=safe_rates(y,prob,th,w)
    for k in ['brier','recall','fpr']:draws[k].append(rr[k])
    if (w*y).sum() and (w*negative).sum():
     draws['average_precision'].append(average_precision_score(y,prob,sample_weight=w));draws['roc_auc'].append(roc_auc_score(y,prob,sample_weight=w))
    for c,v,mask in subgroups:
     r=safe_rates(y[mask],prob[mask],th,w[mask])
     for k in r:subdraw[c,v,k].append(r[k])
   for k,v in draws.items():ci_rows.append(dict(scenario=s,model=m,attribute='overall',group='all',metric=k,**summarize(v)))
   for (c,v,k),values in subdraw.items():ci_rows.append(dict(scenario=s,model=m,attribute=c,group=v,metric=k,**summarize(values)))
   print(f'FINAL {s}/{m}: predictions frozen, 500 patient bootstrap draws complete',flush=True)
   del bundle,parts;gc.collect()
  # Paired C vs C0 on identical test patients; shared resampling multiplicities.
  for model in ['lr','lgbm']:
   a=next(x for x in preds if x.scenario.iloc[0]=='C' and x.model.iloc[0]==model);b=next(x for x in preds if x.scenario.iloc[0]=='C0' and x.model.iloc[0]==model)
   require(a.encounter_id.tolist()==b.encounter_id.tolist(),'Paired test rows differ');u,codes=np.unique(a.patient_nbr,return_inverse=True);rng=np.random.default_rng(p['bootstrap_seed']);draw={k:[] for k in ['average_precision','roc_auc','brier']}
   y=a.target.to_numpy()
   for i in range(p['bootstrap_replicates']):
    w=np.bincount(rng.integers(len(u),size=len(u)),minlength=len(u))[codes]
    if not ((w*y).sum() and (w*(1-y)).sum()):continue
    for k,fn in [('average_precision',average_precision_score),('roc_auc',roc_auc_score),('brier',brier_score_loss)]:draw[k].append(fn(y,a.probability,sample_weight=w)-fn(y,b.probability,sample_weight=w))
   for k,v in draw.items():pair_rows.append(dict(model=model,contrast='C minus C0',metric=k,**summarize(v)))
  pd.DataFrame(metrics_rows).to_csv(td/'test_metrics.csv',index=False);pd.DataFrame(groups).to_csv(td/'fairness_groups.csv',index=False);pd.DataFrame(ci_rows).to_csv(td/'patient_cluster_confidence_intervals.csv',index=False);pd.DataFrame(pair_rows).to_csv(td/'paired_C_vs_C0_intervals.csv',index=False);pd.DataFrame(curves).to_csv(td/'reliability_bins.csv',index=False)
  (td/'limitations.json').write_text(json.dumps({'seed':42,'repeated_100_to_109_done':False,'bootstrap_replicates':500,'subgroup_ci':'pointwise exploratory, no multiplicity adjustment','fairness':'performance disparities not proof of unfair treatment','comparison_Aprime_vs_patient':'different test populations; descriptive only','no_refit_or_threshold_changes':True},indent=2))
  (td/'manifest.json').write_text(json.dumps({'status':'PASS_FINAL_TEST_SEED42','inputs':inputs(p),'outputs':{f.name:digest(f) for f in td.iterdir()}},indent=2));publish(td,dest)
 audit()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['run','audit']);a=p.parse_args();run() if a.action=='run' else audit()
