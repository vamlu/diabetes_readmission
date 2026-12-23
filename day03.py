"""Day 3 fixed-protocol LR baselines, grouped CV, train-only OOF predictions."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
import argparse,gc,json,time,tempfile,warnings,hashlib
from pathlib import Path
import joblib,numpy as np,pandas as pd,psutil
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,brier_score_loss,log_loss,confusion_matrix)
from day01 import ROOT,digest,require,assert_disjoint
from day02 import verify as verify_day02,resources,matrix_check
from preprocessing import build_preprocessor,FORBIDDEN

PROTOCOL={'seed':42,'models':['prior','lr_none','lr_balanced'],'C':1.0,'solver':'lbfgs','max_iter':1000,'tol':1e-5,'threshold':.5,'primary_metric':'average_precision','precision_target':.20,'folds':5,'max_fit_seconds':300,'max_process_rss_gib':3,'parallel_fits':1}

def metrics(y,p,threshold=.5):
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    require(len(y)==len(p) and len(y)>0,'Prediction length mismatch')
    require(set(np.unique(y))=={0,1},'Metrics require both classes')
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probability')
    z=(p>=threshold).astype(int);tn,fp,fn,tp=confusion_matrix(y,z,labels=[0,1]).ravel()
    return dict(average_precision=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),precision=float(precision_score(y,z,zero_division=0)),recall=float(recall_score(y,z,zero_division=0)),f1=float(f1_score(y,z,zero_division=0)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),prevalence=float(y.mean()),threshold=threshold)

def inputs():return {n:digest(ROOT/n) for n in ['day03.py','preprocessing.py','artifacts/day01/manifest.json','artifacts/day02/manifest.json']}
def publish(temp,dest):
    for i in range(20):
        try:temp.rename(dest);return
        except PermissionError:
            if i==19:raise
            time.sleep(.25)
def verify():
    verify_day02();d=ROOT/'artifacts/day03';m=json.loads((d/'manifest.json').read_text())
    require(inputs()==m['inputs'] and PROTOCOL==m['protocol'],'Day 3 protocol/code changed')
    for n,h in m['outputs'].items():require(digest(d/n)==h,f'Modified artifact: {n}')
    oof=pd.read_csv(d/'oof_predictions.csv',dtype={'encounter_id':'string','patient_nbr':'string'})
    for name,g in oof.groupby('model'):
        require(g.encounter_id.is_unique and len(g)==m['train_rows'],'OOF coverage error')
        require(g.groupby('patient_nbr').fold.nunique().max()==1,'Patient crosses OOF folds')
        metrics(g.target,g.probability)
    print('PASS DAY 3: grouped CV, complete OOF, converged LR, immutable artifacts; no holdout evaluation.')
def plots(temp,oof):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve,roc_curve
    from sklearn.calibration import calibration_curve
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for name,g in oof.groupby('model'):
        prec,rec,_=precision_recall_curve(g.target,g.probability);axes[0].plot(rec,prec,label=name)
        fpr,tpr,_=roc_curve(g.target,g.probability);axes[1].plot(fpr,tpr,label=name)
        obs,pred=calibration_curve(g.target,g.probability,n_bins=10,strategy='quantile');axes[2].plot(pred,obs,'o-',label=name)
    axes[0].set(xlabel='Recall',ylabel='Precision',title='Training OOF PR')
    axes[1].set(xlabel='False positive rate',ylabel='True positive rate',title='Training OOF ROC')
    axes[2].plot([0,1],[0,1],'k--');axes[2].set(xlabel='Mean predicted probability',ylabel='Observed fraction',title='Training OOF reliability')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(temp/'oof_curves.png',dpi=160);plt.close(fig)
def run():
    verify_day02();dest=ROOT/'artifacts/day03'
    if dest.exists():return verify()
    resources()
    train=pd.read_csv(ROOT/'artifacts/day01/train.csv',keep_default_na=False,na_values=[''],dtype={'patient_nbr':'string','encounter_id':'string','payer_code':'string'},low_memory=False)
    folds=pd.read_csv(ROOT/'artifacts/day01/train_cv_folds.csv',dtype={'encounter_id':'string'})
    train=train.merge(folds,on='encounter_id',how='left',validate='one_to_one')
    require(train.validation_fold.notna().all(),'Missing fold assignment')
    X=train.drop(columns=list(FORBIDDEN)+['validation_fold']);rows=[];predictions=[]
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_day03_') as td:
        temp=Path(td);(temp/'models').mkdir()
        for fold in range(PROTOCOL['folds']):
            a=train.validation_fold.ne(fold);b=~a
            assert_disjoint({'fit':train.loc[a],'validation':train.loc[b]})
            y=train.loc[a,'target'];truth=train.loc[b,'target']
            ids_hash=hashlib.sha256('\n'.join(train.loc[a,'encounter_id']).encode()).hexdigest()
            for name in PROTOCOL['models']:
                resources();started=time.perf_counter();caught=[];niter=0
                if name=='prior':prob=np.full(b.sum(),y.mean());size={}
                else:
                    pipeline=Pipeline([('preprocess',build_preprocessor(scale=True)),('model',LogisticRegression(C=PROTOCOL['C'],solver=PROTOCOL['solver'],max_iter=PROTOCOL['max_iter'],tol=PROTOCOL['tol'],class_weight='balanced' if name=='lr_balanced' else None,random_state=42))])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always');pipeline.fit(X.loc[a],y)
                    require(not any(issubclass(w.category,ConvergenceWarning) for w in caught),'LR failed convergence; no PASS checkpoint will be saved')
                    niter=int(pipeline.named_steps['model'].n_iter_.max())
                    transformed=pipeline.named_steps['preprocess'].transform(X.loc[b]);size=matrix_check(transformed)
                    prob=pipeline.predict_proba(X.loc[b])[:,1]
                    joblib.dump(pipeline,temp/f'models/{name}_fold{fold}.joblib');del transformed,pipeline
                elapsed=time.perf_counter()-started
                require(elapsed<PROTOCOL['max_fit_seconds'],'Per-fit time budget exceeded')
                r=dict(model=name,fold=fold,fit_rows=int(a.sum()),validation_rows=int(b.sum()),fit_positives=int(y.sum()),fit_encounter_sha256=ids_hash,seconds=round(elapsed,3),iterations=niter,rss_mb=resources()['rss_mb'],warnings='; '.join(str(w.message) for w in caught),**metrics(truth,prob))
                rows.append(r)
                g=train.loc[b,['encounter_id','patient_nbr','target']].copy();g['fold']=fold;g['model']=name;g['probability']=prob;predictions.append(g)
                print(f'{name} fold={fold}: AP={r["average_precision"]:.4f}, ROC={r["roc_auc"]:.4f}, seconds={elapsed:.1f}',flush=True)
                del prob;gc.collect()
        result=pd.DataFrame(rows);oof=pd.concat(predictions,ignore_index=True)
        result.to_csv(temp/'cv_metrics.csv',index=False);oof.to_csv(temp/'oof_predictions.csv',index=False)
        scores=['average_precision','roc_auc','brier','log_loss','precision','recall','f1']
        summary=result.groupby('model')[scores].agg(['mean','std']);summary.columns=['_'.join(c) for c in summary.columns];summary.to_csv(temp/'cv_summary.csv')
        pd.DataFrame([dict(model=n,**metrics(g.target,g.probability)) for n,g in oof.groupby('model')]).to_csv(temp/'pooled_oof_metrics.csv',index=False)
        plots(temp,oof)
        (temp/'protocol.json').write_text(json.dumps(PROTOCOL,indent=2))
        manifest={'inputs':inputs(),'protocol':PROTOCOL,'train_rows':len(train),'status':'PASS_DAY_3_CV_ONLY','test_evaluated':False,'calibration_fit':False,'threshold_tuned':False,'outputs':{str(p.relative_to(temp)).replace('\\','/'):digest(p) for p in temp.rglob('*') if p.is_file()}}
        (temp/'manifest.json').write_text(json.dumps(manifest,indent=2));publish(temp,dest)
    verify()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','audit']);a=p.parse_args();run() if a.action=='run' else verify()
