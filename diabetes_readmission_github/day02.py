"""Day 2 sequential train-only probes. Holdout feature values never loaded."""
import os
for name in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[name]='2'
import argparse,json,tempfile,gc,sys,time
from pathlib import Path
import joblib,numpy as np,pandas as pd,psutil
from scipy import sparse
from sklearn.base import clone
from day01 import ROOT,digest,audit,require
from preprocessing import build_preprocessor,FORBIDDEN

def resources():
    vm=psutil.virtual_memory();rss=psutil.Process().memory_info().rss
    require(vm.available>1.0*1024**3,'Stop: less than 1 GiB available RAM')
    require(rss<3*1024**3,'Stop: process exceeds 3 GiB RSS')
    return {'rss_mb':round(rss/2**20,1),'available_mb':round(vm.available/2**20,1)}
def matrix_check(x):
    require(sparse.issparse(x),'Expected sparse matrix; dense allocation prohibited')
    require(np.isfinite(x.data).all(),'Nonfinite transformed features')
    size=x.data.nbytes+x.indices.nbytes+x.indptr.nbytes
    require(size<256*1024**2,'Sparse matrix exceeds 256 MiB budget')
    return {'rows':x.shape[0],'columns':x.shape[1],'sparse_mb':round(size/2**20,3),'density':round(x.nnz/(x.shape[0]*x.shape[1]),5)}
def inputs():
    return {n:digest(ROOT/n) for n in ['day02.py','preprocessing.py','config.json','artifacts/day01/manifest.json']}
def verify():
    audit();d=ROOT/'artifacts/day02';m=json.loads((d/'manifest.json').read_text())
    require(inputs()==m['inputs'],'Day 2 inputs/code changed; invalidate checkpoint')
    for n,h in m['outputs'].items():require(digest(d/n)==h,f'Day 2 output modified: {n}')
    print('PASS DAY 2: checkpoint verified; final test not transformed or evaluated.')
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','audit']);a=p.parse_args()
    if a.action=='audit':return verify()
    audit();dest=ROOT/'artifacts/day02'
    if dest.exists():return verify()
    resources();config=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    train=pd.read_csv(ROOT/'artifacts/day01/train.csv',keep_default_na=False,na_values=[''],dtype={'patient_nbr':'string','encounter_id':'string','payer_code':'string'},low_memory=False)
    folds=pd.read_csv(ROOT/'artifacts/day01/train_cv_folds.csv',dtype={'encounter_id':'string'})
    train=train.merge(folds,on='encounter_id',validate='one_to_one',how='left');require(train.validation_fold.notna().all(),'Missing fold')
    X=train.drop(columns=list(FORBIDDEN)+['validation_fold']);reports=[]
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_day02_') as tmp:
        tmp=Path(tmp)
        for fold in sorted(train.validation_fold.unique()):
            resources();fit=train.validation_fold.ne(fold);val=~fit
            require(not set(train.loc[fit,'patient_nbr'])&set(train.loc[val,'patient_nbr']),'CV overlap')
            # Preprocessing differs only in scaling; both verified separately.
            for kind in ['linear','tree']:
                start=time.perf_counter();prep=build_preprocessor(scale=kind=='linear')
                a=prep.fit_transform(X.loc[fit]);b=prep.transform(X.loc[val]);am=matrix_check(a);bm=matrix_check(b)
                names=prep.get_feature_names_out().tolist()
                require(not any(any(n.split('__')[-1]==bad for bad in FORBIDDEN) for n in names),'Forbidden feature')
                # Stress unseen categories without fitting on them.
                probe=X.loc[val].iloc[:3].copy();probe['race']='UNSEEN_CATEGORY_DAY02';c=prep.transform(probe);matrix_check(c)
                require(c.shape[1]==a.shape[1] and b.shape[1]==a.shape[1],'Shape drift')
                reports.append({'fold':int(fold),'kind':kind,'fit':am,'validation':bm,'seconds':round(time.perf_counter()-start,2),'memory':resources(),'dropped':prep.named_steps['features'].dropped_,'fit_encounter_sha256':__import__('hashlib').sha256('\n'.join(train.loc[fit,'encounter_id']).encode()).hexdigest()})
                del prep,a,b,c;gc.collect()
        # Full-training fitted artifacts are for future final fitting only, NOT CV.
        for kind in ['linear','tree']:
            resources();prep=build_preprocessor(scale=kind=='linear');a=prep.fit_transform(X);matrix_check(a)
            joblib.dump(prep,tmp/f'{kind}_train_only.joblib')
            (tmp/f'{kind}_feature_names.json').write_text(json.dumps(prep.get_feature_names_out().tolist(),indent=2))
            del prep,a;gc.collect()
        (tmp/'cv_probe.json').write_text(json.dumps(reports,indent=2))
        (tmp/'summary.json').write_text(json.dumps({'status':'PASS_DAY_2','training_rows':len(train),'folds':5,'preprocessor_types':['linear','tree'],'model_training':False,'test_feature_values_loaded':False,'holdout_transformed':False,'fold_fit_count':len(reports),'memory_after':resources()},indent=2))
        manifest={'inputs':inputs(),'python':sys.version,'outputs':{f.name:digest(f) for f in tmp.iterdir()}}
        (tmp/'manifest.json').write_text(json.dumps(manifest,indent=2))
        for attempt in range(20):
            try:
                tmp.rename(dest);break
            except PermissionError:
                if attempt==19:raise
                time.sleep(.25)
    print(json.dumps(reports,indent=2));verify()
if __name__=='__main__':main()

