"""Day 1 only: fixed cohort, patient-disjoint partitions, training-only CV.
No preprocessing fit, resampling, model training, or test performance evaluation.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
import argparse, hashlib, json, platform, sys, tempfile
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

ROOT=Path(__file__).resolve().parent
IDS=['patient_nbr','encounter_id']
def require(condition,message):
    if not condition: raise ValueError(message)
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def load_raw(path,config):
    require(path.stat().st_size <= config['max_input_mb']*1024**2,'Input exceeds configured size limit')
    # keep_default_na=False is essential: None means test not performed.
    df=pd.read_csv(path,keep_default_na=False,na_values=['?',''],dtype={c:'string' for c in IDS})
    require(set(IDS+['readmitted','discharge_disposition_id']).issubset(df),'Missing required columns')
    require(not df[IDS].isna().any().any(),'Missing patient/encounter identifier')
    require(df.encounter_id.is_unique,'Duplicate encounter IDs: stop, do not silently deduplicate')
    require(df.readmitted.isin(['<30','>30','NO']).all(),'Unknown/missing label')
    require(not df.discharge_disposition_id.isna().any(),'Missing discharge code requires review')
    return df

def cohort(raw,config):
    disposition=pd.to_numeric(raw.discharge_disposition_id,errors='raise')
    df=raw.loc[~disposition.isin(config['exclude_discharge_codes'])].copy()
    df['target']=df.readmitted.eq(config['target_positive']).astype('int8')
    return df.reset_index(drop=True)

def assert_disjoint(parts):
    for (a,x),(b,y) in combinations(parts.items(),2):
        for col in IDS:
            require(not set(x[col]) & set(y[col]),f'{col} overlap: {a}/{b}')

def partition(df,seed):
    # Fixed seeds; do not reroll after inspecting outcomes.
    def split(frame,fraction,s):
        i,j=next(GroupShuffleSplit(n_splits=1,test_size=fraction,random_state=s).split(frame,groups=frame.patient_nbr))
        return frame.iloc[i].copy(),frame.iloc[j].copy()
    dev,test=split(df,.2,seed)
    dev,validation=split(dev,.125,seed+1)
    train,calibration=split(dev,1/7,seed+2)
    parts=dict(train=train,calibration=calibration,validation=validation,test=test)
    assert_disjoint(parts)
    require(sum(map(len,parts.values()))==len(df),'Partition loses rows')
    for name,p in parts.items():require(p.target.nunique()==2,f'Only one class in {name}')
    return parts

def cv_manifest(train,n,seed):
    rows=[]; coverage=np.zeros(len(train),dtype=int)
    for fold,(a,b) in enumerate(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(train,train.target,train.patient_nbr)):
        assert_disjoint({'fit':train.iloc[a],'validation':train.iloc[b]})
        require(train.iloc[a].target.nunique()==2 and train.iloc[b].target.nunique()==2,'Single class CV fold')
        coverage[b]+=1
        rows.extend({'encounter_id':eid,'validation_fold':fold} for eid in train.iloc[b].encounter_id)
    require(np.all(coverage==1),'CV validation coverage incorrect')
    return pd.DataFrame(rows)

def snapshot(config):
    return {'config_sha256':hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest(),
            'raw_sha256':digest(ROOT/'data/raw/diabetic_data.csv'),
            'mapping_sha256':digest(ROOT/'data/raw/IDS_mapping.csv'),
            'code_sha256':digest(Path(__file__))}

def audit():
    dest=ROOT/'artifacts/day01'; m=json.loads((dest/'manifest.json').read_text())
    config=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    require(snapshot(config)==m['inputs'],'Input/config/code changed: invalidate checkpoint')
    for rel,h in m['outputs'].items():require(digest(dest/rel)==h,f'Artifact modified: {rel}')
    parts={n:pd.read_csv(dest/f'{n}.csv',keep_default_na=False,na_values=[''],dtype={c:'string' for c in IDS}) for n in ['train','calibration','validation','test']}
    assert_disjoint(parts)
    train=parts['train']; folds=pd.read_csv(dest/'train_cv_folds.csv',dtype={'encounter_id':'string'})
    require(set(folds.encounter_id)==set(train.encounter_id),'Fold manifest mismatch')
    merged=train.merge(folds,on='encounter_id',validate='one_to_one')
    require(merged.groupby('patient_nbr').validation_fold.nunique().max()==1,'Patient crosses CV folds')
    print('PASS: immutable inputs/outputs; zero patient/encounter overlap; CV groups intact.')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['run','audit']);args=parser.parse_args()
    if args.action=='audit':return audit()
    config=json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))
    try:
        import psutil
        require(psutil.virtual_memory().available>=config['min_available_ram_gb']*1024**3,'Insufficient available RAM')
    except ImportError:pass
    dest=ROOT/'artifacts/day01';dest.parent.mkdir(exist_ok=True)
    if dest.exists():return audit() # Never overwrite locked split.
    raw=load_raw(ROOT/'data/raw/diabetic_data.csv',config);df=cohort(raw,config);parts=partition(df,config['seed'])
    report={'raw_rows':len(raw),'raw_patients':raw.patient_nbr.nunique(),'raw_columns':len(raw.columns),
            'excluded_rows':len(raw)-len(df),'cohort_rows':len(df),'cohort_patients':df.patient_nbr.nunique(),
            'excluded_codes':config['exclude_discharge_codes'],'patient_overlap_all_pairs':0,'encounter_overlap_all_pairs':0,
            'prediction_time':config['prediction_time'],'test_used_for_model_selection':False,
            'partitions':{n:{'rows':len(p),'patients':p.patient_nbr.nunique(),'positives':int(p.target.sum()),'prevalence':float(p.target.mean())} for n,p in parts.items()}}
    # Atomic publish: failure never leaves a successful-looking partial day.
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='staging_') as tmp:
        temp=Path(tmp)
        for n,p in parts.items():p.to_csv(temp/f'{n}.csv',index=False)
        cv_manifest(parts['train'],config['n_cv_folds'],config['seed']).to_csv(temp/'train_cv_folds.csv',index=False)
        pd.DataFrame([dict(partition=n,**v) for n,v in report['partitions'].items()]).to_csv(temp/'split_summary.csv',index=False)
        pd.DataFrame({'column':raw.columns,'missing_raw':raw.isna().sum().values}).to_csv(temp/'missing_inventory.csv',index=False)
        (temp/'audit.json').write_text(json.dumps(report,indent=2))
        manifest={'status':'PASS_DAY_1_ONLY','inputs':snapshot(config),'versions':{'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform()},'outputs':{p.name:digest(p) for p in temp.iterdir()}}
        (temp/'manifest.json').write_text(json.dumps(manifest,indent=2))
        temp.rename(dest)
    print(json.dumps(report,indent=2));audit()
if __name__=='__main__':main()
