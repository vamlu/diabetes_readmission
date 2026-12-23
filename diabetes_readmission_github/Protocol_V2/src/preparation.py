"""Protocol V2 fixed feature schema and train-only mixed preparation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.preprocessing import StandardScaler
from preprocessing import NUMERIC,CATEGORICAL,DIAG,icd_group
EXCLUDED=['weight','payer_code','examide','citoglipton','encounter_id','patient_nbr','readmitted','target']
CATS=[c for c in CATEGORICAL if c not in EXCLUDED]+[c+'_group' for c in DIAG]
SCHEMA=NUMERIC+CATS
class FixedPreparation(BaseEstimator,TransformerMixin):
 def derive(self,X):
  required=NUMERIC+[c for c in CATS if not c.endswith('_group')]+DIAG
  if not set(required)<=set(X.columns):raise ValueError('Missing source features')
  out=pd.DataFrame(index=X.index)
  for c in NUMERIC:
   out[c]=pd.to_numeric(X[c],errors='raise').astype(float)
   if np.isinf(out[c]).any():raise ValueError('Infinite value')
  for c in CATS:
   out[c]=X[c[:-6]].map(icd_group) if c.endswith('_group') else X[c].map(lambda v:np.nan if pd.isna(v) else str(v))
  return out[SCHEMA]
 def fit(self,X,y=None):
  d=self.derive(X);self.n_fit_=len(d);self.medians_=d[NUMERIC].median().fillna(0.)
  self.scaler_=StandardScaler().fit(d[NUMERIC].fillna(self.medians_));self.retained_={};self.levels_={}
  for c in CATS:
   v=d[c].fillna('__MISSING__');n=v.value_counts();self.retained_[c]=sorted(n[n>=.01*len(v)].nlargest(31).index.tolist());self.levels_[c]=self.retained_[c]+['__RARE__']
  return self
 def transform(self,X):
  d=self.derive(X);out=pd.DataFrame(self.scaler_.transform(d[NUMERIC].fillna(self.medians_)),columns=NUMERIC,index=d.index)
  for c in CATS:
   v=d[c].fillna('__MISSING__');out[c]=pd.Categorical(v.where(v.isin(self.retained_[c]),'__RARE__'),categories=self.levels_[c])
  return out[SCHEMA]
