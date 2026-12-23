"""Probability mappings fitted exclusively on calibration data."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from day01 import require

def logit(p):
 p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6);return np.log(p/(1-p)).reshape(-1,1)
def fit_mappings(y,p):
 require(set(np.unique(y))=={0,1},'Calibration requires both classes')
 sigmoid=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000,tol=1e-8).fit(logit(p),y)
 # Increasing mapping required for interpretable monotone risk calibration.
 require(sigmoid.coef_[0,0]>0,'Sigmoid reverses risk ordering: stop for review')
 return {'none':None,'sigmoid':sigmoid,'isotonic':IsotonicRegression(out_of_bounds='clip').fit(p,y)}
def apply_mapping(mapping,p):
 if mapping is None:return np.asarray(p,dtype=float)
 if isinstance(mapping,LogisticRegression):return mapping.predict_proba(logit(p))[:,1]
 return mapping.predict(p)
def threshold_table(y,p):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=float)
 require(len(p)==len(y) and len(p)>0,'Invalid threshold input')
 require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid probabilities')
 order=np.argsort(-p,kind='stable');s=p[order];v=y[order];ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
 tp=np.cumsum(v)[ends];n=ends+1;fp=n-tp;fn=y.sum()-tp;tn=len(y)-y.sum()-fp
 # Include predict-none above max; predict rule always p >= threshold.
 import pandas as pd
 return pd.DataFrame({'threshold':np.r_[np.nextafter(s[0],np.inf),s[ends]],'tp':np.r_[0,tp],'fp':np.r_[0,fp],'fn':np.r_[y.sum(),fn],'tn':np.r_[len(y)-y.sum(),tn]})
def choose_threshold(y,p,fn_cost=5,fp_cost=1):
 t=threshold_table(y,p);t['cost']=(t.fn*fn_cost+t.fp*fp_cost)/len(y)
 r=t.sort_values(['cost','threshold'],ascending=[True,False]).iloc[0]
 return {'threshold':float(r.threshold),'fn_cost':fn_cost,'fp_cost':fp_cost,'validation_cost':float(r.cost)}
