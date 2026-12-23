"""Calibration mappings and descriptive calibration intercept/slope."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

def logits(p):return logit(np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6))
def fit_all(y,p):
 y=np.asarray(y);z=logits(p)
 if set(y)!={0,1}:raise ValueError('Two classes required')
 lr=LogisticRegression(C=1e6,max_iter=2000,tol=1e-8).fit(z.reshape(-1,1),y)
 if lr.coef_[0,0]<=0:raise ValueError('Nonpositive sigmoid slope')
 intercept=float(brentq(lambda a:np.mean(expit(z+a))-np.mean(y),-50,50))
 return {'none':None,'sigmoid':lr,'isotonic':IsotonicRegression(out_of_bounds='clip').fit(p,y),'intercept_adjustment':intercept}
def apply(m,p):
 if m is None:return np.asarray(p,dtype=float)
 if isinstance(m,float):return expit(logits(p)+m)
 if isinstance(m,LogisticRegression):return m.predict_proba(logits(p).reshape(-1,1))[:,1]
 return m.predict(p)
def cal_stats(y,p,eligible=True):
 y=np.asarray(y)
 if not eligible or len(np.unique(y))!=2:return {'calibration_intercept':np.nan,'calibration_slope':np.nan,'calibration_status':'ineligible_or_one_class'}
 if np.std(logits(p))<1e-8:return {'calibration_intercept':np.nan,'calibration_slope':np.nan,'calibration_status':'constant_predictions'}
 import warnings
 from sklearn.exceptions import ConvergenceWarning
 with warnings.catch_warnings(record=True) as ws:
  warnings.simplefilter('always');lr=LogisticRegression(C=1e6,max_iter=2000,tol=1e-8).fit(logits(p).reshape(-1,1),y)
 if any(issubclass(w.category,ConvergenceWarning) for w in ws):return {'calibration_intercept':np.nan,'calibration_slope':np.nan,'calibration_status':'not_converged'}
 return {'calibration_intercept':float(lr.intercept_[0]),'calibration_slope':float(lr.coef_[0,0]),'calibration_status':'descriptive_logistic_on_evaluation_labels_not_predictor_fit'}
