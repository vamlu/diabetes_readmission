"""Fold-local preprocessing. No label, ID, future history or cross-encounter joins."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

NUMERIC=['time_in_hospital','num_lab_procedures','num_procedures','num_medications','number_outpatient','number_emergency','number_inpatient','number_diagnoses']
MEDICATIONS=['metformin','repaglinide','nateglinide','chlorpropamide','glimepiride','acetohexamide','glipizide','glyburide','tolbutamide','pioglitazone','rosiglitazone','acarbose','miglitol','troglitazone','tolazamide','examide','citoglipton','insulin','glyburide-metformin','glipizide-metformin','glimepiride-pioglitazone','metformin-rosiglitazone','metformin-pioglitazone']
CATEGORICAL=['race','gender','age','admission_type_id','discharge_disposition_id','admission_source_id','medical_specialty','max_glu_serum','A1Cresult',*MEDICATIONS,'change','diabetesMed']
DIAG=['diag_1','diag_2','diag_3']
FORBIDDEN={'patient_nbr','encounter_id','readmitted','target'}
# weight and payer_code excluded a priori, not selected using test missingness.

def icd_group(value):
    if pd.isna(value):return np.nan
    code=str(value).strip().upper()
    if code.startswith('V'):return 'supplementary_V'
    if code.startswith('E'):return 'external_E'
    try:n=float(code)
    except ValueError:return 'unmapped'
    if int(n)==250:return 'diabetes'
    if 390<=n<460 or int(n)==785:return 'circulatory'
    if 460<=n<520 or int(n)==786:return 'respiratory'
    if 520<=n<580 or int(n)==787:return 'digestive'
    if 580<=n<630 or int(n)==788:return 'genitourinary'
    for lo,hi,label in [(1,140,'infectious'),(140,240,'neoplasm'),(240,280,'endocrine'),(280,290,'blood'),(290,320,'mental'),(320,390,'nervous_sense'),(630,680,'pregnancy'),(680,710,'skin'),(710,740,'musculoskeletal'),(740,760,'congenital'),(760,780,'perinatal'),(780,800,'symptom'),(800,1000,'injury')]:
        if lo<=n<hi:return label
    return 'unmapped'

class FeaturePolicy(BaseEstimator,TransformerMixin):
    """Deterministic allowlist, then train-only missing/constant selection.
    Thresholds fixed before fitting; fit must occur inside every CV fold.
    """
    def __init__(self,missing_threshold=.95):self.missing_threshold=missing_threshold
    def _derive(self,X):
        if not isinstance(X,pd.DataFrame):raise TypeError('Expected named raw DataFrame')
        expected=NUMERIC+CATEGORICAL+DIAG
        if not set(expected).issubset(X.columns):raise ValueError('Missing required feature columns')
        out=X[NUMERIC+CATEGORICAL].copy()
        for col in NUMERIC:
            out[col]=pd.to_numeric(out[col],errors='raise').astype(float)
            if np.isinf(out[col].to_numpy()).any():raise ValueError('Infinite numeric input')
        for col in CATEGORICAL:
            # IDs representing category codes are NEVER treated as continuous.
            out[col]=out[col].map(lambda v:np.nan if pd.isna(v) else str(v))
        for col in DIAG:out[col+'_group']=X[col].map(icd_group)
        return out
    def fit(self,X,y=None):
        d=self._derive(X)
        self.dropped_={c:('missing_ge_95pct' if d[c].isna().mean()>=self.missing_threshold else 'constant_or_empty') for c in d if d[c].isna().mean()>=self.missing_threshold or d[c].nunique(dropna=True)<=1}
        self.selected_=[c for c in d if c not in self.dropped_]
        self.n_fit_rows_=len(X)
        if not self.selected_:raise ValueError('No usable features')
        return self
    def transform(self,X):
        check_is_fitted(self,'selected_');return self._derive(X)[self.selected_]
    def get_feature_names_out(self,input_features=None):return np.array(self.selected_,dtype=object)

def numeric_columns(X):return [c for c in X if c in NUMERIC]
def categorical_columns(X):return [c for c in X if c not in NUMERIC]

def build_preprocessor(scale=True):
    num=[('impute',SimpleImputer(strategy='median',keep_empty_features=True))]
    if scale:num.append(('scale',StandardScaler()))
    cat=Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__MISSING__',keep_empty_features=True)),('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=.01,max_categories=32,sparse_output=True,dtype=np.float32))])
    return Pipeline([('features',FeaturePolicy()),('encode',ColumnTransformer([('numeric',Pipeline(num),numeric_columns),('categorical',cat,categorical_columns)],sparse_threshold=1.0))])
