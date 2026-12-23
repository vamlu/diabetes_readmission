"""Trace actual SMOTENC generation indices without changing generated values.
Private API: intentionally pinned to imbalanced-learn0.12.4 and equivalence-tested.
"""
import numpy as np,pandas as pd
from imblearn.over_sampling import SMOTENC
class TracedSMOTENC(SMOTENC):
 def fit_resample(self,X,y):
  self.source_labels_=np.asarray(y);self.trace_batches_=[]
  return super().fit_resample(X,y)
 def _generate_samples(self,X,nn_data,nn_num,rows,cols,steps,y_type,y=None):
  source=np.flatnonzero(self.source_labels_==y_type)
  self.trace_batches_.append({'anchor_index':source[rows].copy(),'neighbor_index':source[nn_num[rows,cols]].copy(),'all_neighbor_indices':source[nn_num[rows]].copy(),'step':steps.ravel().copy(),'label':y_type})
  return super()._generate_samples(X,nn_data,nn_num,rows,cols,steps,y_type,y)
 def lineage(self,membership):
  if len(membership)!=len(self.source_labels_):raise ValueError('Membership size differs')
  records=[]
  for batch in self.trace_batches_:
   for a,b,neighbors,step in zip(batch['anchor_index'],batch['neighbor_index'],batch['all_neighbor_indices'],batch['step']):
    anchor=membership.iloc[a];neighbor=membership.iloc[b]
    records.append({'synthetic_id':f'syn_{len(records):08d}','anchor_encounter':str(anchor.encounter_id),'neighbor_encounter':str(neighbor.encounter_id),'anchor_patient':str(anchor.patient_nbr),'neighbor_patient':str(neighbor.patient_nbr),'categorical_neighbor_encounters':[str(membership.iloc[n].encounter_id) for n in neighbors],'categorical_neighbor_patients':[str(membership.iloc[n].patient_nbr) for n in neighbors],'interpolation_step':float(step),'synthetic_patient_id':None,'assigned_partition':None})
  return records
