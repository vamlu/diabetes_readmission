"""Actual synthetic assignment, with no invented patient IDs."""
import json
import pandas as pd

def assigned_lineage(records,membership,scenario):
 result=[]
 for r in records:
  ae=r['anchor_encounter'];ne=r['neighbor_encounter'];anchor=membership.loc[ae];chosen=membership.loc[ne];candidates=r['categorical_neighbor_encounters'];sources=[membership.loc[x] for x in candidates];part=anchor['partition']
  cross=[x for x in sources if x['partition']!=part]
  result.append({'synthetic_id':r['synthetic_id'],'anchor_encounter_id':ae,'anchor_patient_nbr':r['anchor_patient'],'selected_neighbor_encounter_id':ne,'selected_neighbor_patient_nbr':r['neighbor_patient'],'candidate_neighbor_encounter_ids':json.dumps(candidates),'candidate_neighbor_patient_nbrs':json.dumps(r['categorical_neighbor_patients']),'anchor_partition':part,'selected_neighbor_partition':chosen['partition'],'candidate_neighbor_partitions':json.dumps([x['partition'] for x in sources]),'assigned_partition':'Train' if part=='Train' else 'excluded_internal_anchor','cross_partition_flag':bool(cross),'cross_partition_source_count':len(cross),'cross_partition_unique_patient_count':len({x['patient_nbr'] for x in cross}),'cross_partition_patient_ids':json.dumps(sorted({x['patient_nbr'] for x in cross})),'selected_neighbor_cross_partition':chosen['partition']!=part,'synthetic_patient_nbr':None,'interpolation_step':r['interpolation_step'],'scenario':scenario})
 return pd.DataFrame(result)
