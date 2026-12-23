"""Independent V2 pilot gate: raw IDs, lineage, frozen predictions, all metric candidates."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;OLD=ROOT.parent
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(OLD))
import pandas as pd,numpy as np,joblib
from engine import cfg,audit_folder,read_split,evaluation,state
from calibration_v2 import apply
from day01 import require,digest
from preparation import SCHEMA,NUMERIC,CATS,EXCLUDED

def audit():
 c=cfg();seed=int(__import__('os').environ['V2_SEED']);mode=__import__('os').environ.get('V2_MODE','main');base=ROOT/f'artifacts/{mode}_seed_{seed}';audit_folder(base/'splits');require(json.loads((base/'source_lock.json').read_text())==state(),'Changed sources')
 dev=read_split(seed,'development');mem=read_split(seed,'inner_membership');common=read_split(seed,'test');mapping=mem.set_index('encounter_id');summary=[];overlap=[];comparisons=[]
 for s in c['scenarios']:
  for model in c['models']:
   d=base/s/model;audit_folder(d);col='encounter_partition' if s in ['A','A_prime'] else 'patient_partition';original_train=dev.loc[mem[col]=='Train'];original_internal=dev.loc[mem[col]=='Internal Test']
   require(not set(original_train.encounter_id)&set(original_internal.encounter_id),'Inner original encounters overlap')
   for part,x in [('Train',original_train),('Internal',original_internal),('Calibration',read_split(seed,'calibration')),('Validation',read_split(seed,'validation'))]:
    require(not set(x.patient_nbr)&set(common.patient_nbr),'Common patient contamination');require(not set(x.encounter_id)&set(common.encounter_id),'Common encounter contamination')
   if s not in ['A','A_prime']:require(not set(original_train.patient_nbr)&set(original_internal.patient_nbr),'Original patient overlap')
   feature=json.loads((d/'feature_list.json').read_text());require(feature['raw_derived_schema']==SCHEMA,'Schema drift')
   expected=original_train.encounter_id.tolist();require(expected==feature['source_train_encounters'],'Preprocessor source IDs differ')
   pipe=joblib.load(d/'predictor.joblib');require(pipe['preprocessor'].n_fit_==len(original_train),'Preprocessor fitted wrong size')
   train_matrix=pipe['preprocessor'].derive(original_train);np.testing.assert_allclose(pipe['preprocessor'].medians_,train_matrix[NUMERIC].median().fillna(0))
   lineage=pd.read_csv(d/'synthetic_lineage.csv',dtype={'anchor_encounter_id':'string','anchor_patient_nbr':'string','selected_neighbor_encounter_id':'string','selected_neighbor_patient_nbr':'string'},keep_default_na=False)
   cross_count=0;foreign_patients=set()
   for r in lineage.itertuples():
    a=mapping.loc[r.anchor_encounter_id];b=mapping.loc[r.selected_neighbor_encounter_id];neighbors=json.loads(r.candidate_neighbor_encounter_ids);npats=json.loads(r.candidate_neighbor_patient_nbrs);npart=json.loads(r.candidate_neighbor_partitions)
    require(str(a.patient_nbr)==r.anchor_patient_nbr and str(b.patient_nbr)==r.selected_neighbor_patient_nbr,'False anchor/neighbor patient provenance');require(r.selected_neighbor_encounter_id in neighbors,'Selected neighbor absent from candidates');require(len(neighbors)==5,'Wrong k-neighbor count')
    for e,p,t in zip(neighbors,npats,npart):require(str(mapping.loc[e,'patient_nbr'])==p and mapping.loc[e,col]==t,'Candidate provenance mismatch')
    require(r.anchor_partition==a[col] and r.selected_neighbor_partition==b[col],'Partition provenance mismatch')
    cross=[e for e in neighbors if mapping.loc[e,col]!=a[col]];require(r.cross_partition_source_count==len(cross),'Cross source count wrong')
    require(bool(r.cross_partition_flag)==bool(cross),'Cross flag wrong');require(r.synthetic_patient_nbr=='','Invented synthetic patient ID')
    require(r.assigned_partition==('Train' if a[col]=='Train' else 'excluded_internal_anchor'),'Anchor assignment wrong')
    if r.assigned_partition=='Train' and cross:cross_count+=1;foreign_patients.update(str(mapping.loc[e,'patient_nbr']) for e in cross)
    if s in ['A_prime','C']:require(not cross,'Train-only lineage contaminated')
   if s in ['A','B']:require(len(lineage)>0 and cross_count>0,'Pre-split contamination not observed; investigate diagnostic')
   fit=json.loads((d/'fit_audit.json').read_text());require(fit['cross_source_train_samples']==cross_count and fit['cross_source_patients']==len(foreign_patients),'Contamination aggregate mismatch')
   scores=pd.read_csv(d/'metrics.csv');selection=pd.read_csv(d/'calibration_selection.csv').sort_values(['validation_brier','tie_order']);lock=json.loads((d/'decision_lock.json').read_text());require(lock['method']==selection.iloc[0]['method'] and lock['threshold']==.5,'Calibration choice/threshold wrong')
   for level,frame in [('internal_test',original_internal),('common_test',common)]:
    pred=pd.read_csv(d/f'{level}_predictions.csv',float_precision='round_trip',dtype={'encounter_id':'string','patient_nbr':'string'});require(pred.encounter_id.tolist()==frame.encounter_id.tolist(),'Test membership/order changed');require(pred.patient_nbr.tolist()==frame.patient_nbr.tolist(),'Test patient changed');require(np.array_equal(pred.y_true,frame.target),'Test labels changed');require(not pred.is_synthetic.any() and pred.synthetic_id.isna().all(),'Synthetic in test')
    raw=pipe['classifier'].predict_proba(pipe['encoder'].transform(pipe['preprocessor'].transform(frame)))[:,1];require(np.allclose(raw,pred.y_prob_raw,rtol=0,atol=1e-8),'Raw replay failed')
    for name,m in pipe['calibrators'].items():
     p=apply(m,raw);require(np.allclose(p,pred['prob_'+name],rtol=0,atol=1e-8),'Calibrated replay failed');r=evaluation(frame.target,p);saved=scores[(scores.evaluation_level==level)&(scores.calibration_method==name)].iloc[0]
     for k in ['ROC_AUC','Average_Precision','Brier','tp','fp','fn','tn']:require(np.isclose(r[k],saved[k],atol=1e-8),'Metrics mismatch')
    require(np.array_equal(pred.y_pred,(pred.y_prob_calibrated>=.5).astype(int)),'Thresholded prediction mismatch')
   summary.append({'scenario':s,'model':model,'generated':len(lineage),'retained':fit['synthetic_train'],'cross_train':cross_count,'foreign_patients':len(foreign_patients),'status':'PASS'})
   del pipe
 pd.DataFrame(summary).to_csv(base/'contamination_summary.csv',index=False)
 result={'status':'PASS_INDEPENDENT_SEED_AUDIT','cells':len(c['scenarios'])*2,'original_tests_only':True,'common_patient_disjoint_all_scenarios':True,'B_cross_partition_recorded':True,'B_inner_synthetic_graph_patient_disjoint':False,'raw_and_all_calibrated_predictions_replayed':True,'main_fits_completed':0,'sensitivity_fits_completed':0,'state':state()}
 (base/'INDEPENDENT_GATE.json').write_text(json.dumps(result,indent=2));print('PASS INDEPENDENT SEED: provenance,4calibrators,common test,membership and prediction metrics verified')
if __name__=='__main__':audit()
