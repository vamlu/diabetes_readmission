"""Sequential main120 + sensitivity40; each seed independently audited."""
import os,sys,json,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
 gate=json.loads((ROOT/'audit/PILOT_GATE.json').read_text());assert gate['status']=='PASS_PILOT_12_FITS'
 for mode in ['main','sensitivity']:
  c=json.loads((ROOT/f'config/protocol_v2_{mode}.json').read_text())
  for seed in c['seeds']:
   env={**os.environ,'V2_MODE':mode,'V2_SEED':str(seed)}
   print('START',mode,seed,flush=True)
   subprocess.run([sys.executable,str(ROOT/'engine.py')],env=env,cwd=ROOT,check=True)
   subprocess.run([sys.executable,str(ROOT/'audit_seed.py')],env=env,cwd=ROOT,check=True)
   print('PASS SEED',mode,seed,flush=True)
 (ROOT/'audit/FITS_160_COMPLETE.json').write_text(json.dumps({'status':'PASS_120_MAIN_40_SENSITIVITY_INDEPENDENT_AUDITS','main_classifier_fits':120,'sensitivity_classifier_fits':40,'pilot_classifier_fits':12,'bootstrap_and_final_export':'pending separate analysis'},indent=2))
