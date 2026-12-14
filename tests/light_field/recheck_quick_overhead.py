import os,json,subprocess
from pathlib import Path
O=Path(__file__).resolve().parents[2].parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
for arm in ['SV-native','SV-equal-targets']:
 j=O/(arm+'-recheck');j.mkdir(exist_ok=True)
 c=json.loads((O/(arm+'-2')/'settings.json').read_text());c.update(repeat=3,seed=27497006)
 (j/'settings.json').write_text(json.dumps(c,indent=2))
 with (j/'process.log').open('w') as log:
  p=subprocess.run([str(O/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/'render_quick_overhead.py')],cwd=O/'runtime',env=dict(os.environ,QUICK_JOB=str(j),FALCOR_DEVMODE='0',TEMP=str(O/'scratch'),TMP=str(O/'scratch')),stdout=log,stderr=subprocess.STDOUT)
 assert p.returncode==0 and (j/'completion.json').exists()
 print('RECHECK',arm,flush=True)
