import os,json,shutil,subprocess,hashlib,statistics,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]
O=R.parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
P=Path('D:/Falcor9-Benchmarks/cornell-memory-optimizations-raygen-fix/20261209T022150618630Z')
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
if not (O/'runtime').exists():shutil.copytree(P/'runtime',O/'runtime')
for n in ['cornell_box.pyscene','calibration.json']:shutil.copy2(P/n,O/n)
shutil.copy2(R/'docs/light_field/INTERLACED_RESTIR_OVERHEAD_QUICK_PROTOCOL.md',O/'protocol.md')
worker=Path(__file__).with_name('render_quick_overhead.py');shutil.copy2(worker,O/worker.name)
base=read(P/'config.json');camera=read(P/'manifest.json')['camera']
save(O/'manifest.json',dict(storageAuthorization='User explicitly requested C:',source=str(P),runtimeHashes={str(p.relative_to(O/'runtime')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (O/'runtime').rglob('*') if p.is_file()},camera=camera))
orders=[['SV-native','LF-TSSA6','SV-equal-targets','LF-TSA3'],['LF-TSA3','SV-equal-targets','LF-TSSA6','SV-native'],['SV-equal-targets','LF-TSA3','SV-native','LF-TSSA6']]
for rep,order in enumerate(orders):
 for arm in order:
  job=O/f'{arm}-{rep}';job.mkdir(exist_ok=True)
  if (job/'completion.json').exists():continue
  c=json.loads(json.dumps(base));o=c['options'];lf=o['lightFieldOptions'];sv=arm.startswith('SV')
  c.update(arm=arm,repeat=rep,camera=camera,seed=27182819+104729*rep,scene=str(O/'cornell_box.pyscene'),dimensions=[2880,3840] if arm=='SV-equal-targets' else [1440,2560])
  o.update(colorFormat='RGBA32F');lf.update(calibrationProfile=str(O/'calibration.json'),compactPointReservoirs=False,profileReuseStages=False)
  if sv:
   o['lightFieldOptions']=dict(representation='Disabled');o['reSTIRPathTracingOptions'].update(useSpatialResampling=True,spatialIterations=1,spatialNeighborCount=3,spatialGatherRadius=30,usePairedNeighbors=True)
  else:
   six=arm=='LF-TSSA6';lf.update(rounds=3 if six else 2,epiDirectSpatialRounds=2 if six else 1,epiNeighbors=6 if six else 3,spatialNeighbors=6 if six else 3)
  save(job/'settings.json',c)
  env=dict(os.environ,QUICK_JOB=str(job),FALCOR_DEVMODE='0',TEMP=str(O/'scratch'),TMP=str(O/'scratch'))
  (O/'scratch').mkdir(exist_ok=True)
  print('RUN',job.name,flush=True)
  with (job/'process.log').open('w') as log:
   p=subprocess.run([str(O/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/worker.name)],cwd=O/'runtime',env=env,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode or not (job/'completion.json').exists():raise RuntimeError(str(job))
rows=[]
for arm in orders[0]:
 row=dict(arm=arm)
 for condition in ['static','moving']:
  v=[statistics.median(read(O/f'{arm}-{r}'/f'{condition}-timing.json')['ms'][16:56]) for r in range(3)]
  row[condition]=dict(ms=statistics.median(v),processMedians=v)
 rows.append(row)
save(O/'results.json',rows);print(json.dumps(rows,indent=2),flush=True)
