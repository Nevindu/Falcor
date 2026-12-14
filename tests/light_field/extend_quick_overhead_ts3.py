import json,os,subprocess,hashlib,statistics,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R.parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,x):p.write_text(json.dumps(x,indent=2))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=read(O/'manifest.json')
assert all(sha(O/'runtime'/n)==h for n,h in m['runtimeHashes'].items() if Path(n).suffix in ['.exe','.dll','.slang','.slangh'])
shutil.copy2(__file__,O/Path(__file__).name)
save(O/'ts3-extension-manifest.json',dict(status='running',authorization='User requested interlaced TS3 added to existing C experiment',baseline='LF-TSA3',change='rounds 2 -> 1, retain one SameViewRect spatial prefix; no angular round',runtimeVerified=True,workerSHA256=sha(O/'render_quick_overhead.py'),controllerSHA256=sha(Path(__file__))))
for rep in range(3):
 j=O/f'LF-TS3-{rep}'
 if (j/'completion.json').exists():continue
 assert not j.exists(),'Inspect incomplete attempt before rerun'
 j.mkdir();c=read(O/f'LF-TSA3-{rep}'/'settings.json');c['arm']='LF-TS3';c['options']['lightFieldOptions'].update(rounds=1,epiDirectSpatialRounds=1)
 save(j/'settings.json',c);print('RUN',j.name,flush=True)
 with (j/'process.log').open('w') as log:
  p=subprocess.run([str(O/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/'render_quick_overhead.py')],cwd=O/'runtime',env=dict(os.environ,QUICK_JOB=str(j),FALCOR_DEVMODE='0',TEMP=str(O/'scratch'),TMP=str(O/'scratch')),stdout=log,stderr=subprocess.STDOUT)
 save(j/'process-result.json',dict(returncode=p.returncode))
 assert p.returncode==0 and read(j/'completion.json')['complete'],str(j)
 effective=read(j/'effective-properties.json');lf=effective['lightFieldOptions']
 assert lf['rounds']==lf['epiDirectSpatialRounds']==1 and lf['epiNeighbors']==lf['spatialNeighbors']==3
 assert lf['interlacedReuseTarget']=='OwningChannel' and effective['reSTIRPathTracingOptions']['useTemporalResampling']
result=dict(arm='LF-TS3');profiles={};P='/onFrameRender/RenderGraphExe::execute()/PathTracer/'
for cond in ['static','moving']:
 vals=[statistics.median(read(O/f'LF-TS3-{r}'/f'{cond}-timing.json')['ms'][16:56]) for r in range(3)]
 result[cond]=dict(ms=statistics.median(vals),processMedians=vals,cvPercent=100*statistics.stdev(vals)/statistics.mean(vals))
 p=read(O/'LF-TS3-0'/f'{cond}-profile.json');assert p['frame_count']==40
 gpu={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
 assert any('LF temporal reuse' in k for k in gpu) and any('LF reuse round 1' in k for k in gpu) and not any('LF reuse round 2' in k for k in gpu)
 cats={'Primary and initial paths':gpu.get(P+'tracePass',0),'LF setup':gpu.get(P+'LF select anchors',0)+gpu.get(P+'LF reservoir pipeline/LF initialize targets',0),'Temporal':gpu.get(P+'LF reservoir pipeline/LF temporal reuse',0)+sum(v for k,v in gpu.items() if k.endswith('/LF temporal view cache build')),'Spatial/angular':gpu.get(P+'LF reservoir pipeline/LF spatial angular reuse',0),'Scoped resolve':0}
 cats['Other/unscoped']=gpu['/onFrameRender']-sum(cats.values());profiles[cond]=dict(gpuFrameMs=gpu['/onFrameRender'],categories=cats,events=gpu)
save(O/'ts3-results.json',result);save(O/'ts3-stage-results.json',profiles)
rows=read(O/'results.json');rows=[r for r in rows if r['arm']!='LF-TS3']+[result];save(O/'results-with-ts3.json',rows)
lines=['# Interlaced TS3 extension','','Same frozen runtime, Cornell scene, camera trajectories and 40-frame timing windows as the original experiment. Three fresh processes; one static and one moving GPU capture. Only the final A3 round is removed from LF-TSA3. Final S results now become temporal history, so this is a complete TS3 chain, not an isolated subtraction of angular shader time.','','| Arm | Static ms | Moving ms |','|---|---:|---:|']
for r in rows:lines.append(f"| {r['arm']} | {r['static']['ms']:.3f} | {r['moving']['ms']:.3f} |")
lines+=['',f"TS3 process CV: {result['static']['cvPercent']:.2f}% static; {result['moving']['cvPercent']:.2f}% moving. Original baselines are retained; their previously reported timing spread still applies. New measurements were taken after the original campaign, not interleaved with freshly rerun baselines.",'','| TS3 GPU stage | Static ms | Moving ms |','|---|---:|---:|']
for k in profiles['static']['categories']:lines.append(f"| {k} | {profiles['static']['categories'][k]:.3f} | {profiles['moving']['categories'][k]:.3f} |")
for cond,p in profiles.items():
 lines+=['',f'## {cond}: detailed GPU events','','| Scope | GPU ms |','|---|---:|']
 for k,v in p['events'].items():
  if 'LF temporal reuse' in k or 'LF reuse round' in k:lines.append(f'| {k.removeprefix(P)} | {v:.3f} |')
lines+=['','GPU parent/child scopes overlap; do not add them. GPU profiles are separate from profiler-off frame latency. Output resolve remains in the unscoped residual. TS3 uses the interlaced SameViewRect neighborhood, not the conventional single-view paired disk.','']
(O/'TS3-REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
with (O/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n\n## Interlaced TS3 added\n\n[Five-arm comparison and TS3 stage breakdown](TS3-REPORT.md). Machine-readable combined timings: results-with-ts3.json. Original measurements above are preserved.\n')
save(O/'ts3-extension-completion.json',dict(complete=True,timingJobs=3,profileSequences=2))
print(json.dumps(result,indent=2),flush=True)
