import json,csv,statistics
from pathlib import Path
O=Path(__file__).resolve().parents[2].parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
arms=['SV-native','SV-equal-targets','LF-TSSA6','LF-TSA3','LF-TS3'];data={};csvrows=[]
for cond in ['static','moving']:
 data[cond]={}
 for arm in arms:
  path=O/f'{arm}-0'/f'{cond}-profile.json';p=json.loads(path.read_text());assert p['frame_count']==40
  events={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time') and k.startswith('/onFrameRender/')}
  assert all(len(v['records'])==40 for v in p['events'].values())
  rows={}
  for k,v in events.items():
   children=[x for x in events if x.rsplit('/',1)[0]==k]
   residual=v-sum(events[x] for x in children)
   assert residual>=-.01,(arm,cond,k,residual)
   rows[k]=dict(inclusiveMs=v,children=children,unscopedRemainderMs=residual if children else None)
   csvrows.append(dict(arm=arm,condition=cond,event=k,inclusiveMs=v,unscopedRemainderMs=residual if children else '',source=str(path)))
  # Tree closure: leaf scopes and parent remainders partition the frame envelope.
  closure=sum(r['inclusiveMs'] if not r['children'] else r['unscopedRemainderMs'] for r in rows.values())
  assert abs(closure-events['/onFrameRender'])<1e-6
  data[cond][arm]=rows
(O/'granular-stage-results.json').write_text(json.dumps(data,indent=2))
with (O/'granular-stage-results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
B='/onFrameRender/RenderGraphExe::execute()/';P=B+'PathTracer/';U=P+'ReSTIRPathTracing::updateReSTIRPT/';L=P+'LF reservoir pipeline/'
lines=['# Granular GPU costs from the existing captures','','No new rendering. All entries are mean GPU milliseconds/frame over the original 40 captured frames (16–55). One profiling replay per method/condition. These are descriptive GPU costs, not the three-process profiler-off wall-time results. Inclusive parents must not be added to their children. Remainders are differences between scopes, not separately timed kernels.','']
def val(cond,a,k):return data[cond][a].get(k,{}).get('inclusiveMs',0)
for cond in ['moving','static']:
 lines += [f'## {cond.capitalize()} camera','','| Initial/setup scope | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
 for label,k in [('VBuffer primary visibility',B+'VBufferRT'),('Generate paths',P+'generatePaths'),('Trace pass',P+'tracePass'),('LF anchor selection',P+'LF select anchors'),('LF target initialization',L+'LF initialize targets'),('LF initialization merge (child)',L+'LF initialize targets/LF merge initialized targets')]:
  lines.append('| '+label+' | '+' | '.join(f'{val(cond,a,k):.3f}' if k in data[cond][a] else '—' for a in arms)+' |')
 lines+=['','Trace pass is a fused ray-tracing dispatch; its raytraceScene child has essentially the same duration and is not an additional cost. LF primary-hit queries, BSDF/NEE/shading work, initial reservoir construction and cache writes are not individually timed.','', '| Temporal scope | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
 for label,sv,lf in [('Inclusive total','', ''),('Selection/history load/queue','GenerateRetraceWorkload','LF temporal collect history'),('Replay / path shifts','temporalRetrace','LF temporal path shifts'),('Resampling / merge','temporalResampling','LF temporal reservoir merge')]:
  vals=[]
  for a in arms:
   root=U+'temporalResampling' if a.startswith('SV') else L+'LF temporal reuse'
   k=root+('/'+(sv if a.startswith('SV') else lf) if sv else '')
   vals.append(f'{val(cond,a,k):.3f}')
  lines.append('| '+label+' | '+' | '.join(vals)+' |')
 lines+=['','Single-view resampling contains fused shifts/visibility/merge work; temporalRetrace alone is not all shift or ray cost. LF collect combines localization, address lookup, history loads and queue construction.','', '| Reuse pass | Selection/queue | Replay/shifts | Paired precompute | Resample/gather | Unscoped within pass | Inclusive total |','|---|---:|---:|---:|---:|---:|---:|']
 for a in arms:
  specs=[('S3',U+'spatialResampling')] if a.startswith('SV') else [(name,L+'LF spatial angular reuse/LF reuse round '+str(i+1)) for i,name in enumerate(['S6 #1','S6 #2','A6'] if a=='LF-TSSA6' else ['S3','A3'] if a=='LF-TSA3' else ['S3'])]
  for name,root in specs:
   children=['produceRetraceWorkload','spatialRetrace','spatialPrecomputeShiftBuffer','spatialResampling'] if a.startswith('SV') else ['LF neighbor selection','LF path shifts',None,'LF reservoir gather']
   values=[val(cond,a,root+'/'+k) if k else 0 for k in children];total=val(cond,a,root)
   lines.append('| '+a+' '+name+' | '+' | '.join(f'{v:.3f}' for v in values)+f' | {total-sum(values):.3f} | {total:.3f} |')
 lines+=['','## Resolve and remaining envelope: '+cond,'','| Scope or remainder | '+' | '.join(arms)+' |','|---|'+'---:|'*len(arms)]
 for label,k,residual in [('Scoped resolve',P+'resolveReSTIRPTPass',False),('PathTracer unscoped remainder',P[:-1],True),('LF pipeline unscoped remainder',L[:-1],True),('SV reuse parent unscoped remainder',U[:-1],True),('Render graph unscoped remainder',B[:-1],True),('Frame outside direct child scopes','/onFrameRender',True),('Profiled GPU frame total','/onFrameRender',False)]:
  vals=[]
  for a in arms:
   r=data[cond][a].get(k);v=r.get('unscopedRemainderMs') if r and residual else r['inclusiveMs'] if r else None
   vals.append(f'{v:.3f}' if v is not None else '—')
  lines.append('| '+label+' | '+' | '.join(vals)+' |')
 lines+=['','LF output resolve lacks a dedicated timer and is part of the PathTracer remainder. Remainders may also include barriers, copies, untimed commands and GPU gaps; none can be assigned entirely to resolve, memory bandwidth, CPU overhead or synchronization. Frame envelope is a GPU interval, not CPU wall time.','']
lines+=['## Limits and interpretation','','All five methods retain their original estimator and selector differences. The initial/temporal/spatial scopes are not perfectly equivalent kernels. No finer separation of primary intersection versus NEE/BSDF work, LF lookup versus history memory loads, single-view fused shifts versus merging, or LF output resolve is supported by these captures. That would require new instrumentation and separate profiling runs, with instrumentation effects checked. Existing data do not establish hardware memory traffic, occupancy, or an intrinsic cost per ray.','','Full event paths, inclusive means and parent remainders are in granular-stage-results.csv/json. The arithmetic partition was verified against each GPU frame envelope. Original timing/profile data and reports were left unchanged.']
(O/'GRANULAR-STAGES.md').write_text('\n'.join(lines),encoding='utf-8')
print('WROTE GRANULAR-STAGES.md; verified all 10 scope trees and 40 records per capture')
