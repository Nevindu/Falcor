import json,statistics,hashlib,csv
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R.parent/'benchmark_runs/interlaced-restir-overhead-quick/20261209T140406824435Z'
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2))
arms=['SV-native','SV-equal-targets','LF-TSSA6','LF-TSA3'];rows=[];profiles={};flat=[]
B='/onFrameRender/RenderGraphExe::execute()/';P=B+'PathTracer/';U=P+'ReSTIRPathTracing::updateReSTIRPT/'
for a in arms:
 row=dict(arm=a)
 for cond in ['static','moving']:
  meds=[]
  for i in range(3):
   j=O/f'{a}-{i}';assert read(j/'completion.json')['complete']
   samples=read(j/f'{cond}-timing.json')['ms'];assert len(samples)==64
   meds.append(statistics.median(samples[16:56]))
   flat.extend(dict(arm=a,condition=cond,repeat=i,frame=f,ms=t,measured=16<=f<=55) for f,t in enumerate(samples))
  row[cond]=dict(ms=statistics.median(meds),processMedians=meds,cvPercent=100*statistics.stdev(meds)/statistics.mean(meds))
  p=read(O/f'{a}-0'/f'{cond}-profile.json');assert p['frame_count']==40
  gpu={k[:-9]:statistics.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')}
  assert all(len(v['records'])==40 for v in p['events'].values())
  def get(k):return gpu.get(k,0)
  cats={'Primary and initial paths':get(B+'VBufferRT')+get(P+'generatePaths')+get(P+'tracePass'),'LF setup':get(P+'LF select anchors')+get(P+'LF reservoir pipeline/LF initialize targets'),'Temporal':get(U+'temporalResampling')+get(P+'LF reservoir pipeline/LF temporal reuse')+sum(v for k,v in gpu.items() if k.endswith('/LF temporal view cache build')),'Spatial/angular':get(U+'spatialResampling')+get(P+'LF reservoir pipeline/LF spatial angular reuse'),'Scoped resolve':get(P+'resolveReSTIRPTPass')+get(P+'resolvePass')}
  cats['Other/unscoped']=get('/onFrameRender')-sum(cats.values())
  profiles[a+' '+cond]=dict(gpuFrameMs=get('/onFrameRender'),categories=cats,events=gpu,profileWallMedian=statistics.median(read(O/f'{a}-0'/f'{cond}-profile-wall.json')['ms'][16:56]))
 rows.append(row)
save(O/'results.json',rows);save(O/'stage-results.json',profiles)
with (O/'frames.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
lines=['# Quick interlaced ReSTIR timing results','','Cornell diffuse; frozen shared runtime; static and prescribed 64-frame motion. One tree, six bounces, Hybrid, temporal enabled. Values are fenced full-frame latency, median of three process medians over frames 16–55. No quality/reference renders.','','| Method | Static ms | Moving ms | Static / moving process CV |','|---|---:|---:|---:|']
for r in rows:lines.append(f"| {r['arm']} | {r['static']['ms']:.3f} | {r['moving']['ms']:.3f} | {r['static']['cvPercent']:.1f}% / {r['moving']['cvPercent']:.1f}% |")
lines+=['','SV-native: 1440×2560; SV-equal-targets: 2880×3840, both T→S3 paired radius30. LF: 1440×2560, 11,059,200 channel targets. Camera aspect remains0.5625. Ratios include different schedules and neighborhoods; they are not isolated algorithm overhead or equal-quality comparisons.','','| LF | Condition | vs SV-native | vs SV-equal-targets |','|---|---|---:|---:|']
for r in rows[2:]:
 for c in ['static','moving']:lines.append(f"| {r['arm']} | {c} | {r[c]['ms']/rows[0][c]['ms']:.3f}× | {r[c]['ms']/rows[1][c]['ms']:.3f}× |")
for cond in ['static','moving']:
 lines+=['',f'## GPU stages: {cond}','','One warmed profiler replay per arm; mean GPU ms/frame. Parent and child scopes are separate tables, not additive. GPU times are not the profiler-off CPU-wall totals.','','| Stage | '+' | '.join(arms)+' |','|---|'+'---:|'*4]
 for cat in profiles[arms[0]+' '+cond]['categories']:lines.append('| '+cat+' | '+' | '.join(f"{profiles[a+' '+cond]['categories'][cat]:.3f}" for a in arms)+' |')
 for a in arms:
  lines+=['',f'### {a}: reuse sub-stages','','| Event | GPU ms |','|---|---:|']
  for k,v in profiles[a+' '+cond]['events'].items():
   if ('temporal' in k.lower() or 'spatial' in k.lower() or 'LF reuse round' in k) and not k.endswith('/raytraceScene'):lines.append(f'| {k.removeprefix(P)} | {v:.3f} |')
lines+=['','LF output resolve has no dedicated existing scope and remains in Other/unscoped. Single-view resampling fuses shift and merge work. Profiling initializes at frame16; the first capture establishes lanes and the frame56 drain returns frame55, giving exactly frames16–55. All superseded worker attempts are excluded and retained.','', 'Storage exception: user explicitly authorized C:. See manifest.json, settings/effective properties, raw timing/profile JSON and frames.csv.']
(O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
save(O/'completion.json',dict(complete=True,timingJobs=12,profileSequences=8))
print(json.dumps(rows,indent=2))
