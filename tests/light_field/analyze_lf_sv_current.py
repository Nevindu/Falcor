"""Reduce fresh LF/SV profiling; timings exclude count instrumentation."""
import json,statistics as st
from pathlib import Path
import numpy as np,OpenEXR
import profile_lf_sv_current as b
O=b.O

def main():
 r=b.read(O/'raw-results.json');checks=b.read(O/'validation.json'); rows=[]
 for name,x in r.items():
  counts=[]
  for i,s in enumerate(x['samples']):
   if name=='sv':
    p=list((O/'counts/sv').glob(f'sample-{i:04d}.PathTracer.dupMap.*.exr'));assert len(p)==1
    with OpenEXR.File(str(p[0]),separate_channels=True) as f:
     c=f.channels();fw=c['R'].pixels;rv=c['G'].pixels
     assert np.all(fw==np.floor(fw)) and np.all(rv==np.floor(rv)) and max(fw.max(),rv.max())<=18
     forward=int(fw.sum(dtype='f8'));reverse=int(rv.sum(dtype='f8'))
   else:forward=s['statistics']['reuseForwardShifts'];reverse=s['statistics']['reuseReverseShifts']
   counts.append(dict(seed=s['seed'],forward=forward,reverse=reverse,total=forward+reverse))
  def get(suffix):return sum(v for k,v in x['gpu'].items() if k.endswith('/'+suffix))
  replay=get('spatialRetrace') if name=='sv' else 0
  shift=get('spatialResampling/spatialResampling') if name=='sv' else get('LF path shifts')
  gather=0 if name=='sv' else get('LF reservoir gather')
  cost=replay+shift+gather;n=st.mean(c['total'] for c in counts)
  rows.append(dict(method=name,frameMs=x['wallMs'],targets=x['targets'],forwardMean=st.mean(c['forward'] for c in counts),reverseMean=st.mean(c['reverse'] for c in counts),activeMean=n,counts=counts,replayMs=replay,shiftMs=shift,gatherMs=gather,combinedMs=cost,msPerMillionTargets=cost/(x['targets']/1e6),msPerMillionActiveShifts=cost/(n/1e6),activeShiftsPerTarget=n/x['targets'],processFrameMedians=[v['wallMs'] for v in x['runs']]))
 checks['profileImagesRepeatedBitwise']={}
 for name in r:
  imgs=[b.rgb(O/f'profile/{name}-{i}'/b.read(O/f'profile/{name}-{i}/validation.json')['image']) for i in range(3)]
  checks['profileImagesRepeatedBitwise'][name]=all(np.array_equal(imgs[0].view('u4'),a.view('u4')) for a in imgs[1:])
  s=r[name]['samples'][0];checks.setdefault('countImagesMatchProfile',{})[name]=bool(np.array_equal(imgs[0].view('u4'),b.rgb(O/f'counts/{name}'/s['image']).view('u4')))
 m=b.read(O/'manifest.json');checks['runtimeRestored']=all(b.sha(O/'runtime'/p)==h for p,h in m['hashes'].items())
 assert all(checks['singleViewCounterImagesBitwise']) and all(checks['profileImagesRepeatedBitwise'].values()) and all(checks['countImagesMatchProfile'].values()) and checks['runtimeRestored'],checks
 # All transport options common to both effective configurations must match.
 eff={a:b.read(O/f'profile/{a}-0/effective-properties.json') for a in r}
 keys=['samplesPerPixel','maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces','useRussianRoulette','useBSDFSampling','useNEE','useMIS','misHeuristic','emissiveSampler','useSER','tracePassMode']
 for k in keys:
  if k in eff['sv']:assert all(e[k]==eff['sv'][k] for e in eff.values()),k
 for k in ['sampleDI','shiftMapping','shiftMappingSettings','useTemporalResampling','useDecoupledShading','useAreaReservoirs']:
  assert all(e['reSTIRPathTracingOptions'][k]==eff['sv']['reSTIRPathTracingOptions'][k] for e in eff.values()),k
 checks['commonTransportOptionsMatch']=True
 b.save(O/'results.json',dict(rows=rows,validation=checks));m.update(status='complete',validation=checks);b.save(O/'manifest.json',m)
 lines=['Fresh current-runtime LF versus single-view shift profile — 14 October 2026','', 'Cornell 1440×2560; four initial RIS trees, three spatial rounds, six unpaired proposal slots, Point/Hybrid, primary emission separate and direct lighting reused. Temporal reuse and LF repurposing off. Explicit decoupled shading off. Disk controls use radius 8 and the single-view geometry gate. EPI retains uniform eight-bin/three-row coverage. All arms use the same frozen current executable, DLLs and shaders.','', '| Method | Frame ms | Shift/replay + merge ms | Active directed shifts, M | ms / M targets | ms / M active shifts |','|---|---:|---:|---:|---:|---:|']
 for x in rows:lines.append(f"| {x['method']} | {x['frameMs']:.3f} | {x['combinedMs']:.3f} | {x['activeMean']/1e6:.3f} | {x['msPerMillionTargets']:.3f} | {x['msPerMillionActiveShifts']:.4f} |")
 lines+=['','Three rotated processes per arm; 32 fenced profiler-OFF frame samples per process, plus a separate 32-record GPU timestamp capture. Frame values average the three process medians; stages average GPU records equally by process. Same timing seeds. Count diagnostics use four separate native seeds (100000, 204729, 309458, 414187); normalized cost is aggregate throughput, not individual shift latency or a hardware-counter measurement.','', 'Single-view combined cost includes spatialRetrace plus the fused spatialResampling pass. LF combined cost includes LF path shifts plus LF reservoir gather. Selection/queue generation is excluded from both combined values. Single-view replay dispatch also includes queue checking overhead. LF Hybrid replay is embedded in shifting.','', 'Active means an accepted proposal with positive source-reservoir weight, counted separately for each direction. Single-view counters are inserted immediately before its reverse and forward evaluations. They use the temporal-age diagnostic texture only while temporal reuse is OFF, and export through dupMap. RGB images match the uninstrumented shader bitwise for all four seeds. LF uses existing exact forward/reverse counters. Counter and capture runs are excluded from timing. Shader bytes restored after diagnostics; production source untouched.','', 'These are workload-matched controls, not identical paths: single-view uses RGB/luminance reservoirs; LF uses physical-channel reservoirs and different primary rays. Disk geometry rejection and accepted counts can differ. EPI has no additional disk geometry rejection. The per-active-shift normalization still includes fixed merging overhead, varying path lengths and visibility outcomes. It does not isolate instruction efficiency. No PT match or new error campaign was run.','', 'Validation: '+json.dumps(checks), '', 'Raw per-process GPU scopes, counts and configuration are in results.json and raw-results.json.']
 (O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
