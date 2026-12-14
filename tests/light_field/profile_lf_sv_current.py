"""Fresh current-runtime LF/SV shift cost control. Diagnostic counters never timed."""
import os,json,copy,shutil,subprocess,statistics as st,hashlib
from pathlib import Path
import numpy as np, OpenEXR
import profile_lf_singleview_disk as old
R=Path(__file__).resolve().parents[2]; O=R/'build/lf-sv-current-profile/20261014'; B=R/'build/lf-shift-sharing/20261014'
def read(p): return json.loads(p.read_text())
def save(p,x): p.write_text(json.dumps(x,indent=2))
def rgb(p):
 with OpenEXR.File(str(p)) as f:return next(iter(f.channels().values())).pixels[...,:3].copy()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
 O.mkdir(parents=True,exist_ok=True)
 if (O/'configs.json').exists():return
 shutil.copytree(B/'runtime',O/'runtime',ignore=shutil.ignore_patterns('*.pdb','*.log','*.nv-gpudmp','shader-cache'))
 lf=read(B/'native/profile/production-0/settings.json');lf.pop('hardwareLoopSeconds',None)
 sv=read(R/'build/primary-emission-shift-radius/20261013/configs.json')['sv-hybrid8']
 sv.update(scene=lf['scene'],dimensions=lf['dimensions'],phase='profile',validationCapture=True,seeds=[])
 sv['options'].update({k:v for k,v in lf['options'].items() if k not in ['lightFieldOptions','reSTIRPathTracingOptions']})
 sv['options']['reSTIRPathTracingOptions'].update(lf['options']['reSTIRPathTracingOptions'])
 sv['options']['reSTIRPathTracingOptions'].update(spatialGatherRadius=8,spatialIterations=3,spatialNeighborCount=6,usePairedNeighbors=False)
 disk=copy.deepcopy(lf);disk['options']['lightFieldOptions'].update(neighbors='RandomScreenDisk',spatialNeighbors=6,spatialRadius=8,randomDiskSampling='SingleView',randomDiskGeometry='SingleView',jointPoolBuilder='Analytic',jointNeighborSelection='RankedPool')
 save(O/'configs.json',{'sv':sv,'lf-disk':disk,'lf-epi':lf})
 s=(R/'build/primary-emission-shift-radius/20261013/sv-worker.py').read_text()
 cap="m.frameCapture.baseFilename = 'validation'\n        m.frameCapture.capture()\n        device.wait()\n        save('validation.json',dict(image=completed_capture('validation').name))"
 s=s.replace("if cfg['phase'] == 'timing':",old.PROTOCOL.replace('CAPTURE_CODE',cap))
 s=s.replace("m.profiler.enabled = False\ncamera", "m.profiler.enabled = False\nrenderer.pixelStats.enabled = False\ncamera")
 s=s.replace("graph.markOutput('PathTracer.color')", "graph.markOutput('PathTracer.color')\nif cfg.get('countShifts'): graph.markOutput('PathTracer.dupMap')")
 s=s.replace("rows.append(dict(index=index, seed=seed, elapsedMs=elapsed, image=captured.name))","rows.append(dict(index=index, seed=seed, elapsedMs=elapsed, image=captured.name, counters=None))")
 (O/'sv-worker.py').write_text(s)
 s=(B/'worker.py').read_text();(O/'lf-worker.py').write_text(s)
 save(O/'manifest.json',dict(status='prepared',runtime=str(B/'runtime'),matchedPTRun=False,conditions='Cornell native; 4 trees; 3 rounds; 6 unpaired proposals; radius8 disks; Point/Hybrid; primary emission separate; DI reused; temporal/repurposing off; decoupled shading off',hashes={str(p.relative_to(O/'runtime')):sha(p) for p in (O/'runtime').rglob('*') if p.is_file() and p.suffix in ['.slang','.dll','.exe']}))
def launch(label,cfg,kind):
 f=O/label
 if (f/'completion.json').exists():return f
 assert not f.exists(),f
 f.mkdir(parents=True);save(f/'settings.json',cfg)
 env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))};prefix='SV_EQUAL_TIME' if kind=='sv' else 'LF_EQUAL_TIME'
 env.update({prefix+'_OUTPUT':str(f),prefix+'_SETTINGS':str(f/'settings.json'),'FALCOR_DEVMODE':'0','PYTHONDONTWRITEBYTECODE':'1'})
 print('START',label,flush=True)
 with (f/'process.log').open('w') as log:
  p=subprocess.run([str(O/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/(kind+'-worker.py'))],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
 assert p.returncode==0 and (f/'completion.json').exists(),f
 print('DONE',label,flush=True);return f

def main():
 prepare();cfgs=read(O/'configs.json')
 for i,order in enumerate([['sv','lf-disk','lf-epi'],['lf-epi','sv','lf-disk'],['lf-disk','lf-epi','sv']]):
  for a in order:launch(f'profile/{a}-{i}',cfgs[a],'sv' if a=='sv' else 'lf')
 # Same seed bank separately for exact workload counts, not part of timing.
 for a in ['lf-epi','lf-disk']:
  cfg=copy.deepcopy(cfgs[a]);cfg.update(phase='quality',seeds=[100000,204729,309458,414187]);launch('counts/'+a,cfg,'lf')
 # Private counters packed into the temporal-age diagnostic texture; temporal OFF.
 ss=O/'runtime/shaders/ReSTIRPathTracing/SpatialResampling.cs.slang'
 rs=O/'runtime/shaders/RenderPasses/PathTracer/ResolveReSTIRPTPass.cs.slang'
 originals={p:p.read_bytes() for p in [ss,rs]}
 try:
  s=originals[ss].decode();s=s.replace('        // ---- Phase 1:', '        uint shiftCounts = gSpatialRoundId == 0 ? 0u : sampleSurvivedFrames[pixel];\n        sampleSurvivedFrames[pixel] = shiftCounts;\n        // ---- Phase 1:')
  s=s.replace('canonicalAtOtherIntegrand = computeShiftedIntegrand(', 'shiftCounts += centralReservoir.weight > 0.f ? 64u : 0u;\n                canonicalAtOtherIntegrand = computeShiftedIntegrand(')
  s=s.replace('selected = shiftAndMergeReservoirSpatial(', 'shiftCounts += neighborReservoir.weight > 0.f ? 1u : 0u;\n                selected = shiftAndMergeReservoirSpatial(')
  s=s.replace('reservoirs[centralOffset] = dstReservoir;', 'reservoirs[centralOffset] = dstReservoir;\n        sampleSurvivedFrames[pixel] = shiftCounts;');ss.write_text(s)
  s=originals[rs].decode();s=s.replace('outDuplicationMap[pixel] = float4(spatialDuplicationValue, temporalDuplicationValue, 0.f, 0.f);', 'uint packedCounts = sampleSurvivedFrames[pixel];\n        outDuplicationMap[pixel] = float4(packedCounts & 63u, packedCounts >> 6, 0.f, 0.f);');rs.write_text(s)
  cfg=copy.deepcopy(cfgs['sv']);cfg.update(phase='quality',countShifts=True,seeds=[100000,204729,309458,414187]);launch('counts/sv',cfg,'sv')
 finally:
  for p,s in originals.items():p.write_bytes(s)
 # Native uninstrumented counterpart for bitwise validation of diagnostic shader.
 cfg=copy.deepcopy(cfgs['sv']);cfg.update(phase='quality',seeds=[100000,204729,309458,414187]);launch('validation/sv',cfg,'sv')
 analyze()
def analyze():
 result={}
 for a in ['sv','lf-disk','lf-epi']:
  runs=[]
  for i in range(3):
   f=O/f'profile/{a}-{i}';p=read(f/'profile.json');assert p['frame_count']==32
   gpu={k[:-9]:st.mean(v['records']) for k,v in p['events'].items() if k.endswith('/gpu_time')};w=read(f/'wall-times.json')
   runs.append(dict(wallMs=st.median(w['beforeMs']+w['afterMs']),gpu=gpu))
  g={k:st.mean(x['gpu'][k] for x in runs) for k in runs[0]['gpu']}
  samples=read(O/f'counts/{a}/samples.json')
  result[a]=dict(runs=runs,gpu=g,wallMs=st.mean(x['wallMs'] for x in runs),samples=samples,targets=3686400*(1 if a=='sv' else 3))
 save(O/'raw-results.json',result)
 checks=[]
 for x,y in zip(read(O/'counts/sv/samples.json'),read(O/'validation/sv/samples.json')):
  checks.append(bool(np.array_equal(rgb(O/'counts/sv'/x['image']).view('u4'),rgb(O/'validation/sv'/y['image']).view('u4'))))
 save(O/'validation.json',dict(singleViewCounterImagesBitwise=checks));assert all(checks)
 print('COMPLETE',flush=True)
if __name__=='__main__':main()

