import argparse,copy,json,shutil,sys
from pathlib import Path
import numpy as np
import benchmark_quilt_short_schedules as c
from single_view_equal_time import read,write,sha,rgb,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
from analyze_quilt_schedules import paired
ROOT=c.base.ROOT
PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261031/short-schedules-decoupled'
OUT=ROOT/'build/lf-quilt-lambertian-support/20261031/combined-sa-3plus3'
A=OUT/'analysis';RT=OUT/'runtime';ARMS={'SAx1':1,'SAx3':3};SEEDS=c.SEEDS[:8]
def bind():
 c.OUT=OUT;c.A=A;c.RUNTIME=RT;c.ARMS=list(ARMS);c.SEEDS=SEEDS;c.bind()
 c.core.SEEDS=SEEDS;c.core.paired=lambda a,b,contrasts=2:paired(a,b,2)
def prepare():
 if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
 OUT.mkdir(parents=True);A.mkdir()
 deploy=ROOT/'build/windows-ninja-msvc/bin/Release'
 for folder,dest in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
  for p in (ROOT/folder).glob('*.slang'):assert sha(p)==sha(deploy/'shaders'/dest/p.name),p
 shutil.copytree(deploy,RT,ignore=IGNORE)
 old=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled/runtime'
 for name in ['StandardMaterial.slang','StandardMaterialInstance.slang']:
  shutil.copy2(old/'shaders/Rendering/Materials'/name,RT/'shaders/Rendering/Materials'/name)
 for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json']:shutil.copy2(PRIOR/n,OUT/n)
 for n in ['pairs.npz','pairs.json']:shutil.copy2(PRIOR/'analysis'/n,A/n)
 p=RT/'shaders/ReSTIRPathTracing/LFReuse.cs.slang';s=p.read_text();original=s
 s=s.replace('    uint winner = kLFInvalid;','    uint winner = kLFInvalid;\n#if LF_CAPTURE_NEIGHBORS\n    uint diagnosticPositive = 0u;\n#endif')
 marker='        result.weight += w;'
 assert s.count(marker)==1
 s=s.replace(marker,'#if LF_CAPTURE_NEIGHBORS\n        if (w > 0.f) diagnosticPositive |= 1u << slot;\n#endif\n'+marker)
 marker='    float sumWeight = result.weight;'
 assert s.count(marker)==1
 s=s.replace(marker,'''#if LF_CAPTURE_NEIGHBORS
    if (id % gNeighborDiagnosticStride == 0u)
    {
        uint sample = id / gNeighborDiagnosticStride;
        if (sample < gNeighborDiagnosticCount)
        for (uint slot = 0u; slot < kLFCandidateSlots; ++slot)
        {
            uint address = (gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + slot;
            uint sourceID = gNeighborDiagnostic[address] & 0x00ffffffu;
            uint flags = (own ? 0x80000000u : 0u) | (result.weight <= 0.f ? 0x40000000u : 0u);
            if (!own && winner == local * kLFCandidateSlots + slot) flags |= 0x20000000u;
            if ((diagnosticPositive & (1u << slot)) != 0u) flags |= 0x10000000u;
            gNeighborDiagnostic[address] = sourceID | flags;
        }
    }
#endif
'''+marker)
 assert s!=original;p.write_text(s)
 write(OUT/'diagnostic-layout.json',dict(layout='uint32[round,sample,slot]: bits0:23 sourceID (0xffffff invalid); bit31 own winner; bit30 zero total weight; bit29 this slot wins; bit28 positive candidate RIS weight. No RNG changes. Direct non-temporal deferred gather only.',sampleCountRequested=32768))
 write(OUT/'plan.json',dict(scene='Diffuse Cornell, emission-only light',arms=ARMS,neighbors='3 same-view disk + 3 pure EPI, single shared merge per round',radius=10,otherViewSupport=8,trees=1,decoupled=True,temporal=False,seeds=SEEDS,referenceSPP=32768,primaryEmissionExcluded=True,diagnosticSeeds=SEEDS[:2],timing='3 processes x16 fenced frames after24 warmup; diagnostics disabled',retention='First HDR per arm, all compact samples and metrics; remove newly scored non-first HDR only',note='Current combined-SA runtime; older frozen schedule results are not same-build controls.'))
 m=dict(runtimeHashes=runtime_hashes(RT),inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']});write(OUT/'manifest.json',m);return m
class Experiment(c.Experiment):
 def __init__(self):self.out=OUT;self.manifest=prepare()
 def cfg(self,arm,phase,seeds=None,small=False,decoupled=True):
  x=super().cfg(arm,phase,SEEDS if seeds is None else seeds,small,decoupled)
  x['options']['lightFieldOptions'].update(rounds=ARMS[arm],quiltViewCount=0,quiltCombinedSA=True,quiltPureEPI=False,spatialNeighbors=3,angularNeighbors=3,spatialRadius=10.,quiltAngularViewCount=8,neighborDiagnosticSamples=32768 if phase=='diagnostics' else 0,measureReuseSuccess=phase=='diagnostics')
  x.update(firstSeed=SEEDS[0],schedule='combined SA',analyzer=str(Path(__file__).resolve()))
  return x

def diagnostics():
 out={}
 def coords(ids):
  x=ids%4092;y=ids//4092
  return (5-y//682)*11+x//372,x%372,y%682
 for arm,rounds in ARMS.items():
  folder=OUT/'diagnostics-v2'/arm;rows=read(folder/'samples.json');rounddata=[[] for _ in range(rounds)]
  for i,row in enumerate(rows):
   meta=row['neighbors'];raw=np.fromfile(folder/f'neighbors-{i:02d}.u32',dtype='<u4').reshape(rounds,meta['sampleCount'],6)
   target=np.arange(meta['sampleCount'],dtype='u4')*meta['sampleStride'];tv,tx,ty=coords(target)
   for r in range(rounds):
    z=raw[r];ids=z&0xffffff;valid=ids!=0xffffff;v,x,y=coords(ids.astype('i8'));win=(z&0x20000000)!=0;own=(z[:,0]&0x80000000)!=0;empty=(z[:,0]&0x40000000)!=0;positive=(z&0x10000000)!=0
    assert np.all(win.sum(1)+own==~empty)
    assert np.all((v[:,:3]==tv[:,None])[valid[:,:3]])
    assert np.all((v[:,3:]!=tv[:,None])[valid[:,3:]]) and np.all((y[:,3:]==ty[:,None])[valid[:,3:]])
    dx=x[:,:3]-tx[:,None];dy=y[:,:3]-ty[:,None];rad=np.hypot(dx,dy);assert np.all(rad[valid[:,:3]]<=10.0001)
    d=dict(targets=len(target),nonempty=int((~empty).sum()),ownWins=int(own.sum()),spatialWins=int(win[:,:3].sum()),angularWins=int(win[:,3:].sum()),spatialValid=int(valid[:,:3].sum()),angularValid=int(valid[:,3:].sum()),spatialPositive=int(positive[:,:3].sum()),angularPositive=int(positive[:,3:].sum()),fewerThanThreeAngular=int((valid[:,3:].sum(1)<3).sum()),spatialSelfHits=int(((ids[:,:3]==target[:,None])&valid[:,:3]).sum()),angularAbsViewDistance=np.bincount(np.abs(v[:,3:]-tv[:,None])[valid[:,3:]].astype(int),minlength=66).tolist(),spatialRadiusMean=float(rad[valid[:,:3]].mean()))
    for j in range(3):
     for k in range(j):assert not np.any((ids[:,3+j]==ids[:,3+k])&valid[:,3+j])
    rounddata[r].append(d)
  agg=[]
  for records in rounddata:
   d={k:sum(v[k] for v in records) for k in ['targets','nonempty','ownWins','spatialWins','angularWins','spatialValid','angularValid','spatialPositive','angularPositive','fewerThanThreeAngular','spatialSelfHits']}
   d['angularAbsViewDistance']=np.sum([v['angularAbsViewDistance'] for v in records],axis=0).tolist()
   d['winnerPercentNonempty']={k:100*d[k]/d['nonempty'] for k in ['ownWins','spatialWins','angularWins']}
   d['validSlotPercent']={k:100*d[k]/(3*d['targets']) for k in ['spatialValid','angularValid']}
   d['positiveWeightPercentOfValid']={k:100*d[k+'Positive']/d[k+'Valid'] for k in ['spatial','angular']}
   agg.append(d)
  out[arm]=agg
 write(A/'neighbor-winners.json',out)
 return out

def report():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 c.core.quality_summary();q=read(A/'quality.json');t=read(OUT/'timings.json');diag=diagnostics();rows=[]
 for arm in ARMS:
  m=q['arms'][arm]['metrics'];ms=t[arm]['medianMs'];rows.append(dict(arm=arm,timeMs=ms,RGBMSE=m['RGB']['MSE'],YMSE=m['Rec709']['MSE'],RGBRMSE=m['RGB']['RMSE'],YRMSE=m['Rec709']['RMSE'],timeRGBMSE=ms*m['RGB']['MSE'],timeYMSE=ms*m['Rec709']['MSE']))
 write(A/'summary.json',dict(rows=rows,quality=q,diagnostics=diag,validation=read(OUT/'validation.json')))
 ref=np.load(A/'cache/reference.npy',mmap_mode='r');sl=np.s_[2046:2728,3720:4092];tiles={'Reference':ref[sl].copy()}
 mask=np.load(c.core.BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092);tiles['Reference'][mask[sl]]=[85,60,20]
 for arm in ARMS:tiles[arm]=rgb(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']))[sl]
 fig,axes=plt.subplots(1,3,figsize=(10,6),layout='constrained')
 for ax,(name,z) in zip(axes,tiles.items()):z=np.maximum(z,0);ax.imshow((z/(1+z))**(1/2.2));ax.set_title(name);ax.axis('off')
 fig.savefig(A/'view32.png',dpi=140);plt.close(fig)
 table=''.join('<tr>'+''.join(f'<td>{v:.6f}</td>' if isinstance(v,float) else f'<td>{v}</td>' for v in row.values())+'</tr>' for row in rows)
 ds=''
 for arm,rs in diag.items():
  for i,d in enumerate(rs):ds+=f'<tr><td>{arm}</td><td>{i+1}</td>'+''.join(f'<td>{d["winnerPercentNonempty"][k]:.2f}%</td>' for k in ['ownWins','spatialWins','angularWins'])+f'<td>{d["fewerThanThreeAngular"]}/{d["targets"]}</td></tr>'
 h=f'''<!doctype html><meta charset="utf-8"><title>Combined SA: 3+3 neighbors</title><style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:30px auto}}td,th{{padding:10px;text-align:right;border-bottom:1px solid #bbb}}img{{max-width:100%}}</style><h1>Diffuse Cornell: combined SA rounds</h1><p>One tree,4092×4092,66 views,18.409167mm/view. Each round merges three same-view disk neighbors (R10) and three pure-EPI neighbors selected without replacement from eight eligible other views. One vs three combined rounds; all six neighbors read the same incoming population. Decoupled shading on, temporal/accumulation/denoising off. Hybrid shift.</p><p>Eight paired seeds; existing32,768spp reference, primary emission excluded. Linear full-quilt RGB and Rec709 errors. Paired95% intervals adjusted for two metrics. Different round counts cost different amounts; time×MSE is an efficiency diagnostic, not an equal-time rendering.</p><table><tr><th>Arm</th><th>ms</th><th>RGB MSE</th><th>Y MSE</th><th>RGB RMSE</th><th>Y RMSE</th><th>ms×RGB MSE</th><th>ms×Y MSE</th></tr>{table}</table><h2>RIS winners by round</h2><p>Two seeds, systematic sample of about32k targets per frame. Percentages exclude zero-weight reservoirs; invalid/background proposals remain in sampling counts. Actual retained-path winners, not RGB contribution shares. Decoupled final shading combines weighted contributions from all candidates. Instrumentation adds no random draws; a diagnostic-on/off image parity check is included.</p><table><tr><th>Arm</th><th>Round</th><th>Own</th><th>Spatial</th><th>Angular</th><th>Fewer than3 angular</th></tr>{ds}</table><img src="view32.png"><p>View32,first seed,common display. <a href="summary.json">All metrics</a> · <a href="neighbor-winners.json">Neighbor diagnostics</a> · <a href="quality.json">Paired statistics</a> · <a href="../validation.json">Validation</a> · <a href="../plan.json">Protocol</a> · <a href="../timings.json">Timing</a></p>'''
 (A/'report.html').write_text(h,encoding='utf8')

def run():
 e=Experiment();c.validate(e);c.core.prepare()
 for arm in ARMS:
  for label,seeds in [('pilot',SEEDS[:1]),('quality',SEEDS[1:])]:
   cfg=e.cfg(arm,'quality',seeds);cfg.update(compactQuality=True,analysisPython=sys.executable);e.launch(label+'/'+arm,cfg)
 if not (OUT/'timings.json').exists():
  for i in range(3):
   for arm in list(ARMS)[::1 if i%2==0 else -1]:e.launch(f'timing/{arm}/{i}',e.cfg(arm,'timing',[]))
  ts={arm:c.base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)]) for arm in ARMS};assert all(v['processMedianCV']<=.05 for v in ts.values());write(OUT/'timings.json',ts)
 e.check_runtime()
 from diagnose_quilt_combined_sa_winners import run as finish_diagnostics
 finish_diagnostics()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--server',action='store_true');args=p.parse_args();bind()
 if args.server:c.core.server()
 else:run()

