"""D:-only diffuse Cornell TS3A3 / TS3, one tree, decoupled, matched-frame PT."""
import argparse,copy,json,shutil,sys,subprocess
from pathlib import Path
import numpy as np
import benchmark_coffee_quilt_tsa3 as b
from single_view_equal_time import read,write,sha,rgb,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
from analyze_quilt_schedules import paired
ROOT=b.ROOT;WORK=b.WORK;HERE=Path(__file__).parent
PRIOR=ROOT/'build/lf-quilt-lambertian-support/20261028/tssa8-motion-1tree'
OUT=None;ARMS=['TS3A3','TS3'];SEEDS=b.SEEDS;PRIMARY=b.PRIMARY;CHECKPOINTS=b.CHECKPOINTS

def cfg(arm,phase,spp=1,seeds=None,small=False,**extra):
 o=copy.deepcopy(read(PRIOR/'reference/pose-061/half0/batch0/settings.json')['options']);reuse=arm in ARMS
 o.update(samplesPerPixel=spp,useReSTIRPT=reuse)
 o['reSTIRPathTracingOptions'].update(useDecoupledShading=True,useTemporalResampling=reuse,sampleDI=True,maxHistoryLength=20,temporalUpdateForDynamicScene=False)
 o['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),neighbors='QuiltEPIDisk' if reuse else 'None',quiltCombinedSA=reuse,quiltPureEPI=False,quiltAngularViewCount=8,quiltViewCount=0,spatialNeighbors=3,angularNeighbors=0,spatialRadius=10.,rounds=2 if arm=='TS3A3' else 1,neighborDiagnosticSamples=16384 if phase=='diagnostics' else 0,measureReuseSuccess=phase=='diagnostics',validateTransport=phase=='validation' and reuse)
 if phase=='emission':
  for k in ['maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces']:o[k]=0
 return dict(arm=arm,phase=phase,options=o,scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092],seeds=SEEDS if seeds is None else seeds,primary=PRIMARY,checkpoints=CHECKPOINTS,firstSeed=SEEDS[0],campaign=str(OUT),controller=str(Path(__file__).resolve()),python=sys.executable,**extra)

def bind():b.OUT=OUT;b.cfg=cfg

def prepare():
 if (OUT/'manifest.json').exists():return
 assert OUT.drive.lower()=='d:' and (OUT/'benchmark-registration.json').exists()
 assert shutil.disk_usage(OUT).free>65*2**30
 deploy=ROOT/'build/windows-ninja-msvc/bin/Release';sources={}
 for folder,dest in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
  for f in (ROOT/folder).glob('*.slang'):
   assert sha(f)==sha(deploy/'shaders'/dest/f.name),f;sources[str(f)]=sha(f)
 shutil.copytree(deploy,OUT/'runtime',ignore=IGNORE)
 material=ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled/runtime/shaders/Rendering/Materials'
 for n in ['StandardMaterial.slang','StandardMaterialInstance.slang']:shutil.copy2(material/n,OUT/'runtime/shaders/Rendering/Materials'/n)
 for n in ['cornell_box.pyscene','calibration.json']:shutil.copy2(PRIOR/n,OUT/n)
 shutil.copy2(HERE/'render_cornell_quilt_ts3.py',OUT/'worker.py')
 p=OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang';s=p.read_text();old='gNeighbors.spatialCount, gNeighbors.angularCount, groups);';assert s.count(old)==1
 p.write_text(s.replace(old,'gRound == 0u ? 3u : 0u, gRound == 0u ? 0u : 3u, groups); // PRIVATE TS3A3: S3 then A3; TS3 stops after round0'))
 plan=dict(scene='Fully Lambertian Cornell, emission-only light [85,60,20]',dimensions=[4092,4092],views=66,spacingMeters=.018409167,arms=ARMS,trees=1,decoupled=True,temporal='One previous same-view nearest-pixel reservoir, FP32 motion, history confidence cap20',spatial='3 neighbors, Falcor disk R10',angular='3 distinct pure-EPI neighbors from8 eligible other views; TS3A3 only',rounds={'TS3A3':2,'TS3':1},trajectory='150frames:0..29 stationary;30..119 translate position+target worldX1mm/frame;120..149 hold90mm. Nominal30Hz, per-frame comparison, no image accumulation/denoising.',seeds=SEEDS,primaryCheckpoints=PRIMARY,reference='Reuse compatible per-pose independent-half Cornell references only after same-seed native PT replay parity; otherwise fresh16384spp. Noise<=1% final MSE; retain raw MSE.',timing='Each reuse arm has independently calibrated largest integer PT spp below its mean moving-frame time, adjacent upper bracket. Three rotated capture-free150frame trajectories per setting, repeated after quality.',statistics='8paired trajectories, six moving checkpoint means per seed. Three comparisons (TS3A3/PT, TS3/PT, TS3A3/TS3), two metrics; Bonferroni6 paired95% intervals. TS3A3/TS3 is not equal time. Report time*MSE separately.',lighting='DI included in reservoir; primary emission separated; RR/NEE/MIS enabled;6bounce limits;Hybrid shifts',storage='All new output/runtime/cache/captures on D; old inputs remain in place. Keep primary captures and first seed transients.',diagnostics='Native counters and source-ID capture only; no RIS-winner instrumentation. Strict transport tolerances unchanged.')
 write(OUT/'plan.json',plan)
 write(OUT/'manifest.json',dict(runtimeHashes=runtime_hashes(OUT/'runtime'),workerSHA256=sha(OUT/'worker.py'),sourceHashes=sources,inputs={n:sha(OUT/n) for n in ['cornell_box.pyscene','calibration.json','plan.json']},controllerSHA256=sha(Path(__file__)),helperSHA256=sha(Path(b.__file__)),privateOverrides=['Sequential S3/A3 selector','Verified emission-only StandardMaterial; nonlight materials PBRTDiffuse']))
 shutil.copy2(__file__,OUT/'controller.py');shutil.copy2(b.__file__,OUT/'controller-helper.py')

def validate():
 if (OUT/'validation.json').exists():return
 result=[]
 for arm in ARMS:
  f=b.launch('validation/'+arm,cfg(arm,'validation',seeds=[713,713],small=True));runs=read(f/'trajectories.json');fail=[]
  for run in runs:
   for r in run['frames']:
    st=r['statistics'];assert st['freshPaths']==st['targets'] and st['reuseCandidateSlots']==3
    assert st['temporalDomains']==0 if r['frame']==0 else st['temporalDomains']>0
    assert st['quiltMotionVectorFormat']=='RG32Float'
    fail.append(dict(frame=r['frame'],counts={k:v for k,v in st.items() if k.endswith('Failures') and v}))
  for x,y in zip(runs[0]['frames'],runs[1]['frames']):assert np.array_equal(rgb(f/x['image']),rgb(f/y['image']))
  result.append(dict(arm=arm,repeatBitwise=True,movingHistory=True,failures=fail,strictPassed=not any(r['counts'] for r in fail)))
 write(OUT/'validation.json',dict(checks=result,provisional=not all(r['strictPassed'] for r in result),tolerancesUnchanged=True))

def rotated(arm,n,label):
 settings=[('reuse',arm,1),('pt','PT',n),('upper','PT',n+1)];data={k:[] for k,_,_ in settings}
 for i in range(3):
  for k,a,spp in settings[i:]+settings[:i]:
   f=b.launch(f'timing/{label}/{k}/{i}',cfg(a,'timing',spp,[810000000+1234567*i]));data[k].append(read(f/'timing.json')['samplesMs'])
 result=dict(spp=n)
 for k,v in data.items():
  means=[float(np.mean(x[30:120])) for x in v];result[k]=dict(ms=float(np.median(means)),CV=float(np.std(means)/np.mean(means)),processMeans=means,perFrameMs=v)
 assert max(result[k]['CV'] for k in data)<.05
 result['bracketPassed']=result['pt']['ms']<=result['reuse']['ms']<result['upper']['ms'];return result

def match():
 p=OUT/'matching-pre.json'
 if p.exists():return read(p)
 matches={}
 for arm in ARMS:
  t=b.timing(arm,1,'search-'+arm,1);q=b.timing('PT',1,'search-PT1',1);n=max(1,int(t['ms']/q['ms']))
  for attempt in range(40):
   x=b.timing('PT',n,f'search-PT{n}',1);y=b.timing('PT',n+1,f'search-PT{n+1}',1)
   if x['ms']<=t['ms']<y['ms']:break
   n+=-1 if x['ms']>t['ms'] else 1
  else:raise RuntimeError('No PT bracket')
  for attempt in range(5):
   r=rotated(arm,n,f'pre-{arm}-{attempt}')
   if r['bracketPassed']:break
   n+=-1 if r['pt']['ms']>r['reuse']['ms'] else 1
  else:raise RuntimeError('Unstable timing match')
  matches[arm]=r;write(OUT/'matching-progress.json',matches)
 write(p,matches);return matches

def references():
 if (OUT/'reference-reuse.json').exists():return
 old=PRIOR/'reference/pose-061/half0/batch0';c=read(old/'settings.json')
 f=b.launch('validation/reference-parity',cfg('PT','reference',128,c['seeds'],poseMM=61))
 a=rgb(f/read(f/'reference.json')['image']);op=old/read(old/'reference.json')['image'];z=rgb(op)
 parity=bool(np.array_equal(a,z));write(OUT/'reference-parity.json',dict(bitwise=parity,MSE=float(np.mean((a.astype('f8')-z)**2)),original=str(op),sha256=sha(op)))
 evidence=[]
 for mm in b.POSES:
  dest=OUT/f'reference/pose-{mm:03d}'
  if parity:
   src=PRIOR/f'reference/pose-{mm:03d}';meta=read(src/'cache.json');assert meta['levelSHA256']==sha(src/'level.json')
   for name,h in meta['cacheHashes'].items():assert sha(src/(name+'.npy'))==h
   dest.mkdir(parents=True,exist_ok=True);shutil.copy2(src/'level.json',dest/'level.json')
   for name in ['mean','noise']:shutil.copy2(src/(name+'.npy'),dest/(name+'.npy'))
   mask=np.load(src/'emitter.npy');em=np.zeros((*mask.shape,3),'f4');em[mask]=[85,60,20];np.save(dest/'emission.npy',em)
   noise=np.load(dest/'noise.npy',mmap_mode='r');yn=0.;rn=0.
   for y in range(0,4092,64):
    n=noise[y:y+64].astype('f8');rn+=np.sum(n*n);yn+=np.sum((n@np.array([.2126,.7152,.0722]))**2)
   info=dict(poseMM=mm,spp=meta['spp'],fingerprint=sha(dest/'level.json'),RGBNoiseMSE=float(rn/(4092**2*3)),YNoiseMSE=float(yn/4092**2),source=str(src),sourceMetadata=meta)
   write(dest/'cache.json',info);evidence.append(info)
  else:evidence.append(b.reference(mm))
 write(OUT/'reference-reuse.json',dict(reused=parity,poses=evidence))

def quality_specs(matches):
 specs={a:1 for a in ARMS}
 for r in matches.values():specs['PT'+str(r['spp'])]=r['spp']
 return specs

def gate(specs):
 rows=[]
 for arm in specs:
  for f in CHECKPOINTS:
   scores=[read(p) for p in (OUT/f'analysis/scores/{arm}').glob(f'*/{f}.json')]
   if not scores:continue
   for k in ['RGB','Rec709']:
    ratio=scores[0][k]['noiseMSE']/np.mean([s[k]['MSE'] for s in scores]);rows.append(dict(arm=arm,frame=f,metric=k,noiseFraction=float(ratio),passed=bool(ratio<=.01)))
 write(OUT/'analysis/reference-gate.json',rows);assert all(r['passed'] for r in rows),'Reference refinement needed; captures preserved'

def quality(matches):
 specs=quality_specs(matches);sources=read(OUT/'quality-sources.json') if (OUT/'quality-sources.json').exists() else {}
 for stage,seeds in [('pilot',SEEDS[:1]),('remaining',SEEDS[1:])]:
  for arm,n in specs.items():
   f=b.launch(f'quality/{stage}/{arm}',cfg(arm,'quality',n,seeds,streamScore=True));sources.setdefault(arm,[])
   if str(f) not in sources[arm]:sources[arm].append(str(f));write(OUT/'quality-sources.json',sources)
  gate(specs)

def diagnostics():
 rt=OUT/'diagnostic-runtime';meta=OUT/'diagnostic-runtime-manifest.json'
 if not meta.exists():
  shutil.copytree(OUT/'runtime',rt,ignore=IGNORE)
  worker=(OUT/'worker.py').read_text().replace("if cfg['phase'] in ['quality','validation']:","if cfg['phase'] in ['quality','validation'] or (cfg['phase']=='diagnostics' and frame==90):")
  (OUT/'diagnostic-worker.py').write_text(worker)
  write(meta,dict(runtimeHashes=runtime_hashes(rt),workerSHA256=sha(OUT/'diagnostic-worker.py'),note='Same renderer shaders as quality; native ID/counter diagnostics only, no winner hook.'))
 result=[]
 for arm in ARMS:
  # Native, unmodified ID diagnostics; avoid the winner hook that perturbed temporal histories.
  c=cfg(arm,'diagnostics',1,SEEDS[:1]);f=b.launch('diagnostics/'+arm,c);frames=read(f/'trajectories.json')[0]['frames'];r=next(r for r in frames if r['frame']==90)
  q=read(OUT/f'analysis/scores/{arm}/{SEEDS[0]}/90.json');x=rgb(f/r['image']);y=rgb(q['path']);assert np.array_equal(x,y)
  probes=[]
  def coords(ids):return (5-ids//4092//682)*11+ids%4092//372,ids%4092%372,ids//4092%682
  for frame in frames:
   if 'neighbors' not in frame:continue
   m=frame['neighbors'];ids=np.fromfile(m['path'],dtype='u4').astype('i8').reshape(c['options']['lightFieldOptions']['rounds'],m['sampleCount'],3);valid=ids!=0xffffffff
   target=np.arange(m['sampleCount'])*m['sampleStride'];tv,tx,ty=coords(target);v,x,y=coords(ids);rad=np.hypot(x[0]-tx[:,None],y[0]-ty[:,None]);assert np.all((v[0]==tv[:,None])[valid[0]]) and np.all(rad[valid[0]]<=10)
   d=dict(frame=frame['frame'],spatialValidFraction=float(valid[0].mean()),statistics=frame['statistics'])
   if arm=='TS3A3':
    assert np.all((v[1]!=tv[:,None])[valid[1]]) and np.all((y[1]==ty[:,None])[valid[1]])
    assert all(not np.any((ids[1,:,j]==ids[1,:,k])&valid[1,:,j]) for j in range(3) for k in range(j))
    d.update(angularValidFraction=float(valid[1].mean()),fewerThanThreeAngular=int((valid[1].sum(1)<3).sum()))
   probes.append(d)
  result.append(dict(arm=arm,nativeDiagnosticFlagsBitwise=True,probes=probes))
 write(OUT/'analysis/diagnostics.json',result)

def report(matches):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 specs=quality_specs(matches);values={};rows=[]
 for arm,n in specs.items():
  values[arm]={k:[float(np.mean([read(OUT/f'analysis/scores/{arm}/{s}/{f}.json')[k]['MSE'] for f in PRIMARY])) for s in SEEDS] for k in ['RGB','Rec709']}
  ts=[v['pt']['ms'] for v in matches.values() if v['spp']==n] if arm not in ARMS else [matches[arm]['reuse']['ms']]
  ms=float(np.mean(ts));r=dict(arm=arm,ms=ms,spp=n)
  for k in ['RGB','Rec709']:
   mse=float(np.mean(values[arm][k]));r[k]=dict(MSE=mse,RMSE=mse**.5,timeMSE=ms*mse)
  rows.append(r)
 comparisons={}
 for a,z in [(a,'PT'+str(matches[a]['spp'])) for a in ARMS]+[('TS3A3','TS3')]:comparisons[a+'/'+z]={k:paired(values[a][k],values[z][k],contrasts=6) for k in ['RGB','Rec709']}
 summary=dict(rows=rows,comparisons=comparisons,perSeed=values,matching=matches,validation=read(OUT/'validation.json'),referenceGate=read(OUT/'analysis/reference-gate.json'));write(OUT/'analysis/summary.json',summary)
 view=32;ys=slice((5-view//11)*682,(6-view//11)*682);xs=slice((view%11)*372,(view%11+1)*372)
 images=[np.load(OUT/'reference/pose-061/mean.npy',mmap_mode='r')[ys,xs].copy()];names=['Reference']
 for arm in specs:images.append(rgb(read(OUT/f'analysis/scores/{arm}/{SEEDS[0]}/90.json')['path'])[ys,xs]);names.append(arm)
 fig,axes=plt.subplots(1,len(images),figsize=(3.2*len(images),6))
 for ax,x,n in zip(axes,images,names):ax.imshow((x/(1+x))**(1/2.2));ax.set_title(n);ax.axis('off')
 fig.tight_layout();fig.savefig(OUT/'analysis/view32-frame90.png',dpi=140);plt.close(fig)
 import html
 table=''.join('<tr><td>{}</td><td>{:.3f}</td><td>{:.7f}</td><td>{:.7f}</td><td>{:.6f}</td><td>{:.6f}</td></tr>'.format(r['arm'],r['ms'],r['RGB']['MSE'],r['Rec709']['MSE'],r['RGB']['timeMSE'],r['Rec709']['timeMSE']) for r in rows)
 doc='<!doctype html><meta charset="utf-8"><title>Diffuse Cornell TS3A3 and TS3</title><style>body{font:17px system-ui;max-width:1250px;margin:40px auto}td,th{padding:10px;border-bottom:1px solid #ccc}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Diffuse Cornell: temporal S3A3 and S3 versus matched PT</h1>'
 doc+='<p>4092×4092 quilt,66 views,18.409167mm/view. Fully Lambertian reflectors, emission-only light. One fresh tree, decoupled shading on, DI included, primary emission separated. T: one reprojected same-view previous reservoir (confidence cap20); S3: three Falcor-disk neighbors,R10; A3: three distinct EPI neighbors from8 eligible other views. Six bounces,RR/NEE/MIS,Hybrid shifts.</p>'
 doc+='<p>150-frame camera sequence:30 stationary,90 moving1mm/frame along worldX,30 stationary. No image accumulation or denoising. Each arm has its own matched PT sample count; TS3A3 and TS3 themselves have different costs. Times are medians of three process means over frames30–119, capture-free, including camera update/render/GPU fence. PT successor exceeds each budget. Eight paired independent trajectories; error averages frames45,60,75,90,105,119 within each seed. Full-quilt linear HDR RGB and Rec.709 luminance MSE; reference noise retained and checked below1%.</p>'
 doc+='<p><b>'+('Provisional: strict transport checks failed; tolerances unchanged.' if summary['validation']['provisional'] else 'Reduced-resolution strict transport, moving-history and repeated-trajectory checks passed.')+'</b></p>'
 doc+='<p>Each schedule stores its final reservoir as temporal history. The TS3A3/TS3 comparison therefore includes the angular pass and its effect on subsequent history. It does not isolate temporal reuse against a temporal-off control.</p>'
 doc+='<table><tr><th>Method</th><th>ms/frame</th><th>RGB MSE</th><th>Y MSE</th><th>ms×RGB MSE</th><th>ms×Y MSE</th></tr>'+table+'</table><img src="view32-frame90.png"><p>View32, frame90, first seed; common display mapping (RGB/(1+RGB))^(1/2.2).</p>'
 doc+='<p>Paired differences (negative favors first method),95% intervals adjusted for six contrasts. TS3A3/TS3 is a fixed-one-tree comparison, not equal time.</p><pre>'+html.escape(json.dumps(comparisons,indent=2))+'</pre>'
 doc+='<p><a href="summary.json">Results</a> · <a href="../plan.json">Protocol</a> · <a href="../manifest.json">Provenance</a> · <a href="../reference-parity.json">Reference compatibility</a> · <a href="../validation.json">Validation</a> · <a href="diagnostics.json">Diagnostic parity</a></p>'
 (OUT/'analysis/report.html').write_text(doc,encoding='utf-8');return summary

def run():
 prepare();write(OUT/'execution-provenance.json',dict(controllerSHA256=sha(Path(__file__)),helperSHA256=sha(Path(b.__file__)),note='Timing/validation controller and final controller retained separately; diagnostic collection uses native shaders without winner hooks.'));shutil.copy2(__file__,OUT/'controller-final.py')
 validate();matches=match();references();quality(matches);diagnostics()
 post={}
 for a in ARMS:
  p=OUT/f'post-{a}.json';r=read(p) if p.exists() else rotated(a,matches[a]['spp'],'post-'+a);write(p,r);assert r['bracketPassed'],'Post timing bracket changed; preserve results for rematching';post[a]=r
 write(OUT/'matching-post.json',post);s=report(post)
 write(OUT/'completion.json',dict(complete=True,seeds=8,provisional=s['validation']['provisional'],report=str(OUT/'analysis/report.html')))
 subprocess.run([sys.executable,str(WORK/'benchmarks/manage.py'),'refresh'],cwd=WORK,check=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--phase',choices=['all','prepare','timing','serve'],default='all');a=p.parse_args();OUT=Path(a.out).resolve();bind()
 if a.phase=='serve':b.serve()
 elif a.phase=='all':run()
 else:
  prepare();validate()
  if a.phase=='timing':match()
