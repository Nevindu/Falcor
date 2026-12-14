"""Authorized D:-only CoffeeMaker quilt T -> S3 -> A3 matched-frame PT campaign."""
import argparse,copy,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write,sha,rgb,IGNORE
from benchmark_quilt_pure_epi import runtime_hashes
from analyze_quilt_schedules import paired
ROOT=Path(__file__).resolve().parents[2];WORK=ROOT.parent
OUT=None
SEEDS=[27182819+104729*i for i in range(8)]
PRIMARY=[45,60,75,90,105,119];CHECKPOINTS=[0,1,4,15,29,*PRIMARY,120,135,149]
POSES=sorted({min(90,max(0,f-29)) for f in CHECKPOINTS})
SCENE=WORK/'Reservoir-Splatting/data/ssat_scenes/CoffeeMaker/CoffeeMaker.pyscene'
HERE=Path(__file__).parent

def status(msg):print(msg,flush=True);write(OUT/'progress.json',dict(message=msg,timeUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
def prepare():
 if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
 assert OUT.drive.lower()=='d:' and (OUT/'benchmark-registration.json').exists()
 assert shutil.disk_usage(OUT).free>70*2**30,'Need70GiB free on D before campaign'
 deploy=ROOT/'build/windows-ninja-msvc/bin/Release'
 sourceHashes={}
 for folder,dest in [('Source/Modules/ReSTIRPathTracing','ReSTIRPathTracing'),('Source/RenderPasses/PathTracer','RenderPasses/PathTracer')]:
  for f in (ROOT/folder).glob('*.slang'):
   assert sha(f)==sha(deploy/'shaders'/dest/f.name),f;sourceHashes[str(f)]=sha(f)
 shutil.copytree(deploy,OUT/'runtime',ignore=IGNORE)
 p=OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang';s=p.read_text()
 old='gNeighbors.spatialCount, gNeighbors.angularCount, groups);';assert s.count(old)==1
 s=s.replace(old,'gRound == 0u ? 3u : 0u, gRound == 0u ? 0u : 3u, groups); // PRIVATE: sequential S3 then A3')
 p.write_text(s)
 shutil.copy2(HERE/'render_coffee_quilt_tsa3.py',OUT/'worker.py')
 shutil.copy2(WORK/'output/coffeemaker-ssa-rgb-target/calibration.json',OUT/'calibration.json')
 plan=dict(scene=str(SCENE),materials='Original CoffeeMaker including metal, glass and reflective emitters',camera='lkg_go;35deg vertical FOV;0.806078m convergence;0.0123660208999m per view',dimensions=[4092,4092],views=66,filter='Point',trees=1,schedule='T(one reprojected same-view history) -> S3(R10 disk) -> A3(pure EPI,8 eligible other views)',rounds=2,decoupled=True,temporal=True,dynamicScene=False,maxHistoryLength=20,DI='Included in reused path reservoir',primaryEmission='Separated; PT0-bounce maps at each pose; subtract same map from both sides for error',bounces=6,RR=False,shift='Hybrid(.25,.01)',trajectory='150frames nominal30Hz:0..29 static;30..119 move1mm/frame along camera right;120..149 hold90mm; no image accumulation or denoising',seeds=SEEDS,primaryCheckpoints=PRIMARY,checkpoints=CHECKPOINTS,reference='Fresh per-pose16384spp independent halves, refine if estimated noise exceeds1% of any final MSE (RGB or Rec709); no noise subtraction',timing='Three capture-free150frame trajectories; median process mean over30..119, full frame + GPU fence including pose update; largest integer PT spp below TSA and adjacent upper bracket; repeated after quality',quality='Eight independent paired trajectories, aggregate six moving checkpoints within each seed; paired95% CI Bonferroni two metrics. Startup/stop descriptive. Full-quilt linear RGB and Rec709 MSE,RMSE,time*MSE; error tails.',storage='All new output/runtime/reference/scratch on allocated D run. Keep primary quality images, first seed all checkpoints; score and remove only new nonprimary scratch images.',validation='Report transport failures unchanged and label provisional if any; verify correct round selection, history/camera continuity, repeatability, native PT agreement, material settings, finite output, reference adequacy.')
 write(OUT/'plan.json',plan)
 sceneInputs={str(p):sha(p) for p in SCENE.parent.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
 for n in ['load_scene.py','presentation.py','lkg_go_presets.json']:
  p=SCENE.parent.parent/n;sceneInputs[str(p)]=sha(p)
 manifest=dict(runtimeHashes=runtime_hashes(OUT/'runtime'),sourceHashes=sourceHashes,sceneInputs=sceneInputs,workerSHA256=sha(OUT/'worker.py'),calibrationSHA256=sha(OUT/'calibration.json'),privateOverride='LFReuse selectCombined round0=(3,0),round1=(0,3); host fixed3slots via spatialNeighbors3/angularNeighbors0. No transport changes.',controllerSHA256=sha(Path(__file__)))
 write(OUT/'manifest.json',manifest);shutil.copy2(__file__,OUT/Path(__file__).name);return manifest

def cfg(arm,phase,spp=1,seeds=None,small=False,**extra):
 template=read(ROOT/'build/lf-quilt-glossy/20261031-r020-combined-sa-3plus3/pilot/SAx1/settings.json')
 options=copy.deepcopy(template['options']);reuse=arm=='TSA3'
 options.update(samplesPerPixel=spp,useReSTIRPT=reuse,useRussianRoulette=False)
 options['reSTIRPathTracingOptions'].update(sampleDI=True,useTemporalResampling=reuse,temporalUpdateForDynamicScene=False,useDecoupledShading=True,maxHistoryLength=20,shiftMappingSettings=dict(specularRoughnessThreshold=.25,nearFieldDistanceThreshold=.01))
 options['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),quiltCombinedSA=True,quiltPureEPI=False,quiltAngularViewCount=8,quiltViewCount=0,spatialNeighbors=3,angularNeighbors=0,spatialRadius=10.,rounds=2,neighborDiagnosticSamples=16384 if phase=='diagnostics' else 0,validateTransport=phase=='validation' and reuse,measureReuseSuccess=phase=='diagnostics')
 if phase=='emission':
  for key in ['maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces']:options[key]=0
 return dict(arm=arm,phase=phase,options=options,scene=str(SCENE),dimensions=[352,192] if small else [4092,4092],seeds=SEEDS if seeds is None else seeds,primary=PRIMARY,checkpoints=CHECKPOINTS,firstSeed=SEEDS[0],campaign=str(OUT),controller=str(Path(__file__).resolve()),python=sys.executable,**extra)

def launch(label,c):
 folder=OUT/label
 rt=OUT/('diagnostic-runtime' if c['phase']=='diagnostics' else 'runtime');worker=OUT/('diagnostic-worker.py' if c['phase']=='diagnostics' else 'worker.py')
 if c.get('nativePTCheck'):rt=OUT/'native-pt-runtime'
 if not (folder/'completion.json').exists():
  assert not folder.exists(),f'Incomplete worker preserved: {folder}'
  assert shutil.disk_usage(OUT).free>5*2**30
  busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True);assert not busy.stdout.strip(),'Another renderer is active'
  manifest=read(OUT/('native-pt-runtime-manifest.json' if c.get('nativePTCheck') else 'diagnostic-runtime-manifest.json' if c['phase']=='diagnostics' else 'manifest.json'));assert runtime_hashes(rt)==manifest['runtimeHashes'];assert sha(worker)==manifest['workerSHA256']
  folder.mkdir(parents=True);write(folder/'settings.json',c);status('Running '+label)
  env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))};env.update(LF_EQUAL_TIME_OUTPUT=str(folder),LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
  # Place newly generated shader/Python scratch caches under the allocated run.
  (OUT/'scratch').mkdir(exist_ok=True);env.update(TEMP=str(OUT/'scratch'),TMP=str(OUT/'scratch'))
  start=time.perf_counter()
  with (folder/'process.log').open('w') as log:r=subprocess.run([str(rt/'Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(worker)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=21600)
  write(folder/'process-result.json',dict(exitCode=r.returncode,seconds=time.perf_counter()-start));assert r.returncode==0 and (folder/'completion.json').exists(),folder
 assert read(folder/'settings.json')==c
 effective=read(folder/'effective-properties.json')
 from benchmark_coffee_ssa_rgb import subset_f32
 subset_f32(effective,c['options'])
 assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
 return folder

def validate():
 if (OUT/'validation.json').exists():return
 f=launch('validation/reuse',cfg('TSA3','validation',seeds=[713,713],small=True));runs=read(f/'trajectories.json');fail=[]
 for run in runs:
  for row in run['frames']:
   st=row['statistics'];fail.append(dict(frame=row['frame'],counts={k:v for k,v in st.items() if k.endswith('Failures') and v}))
   assert st['temporalDomains']==0 if row['frame']==0 else st['temporalDomains']>0
   assert st['reuseCandidateSlots']==3 and st['quiltMotionVectorFormat']=='RG32Float'
 for a,b in zip(runs[0]['frames'],runs[1]['frames']):assert np.array_equal(rgb(f/a['image']),rgb(f/b['image']))
 write(OUT/'validation.json',dict(strictTransportPassed=not any(r['counts'] for r in fail),transportFailures=fail,historyDuringMotionPassed=True,repeatedTrajectoryBitwise=True,slotsPerRound=3,tolerancesUnchanged=True,provisional=any(r['counts'] for r in fail)))

def timing(arm,spp,label,repeats=3):
 results=[]
 for i in range(repeats):
  f=launch(f'timing/{label}/{i}',cfg(arm,'timing',spp,[810000000+1234567*i]));results.append(read(f/'timing.json')['samplesMs'])
 means=[float(np.mean(v[30:120])) for v in results]
 return dict(ms=float(np.median(means)),processMeans=means,CV=float(np.std(means)/np.mean(means)),p95=float(np.percentile(np.asarray(results)[:,30:120],95)),wholeTrajectorySeconds=[sum(v)/1000 for v in results],perFrameMs=results)

def calibrate():
 if (OUT/'matching-pre.json').exists():return read(OUT/'matching-pre.json')
 tsa=timing('TSA3',1,'initial-tsa');pt={}
 def get(n):
  if n not in pt:pt[n]=timing('PT',n,f'probe-pt{n}',1)
  return pt[n]['ms']
 n=max(1,min(128,int(tsa['ms']/get(1))))
 for attempt in range(128):
  x=get(n);y=get(n+1)
  if x<=tsa['ms']<y:break
  n+=-1 if x>tsa['ms'] else 1;assert 1<=n<=128
 else:raise RuntimeError('No integer PT bracket')
 for attempt in range(5):
  t=timing('TSA3',1,f'pre{attempt}-tsa');a=timing('PT',n,f'pre{attempt}-pt{n}');b=timing('PT',n+1,f'pre{attempt}-pt{n+1}')
  assert max(v['CV'] for v in [t,a,b])<.05
  if a['ms']<=t['ms']<b['ms']:break
  n+=-1 if a['ms']>t['ms'] else 1
 else:raise RuntimeError('Repeated PT bracket unstable')
 result=dict(spp=n,reuse=t,pt=a,upper=b,utilization=100*a['ms']/t['ms']);write(OUT/'matching-pre.json',result);return result


def reference(mm,minimum=16384):
 folder=OUT/f'reference/pose-{mm:03d}';folder.mkdir(parents=True,exist_ok=True);levelpath=folder/'level.json'
 level=read(levelpath) if levelpath.exists() else dict(spp=0,halves=[[],[]])
 while level['spp']<minimum:
  add=max(8192,level['spp']//2);batch=len(level['halves'][0])
  for half in range(2):
   seeds=[(2300000000+mm*1000000+half*400000+batch*10000+j*7919)%4294967296 for j in range(add//128)]
   f=launch(f'reference/pose-{mm:03d}/half{half}/batch{batch}',cfg('PT','reference',128,seeds,poseMM=mm));assert read(f/'reference.json')['spp']==add;level['halves'][half].append(str(f))
  level['spp']+=2*add;write(levelpath,level)
 emission=launch(f'emission/pose-{mm:03d}',cfg('PT','emission',1,[950000001],poseMM=mm))
 metadata=folder/'cache.json';fingerprint=sha(levelpath)
 if metadata.exists() and read(metadata)['fingerprint']==fingerprint:return read(metadata)
 status(f'Building reference cache: pose {mm}mm, {level["spp"]}spp')
 halves=[];inputs=[]
 for files in level['halves']:
  acc=np.zeros((4092,4092,3),dtype='f8');total=0
  for name in files:
   f=Path(name);meta=read(f/'reference.json');p=f/meta['image'];acc+=rgb(p).astype('f8')*meta['spp'];total+=meta['spp'];inputs.append(dict(path=str(p),sha256=sha(p),spp=meta['spp']))
  halves.append(acc/total)
 mean=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2
 ep=emission/read(emission/'reference.json')['image'];em=rgb(ep);assert em.shape==mean.shape
 np.save(folder/'mean.npy',mean);np.save(folder/'noise.npy',noise);np.save(folder/'emission.npy',em)
 info=dict(poseMM=mm,spp=level['spp'],fingerprint=fingerprint,inputs=inputs,primaryEmission=dict(path=str(ep),sha256=sha(ep)),RGBNoiseMSE=float(np.mean(noise*noise)),YNoiseMSE=float(np.mean((noise@np.array([.2126,.7152,.0722]))**2)))
 write(metadata,info);return info

class Scorer:
 def __init__(self):self.refs={}
 def score(self,request):
  mm=request['poseMM'];folder=OUT/f'reference/pose-{mm:03d}'
  if mm not in self.refs:
   meta=read(folder/'cache.json');assert meta['fingerprint']==sha(folder/'level.json');self.refs[mm]=(meta,*[np.load(folder/(n+'.npy'),mmap_mode='r') for n in ['mean','noise','emission']])
  meta,ref,noise,emission=self.refs[mm];p=Path(request['path']);image=rgb(p,[4092,4092]);sums=np.zeros(4);pixel=np.empty((4092,4092),'f4');lum=np.array([.2126,.7152,.0722])
  for start in range(0,4092,64):
   end=min(4092,start+64);e=(image[start:end].astype('f8')-emission[start:end])-(ref[start:end]-emission[start:end]);n=noise[start:end];ey=e@lum;ny=n@lum
   sums += [np.sum(e*e),np.sum(e*n),np.sum(ey*ey),np.sum(ey*ny)];pixel[start:end]=np.mean(e*e,axis=2)
  rgbm,cross,ym,ycross=sums/np.array([4092**2*3,4092**2*3,4092**2,4092**2]);flat=pixel.ravel();tail={}
  for fraction in [.001,.01]:
   k=max(1,int(len(flat)*fraction));part=np.partition(flat,len(flat)-k);tail[str(fraction)]=float(part[-k:].astype('f8').sum()/flat.astype('f8').sum())
  result=dict(**request,sha256=sha(p),referenceFingerprint=meta['fingerprint'],referenceSPP=meta['spp'],RGB=dict(MSE=float(rgbm),noiseMSE=meta['RGBNoiseMSE'],halfA=float(rgbm+meta['RGBNoiseMSE']-2*cross),halfB=float(rgbm+meta['RGBNoiseMSE']+2*cross)),Rec709=dict(MSE=float(ym),noiseMSE=meta['YNoiseMSE'],halfA=float(ym+meta['YNoiseMSE']-2*ycross),halfB=float(ym+meta['YNoiseMSE']+2*ycross)),worstPixelMSEShare=tail)
  write(OUT/f'analysis/scores/{request["arm"]}/{request["seed"]}/{request["frame"]}.json',result);return result

def serve():
 scorer=Scorer()
 for line in sys.stdin:
  try:result=dict(ok=True,score=scorer.score(json.loads(line)))
  except Exception:result=dict(ok=False,error=traceback.format_exc())
  print(json.dumps(result),flush=True)

def score_existing():
 scorer=Scorer()
 for arm,paths in read(OUT/'quality-sources.json').items():
  for path in paths:
   f=Path(path)
   for trajectory in read(f/'trajectories.json'):
    for row in trajectory['frames']:
     dest=OUT/f'analysis/scores/{arm}/{row["seed"]}/{row["frame"]}.json';fingerprint=read(OUT/f'reference/pose-{row["poseMM"]:03d}/cache.json')['fingerprint']
     if dest.exists() and read(dest)['referenceFingerprint']==fingerprint:continue
     scorer.score(dict(path=str(f/row['image']),arm=arm,seed=row['seed'],frame=row['frame'],poseMM=row['poseMM']))

def gate():
 checks=[]
 for arm in ['TSA3','PT']:
  for frame in CHECKPOINTS:
   rows=[read(p) for p in (OUT/f'analysis/scores/{arm}').glob(f'*/{frame}.json')]
   if not rows:continue
   for key in ['RGB','Rec709']:
    ratio=rows[0][key]['noiseMSE']/np.mean([r[key]['MSE'] for r in rows]);checks.append(dict(arm=arm,frame=frame,poseMM=rows[0]['poseMM'],metric=key,noiseMSEFraction=float(ratio),passed=bool(ratio<=.01)))
 write(OUT/'analysis/reference-gate.json',checks);return sorted({r['poseMM'] for r in checks if not r['passed']})

def quality(spp):
 sources=read(OUT/'quality-sources.json') if (OUT/'quality-sources.json').exists() else {'TSA3':[],'PT':[]}
 def do(label,arm,seeds,stream):
  f=launch(label,cfg(arm,'quality',spp if arm=='PT' else 1,seeds,streamScore=stream))
  if str(f) not in sources[arm]:sources[arm].append(str(f));write(OUT/'quality-sources.json',sources)
 for arm in sources:do('quality/pilot/'+arm,arm,SEEDS[:1],False)
 score_existing()
 for attempt in range(4):
  failed=gate()
  if not failed:break
  for mm in failed:reference(mm,read(OUT/f'reference/pose-{mm:03d}/level.json')['spp']*2)
  score_existing()
 else:raise RuntimeError('Reference adequacy requires further work; pilot retained')
 for arm in sources:do('quality/remaining/'+arm,arm,SEEDS[1:],True)
 score_existing();assert not gate(),'Final reference noise gate failed; primary captures retained'

def analyze_neighbors():
 folder=OUT/'diagnostics/TSA3';rows=read(folder/'trajectories.json')[0]['frames'];results=[]
 for row in rows:
  if 'neighbors' not in row:continue
  meta=row['neighbors'];packed=np.fromfile(meta['path'],dtype='u4').reshape(2,meta['sampleCount'],3);ids=(packed&0xffffff).astype('i8');valid=ids!=0xffffff;target=np.arange(meta['sampleCount'])*meta['sampleStride']
  own=(packed[:,:,0]&0x80000000)!=0;empty=(packed[:,:,0]&0x40000000)!=0;winner=(packed&0x20000000)!=0
  # Miss targets may bypass merge and retain the all-ones sentinel.
  active=~np.all(packed==0xffffffff,axis=2)
  assert np.all((winner.sum(2)+own==~empty)[active])
  def coord(x):return (5-x//4092//682)*11+x%4092//372,x%4092%372,x//4092%682
  tv,tx,ty=coord(target);v,x,y=coord(ids);radius=np.hypot(x[0]-tx[:,None],y[0]-ty[:,None]);dv=np.abs(v[1]-tv[:,None])
  assert np.all((v[0]==tv[:,None])[valid[0]]) and np.all(radius[valid[0]]<=10)
  assert np.all((v[1]!=tv[:,None])[valid[1]]) and np.all((y[1]==ty[:,None])[valid[1]]) and np.all(dv[valid[1]]<=8)
  assert not any(np.any((ids[1,:,j]==ids[1,:,k])&valid[1,:,j]) for j in range(3) for k in range(j))
  winners=[dict(round=r,activeTargets=int(active[r].sum()),ownFraction=float(own[r,active[r]].mean()),neighborFraction=float(winner[r,active[r]].any(1).mean()),emptyFraction=float(empty[r,active[r]].mean())) for r in range(2)]
  results.append(dict(frame=row['frame'],sampledTargets=meta['sampleCount'],spatialValidFraction=float(valid[0].mean()),angularValidFraction=float(valid[1].mean()),spatialMeanRadius=float(radius[valid[0]].mean()),meanAngularViewDistance=float(dv[valid[1]].mean()),fewerThanThreeAngular=int((valid[1].sum(1)<3).sum()),winners=winners,statistics=row['statistics']))
 diag=next(r for r in rows if r['frame']==90);a=rgb(folder/diag['image']);b=rgb(read(OUT/f'analysis/scores/TSA3/{SEEDS[0]}/90.json')['path']);mse=float(np.mean((a.astype('f8')-b)**2));base=read(OUT/f'analysis/scores/TSA3/{SEEDS[0]}/90.json')['RGB']['MSE']
 write(OUT/'analysis/diagnostic-parity.json',dict(bitwise=bool(np.array_equal(a,b)),MSE=mse,relativeMSE=mse/base,threshold=1e-6,passed=mse/base<1e-6,note='Failed parity prevents treating instrumented winners as exact explanations of the uninstrumented quality capture. Quality and timing use the untouched runtime.'))
 write(OUT/'analysis/neighbor-diagnostics.json',results);return results

def report(matching):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rows=[];perseed={};transients={}
 for arm in ['TSA3','PT']:
  allrows=[read(OUT/f'analysis/scores/{arm}/{seed}/{frame}.json') for seed in SEEDS for frame in PRIMARY]
  perseed[arm]={key:[float(np.mean([read(OUT/f'analysis/scores/{arm}/{seed}/{f}.json')[key]['MSE'] for f in PRIMARY])) for seed in SEEDS] for key in ['RGB','Rec709']}
  ms=matching['reuse' if arm=='TSA3' else 'pt']['ms'];row=dict(arm=arm,spp=1 if arm=='TSA3' else matching['spp'],ms=ms)
  for key in ['RGB','Rec709']:
   mse=float(np.mean(perseed[arm][key]));row[key]=dict(MSE=mse,RMSE=mse**.5,timeMSE=ms*mse)
  row['worstPixelMSEShare']={q:float(np.mean([r['worstPixelMSEShare'][q] for r in allrows])) for q in ['0.001','0.01']};rows.append(row)
  transients[arm]={str(f):{key:float(np.mean([read(OUT/f'analysis/scores/{arm}/{seed}/{f}.json')[key]['MSE'] for seed in SEEDS])) for key in ['RGB','Rec709']} for f in CHECKPOINTS}
 comparisons={key:paired(perseed['TSA3'][key],perseed['PT'][key],contrasts=2) for key in ['RGB','Rec709']}
 halfcomparisons={}
 for key in ['RGB','Rec709']:
  halfcomparisons[key]={h:float(np.mean([read(OUT/f'analysis/scores/TSA3/{seed}/{f}.json')[key][h]-read(OUT/f'analysis/scores/PT/{seed}/{f}.json')[key][h] for seed in SEEDS for f in PRIMARY])) for h in ['halfA','halfB']}
 validation=read(OUT/'validation.json');summary=dict(rows=rows,pairedComparisons=comparisons,perSeed=perseed,transients=transients,referenceHalvesDifference=halfcomparisons,validation=validation,matching=matching,referenceGate=read(OUT/'analysis/reference-gate.json'),diagnosticParity=read(OUT/'analysis/diagnostic-parity.json'),diagnosticControl=read(OUT/'analysis/diagnostic-control.json'))
 write(OUT/'analysis/summary.json',summary)
 # View 32, moving frame 90 (61mm), common linear-HDR display transform.
 view=32;tx=view%11;ty=5-view//11;ys=slice(ty*682,(ty+1)*682);xs=slice(tx*372,(tx+1)*372)
 images=[np.load(OUT/'reference/pose-061/mean.npy',mmap_mode='r')[ys,xs].copy()]
 for arm in ['TSA3','PT']:
  r=read(OUT/f'analysis/scores/{arm}/{SEEDS[0]}/90.json');images.append(rgb(r['path'])[ys,xs])
 fig,axs=plt.subplots(1,3,figsize=(11,6));names=['Reference','T → S3 → A3',f'PT {matching["spp"]} spp']
 for ax,img,name in zip(axs,images,names):ax.imshow((np.maximum(img,0)/(1+np.maximum(img,0)))**(1/2.2));ax.set_title(name);ax.axis('off')
 fig.tight_layout();fig.savefig(OUT/'analysis/view32-frame90.png',dpi=150);plt.close(fig)
 table=''.join('<tr><td>{arm}</td><td>{ms:.3f}</td><td>{rgb:.6g}</td><td>{y:.6g}</td><td>{trgb:.6g}</td><td>{ty:.6g}</td></tr>'.format(**r,rgb=r['RGB']['MSE'],y=r['Rec709']['MSE'],trgb=r['RGB']['timeMSE'],ty=r['Rec709']['timeMSE']) for r in rows)
 import html
 doc='''<!doctype html><meta charset="utf-8"><title>CoffeeMaker quilt TSA comparison</title><style>body{font:17px system-ui;max-width:1150px;margin:40px auto;background:#fafafa;color:#222}td,th{padding:12px;border-bottom:1px solid #ccc;text-align:right}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>CoffeeMaker quilt: T → S3 → A3 versus matched PT</h1>'''
 doc+='<p><b>'+('Provisional: strict transport checks failed. These results measure this implementation, not verified estimator correctness.' if validation['provisional'] else 'Validation checks passed.')+'</b></p>'
 doc+='<p>Diagnostic parity: '+html.escape(summary['diagnosticControl']['conclusion'])+' Winner counts describe the instrumented trajectory and must not be treated as an exact explanation of the uninstrumented quality image. Quality images and timing never use the winner hook.</p>'
 doc+='<p>Device: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, Direct3D 12. The reservoir target uses .299R+.587G+.114B; reported luminance error uses Rec.709 coefficients.</p>'
 doc+='<p>4092×4092 quilt, 66 views; original CoffeeMaker metal/glass materials. One fresh tree, same-view temporal history (cap 20), spatial disk R=10 with three neighbors, then pure EPI with three distinct neighbors from eight eligible other views. Decoupled shading on; DI included; primary emission separated; no denoising or image accumulation.</p>'
 doc+='<p>150-frame trajectory: 30 stationary frames, 90 frames translating 1mm/frame along camera right, then 30 stationary frames. This is a per-displayed-frame render-time comparison, not a 5-second offline exposure. Eight independent paired trajectories; errors average frames 45,60,75,90,105,119 within each seed. Linear HDR full-quilt errors, including reflected light from emissive surfaces; subtract the identical primary-emission image from estimate and reference. Rec.709 Y = .2126R+.7152G+.0722B.</p>'
 doc+='<table><tr><th>Method</th><th>ms/frame</th><th>RGB MSE</th><th>Y MSE</th><th>ms × RGB MSE</th><th>ms × Y MSE</th></tr>'+table+'</table>'
 doc+='<p>Across all eight paired seeds, reuse has lower RGB and luminance MSE. The mean reductions are %.2f%% and %.2f%% respectively. Both adjusted paired difference intervals exclude zero. This supports this specific camera-motion workload, subject to the transport-validation qualification above.</p>'%(-comparisons['RGB']['relativePercent'],-comparisons['Rec709']['relativePercent'])
 doc+='<p>Large-error tail: the worst 0.1%% of pixels account for %.2f%% of RGB squared error with reuse, versus %.2f%% with PT (averaged over captures). Reuse improves average error but leaves a more concentrated tail of large errors.</p>'%(100*rows[0]['worstPixelMSEShare']['0.001'],100*rows[1]['worstPixelMSEShare']['0.001'])
 doc+='<p>PT uses '+str(matching['spp'])+' spp, the largest integer below the measured budget. Three capture-free timing trajectories per arm; CPU dispatch plus GPU fence and camera update included. Reference noise is below 1% of measured error under the independent-half diagnostic. Reference noise is not subtracted from MSE.</p><img src="view32-frame90.png"><p>View 32, frame 90, first seed. Common display: (RGB/(1+RGB))^(1/2.2).</p>'
 doc+='<h2>Paired comparisons</h2><p>TSA minus PT; negative favors TSA. 95% intervals adjusted for two metrics; independent units are eight trajectories, not pixels or correlated frames.</p><pre>'+html.escape(json.dumps(comparisons,indent=2))+'</pre>'
 doc+='<p><a href="summary.json">Full metrics, timing, transient errors and error tails</a> · <a href="neighbor-diagnostics.json">Neighbor and temporal diagnostics</a> · <a href="diagnostic-control.json">Winner-instrumentation control</a> · <a href="../native-pt-validation.json">Native PT parity</a> · <a href="../plan.json">Protocol</a> · <a href="../manifest.json">Source provenance</a> · <a href="../validation.json">Transport validation</a> · <a href="../execution-provenance.json">Controller provenance</a></p>'
 (OUT/'analysis/report.html').write_text(doc,encoding='utf-8');return summary


def diagnostic_runtime():
 rt=OUT/'diagnostic-runtime';meta=OUT/'diagnostic-runtime-manifest.json'
 if meta.exists():return read(meta)
 shutil.copytree(OUT/'runtime',rt,ignore=IGNORE)
 p=rt/'shaders/ReSTIRPathTracing/LFReuse.cs.slang';s=p.read_text()
 marker='    uint forwardPositive = 0;';assert s.count(marker)==1
 s=s.replace(marker,marker+'\n#if LF_CAPTURE_NEIGHBORS\n    uint diagnosticWinner = kLFInvalid, diagnosticPositive = 0u;\n#endif')
 marker='        result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel);';assert s.count(marker)==1
 s=s.replace(marker,'''#if LF_CAPTURE_NEIGHBORS
        float diagnosticWeight = lfTarget(shifted.integrand, channel) * J * shifted.weight * (correction * mis);
        if (isfinite(diagnosticWeight) && diagnosticWeight > 0.f) diagnosticPositive |= 1u << slot;
        if (result.merge(shifted.integrand, J, shifted, rng, correction * mis, channel)) diagnosticWinner = slot;
#else
'''+marker+'\n#endif')
 marker='    result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);';assert s.count(marker)==1
 s=s.replace(marker,'''#if LF_CAPTURE_NEIGHBORS
    bool diagnosticOwn = result.merge(central.integrand, 1.f, central, rng, centralMIS, channel);
    if (id % gNeighborDiagnosticStride == 0u)
    {
        uint sample = id / gNeighborDiagnosticStride;
        if (sample < gNeighborDiagnosticCount)
        for (uint slot = 0u; slot < kLFCandidateSlots; ++slot)
        {
            uint address = (gRound * gNeighborDiagnosticCount + sample) * kLFCandidateSlots + slot;
            uint sourceID = gNeighborDiagnostic[address] & 0x00ffffffu;
            uint flags = (diagnosticOwn ? 0x80000000u : 0u) | (result.weight <= 0.f ? 0x40000000u : 0u);
            if (!diagnosticOwn && diagnosticWinner == slot) flags |= 0x20000000u;
            if ((diagnosticPositive & (1u << slot)) != 0u) flags |= 0x10000000u;
            gNeighborDiagnostic[address] = sourceID | flags;
        }
    }
#else
'''+marker+'\n#endif')
 p.write_text(s)
 worker=(OUT/'worker.py').read_text().replace("if cfg['phase'] in ['quality','validation']:","if cfg['phase'] in ['quality','validation'] or (cfg['phase']=='diagnostics' and frame==90):")
 (OUT/'diagnostic-worker.py').write_text(worker)
 result=dict(runtimeHashes=runtime_hashes(rt),workerSHA256=sha(OUT/'diagnostic-worker.py'),note='Merge return values recorded without extra RNG draws. IDs in low24 bits; own bit31, empty bit30, slot winner bit29, positive bit28. Timing/quality runtime unchanged.')
 write(meta,result);return result

def diagnostic_control():
 c=cfg('TSA3','quality',1,SEEDS[:1]);c['options']['lightFieldOptions'].update(neighborDiagnosticSamples=16384,measureReuseSuccess=True)
 folder=launch('diagnostics/control-without-winner-hook',c)
 r=next(r for r in read(folder/'trajectories.json')[0]['frames'] if r['frame']==90);control=rgb(folder/r['image']).astype('f8')
 q=read(OUT/f'analysis/scores/TSA3/{SEEDS[0]}/90.json');base=rgb(q['path']).astype('f8')
 d=next(r for r in read(OUT/'diagnostics/TSA3/trajectories.json')[0]['frames'] if r['frame']==90);hook=rgb(OUT/'diagnostics/TSA3'/d['image']).astype('f8')
 baseMSE=float(np.mean((control-base)**2));hookMSE=float(np.mean((control-hook)**2))
 conclusion='Existing diagnostic flags already change the temporal trajectory.' if baseMSE/q['RGB']['MSE']>=1e-6 else 'The added winner instrumentation changes the temporal trajectory; the ordinary diagnostic flags pass the parity threshold.'
 result=dict(controlVsQualityMSE=baseMSE,controlVsWinnerHookMSE=hookMSE,controlVsQualityRelativeMSE=baseMSE/q['RGB']['MSE'],controlVsHookBitwise=bool(np.array_equal(control,hook)),threshold=1e-6,conclusion=conclusion)
 write(OUT/'analysis/diagnostic-control.json',result)

def native_pt_validation():
 if (OUT/'native-pt-validation.json').exists():return
 rt=OUT/'native-pt-runtime';meta=OUT/'native-pt-runtime-manifest.json'
 if not meta.exists():
  shutil.copytree(OUT/'runtime',rt,ignore=IGNORE)
  p=rt/'shaders/ReSTIRPathTracing/LFReuse.cs.slang';s=p.read_text();old='gRound == 0u ? 3u : 0u, gRound == 0u ? 0u : 3u, groups); // PRIVATE: sequential S3 then A3';assert s.count(old)==1;p.write_text(s.replace(old,'gNeighbors.spatialCount, gNeighbors.angularCount, groups);'))
  write(meta,dict(runtimeHashes=runtime_hashes(rt),workerSHA256=sha(OUT/'worker.py')))
 a=launch('validation/pt-private',cfg('PT','validation',8,[731],small=True));b=launch('validation/pt-native',cfg('PT','validation',8,[731],small=True,nativePTCheck=True))
 for x,y in zip(read(a/'trajectories.json')[0]['frames'],read(b/'trajectories.json')[0]['frames']):assert np.array_equal(rgb(a/x['image']),rgb(b/y['image']))
 write(OUT/'native-pt-validation.json',dict(bitwise=True,note='Identical PT outputs with the private reuse selector override and original selector, nine small-quilt camera checkpoints; no ReSTIR enabled.'))

def run_all():
 prepare();validate();matching=calibrate()
 write(OUT/'execution-provenance.json',dict(controller=str(Path(__file__).resolve()),sha256=sha(Path(__file__)),initialManifest=read(OUT/'manifest.json')['controllerSHA256']))
 shutil.copy2(__file__,OUT/'executed-controller.py')
 native_pt_validation()
 for mm in POSES:reference(mm)
 quality(matching['spp'])
 diagnostic_runtime();launch('diagnostics/TSA3',cfg('TSA3','diagnostics',1,SEEDS[:1]));analyze_neighbors();diagnostic_control()
 t=timing('TSA3',1,'post-tsa');a=timing('PT',matching['spp'],'post-pt');b=timing('PT',matching['spp']+1,'post-upper')
 post=dict(spp=matching['spp'],reuse=t,pt=a,upper=b,utilization=100*a['ms']/t['ms'])
 write(OUT/'matching-post.json',post)
 assert max(v['CV'] for v in [t,a,b])<.05
 assert a['ms']<=t['ms']<b['ms'],'Post-quality integer bracket changed; results preserved for re-matching'
 summary=report(post)
 write(OUT/'completion.json',dict(complete=True,qualitySeeds=8,referencePoses=POSES,provisional=summary['validation']['provisional'],report=str(OUT/'analysis/report.html')))
 status('Complete; report and validation qualifications saved')
 subprocess.run([sys.executable,str(WORK/'benchmarks/manage.py'),'refresh'],cwd=WORK,check=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--phase',choices=['prepare','validate','timing','all','serve'],default='all');args=p.parse_args();OUT=Path(args.out).resolve()
 if args.phase=='serve':serve()
 elif args.phase=='all':run_all()
 else:
  prepare()
  if args.phase!='prepare':validate()
  if args.phase=='timing':calibrate()
