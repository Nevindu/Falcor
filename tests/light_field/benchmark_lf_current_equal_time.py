"""Current optimized LF matched-frame PT confirmation and conditional reuse screen.
All renders use the audited frozen current runtime; no production edits.
"""
import copy,json,os,shutil,statistics as st,subprocess,time
from pathlib import Path
import numpy as np
from single_view_equal_time import read,write,sha,rgb,subset
R=Path(__file__).resolve().parents[2]
O=R/'build/lf-current-equal-time/20261014'
BASE=R/'build/lf-sv-current-profile/20261014'
HIST=R/'build/lf-singleview-disk/20261013/campaign-v2'
SEEDS=[27182819+104729*i for i in range(8)]
METRICS=['RMSE','relRMSE','MAPE']
def progress(message):
 print(message,flush=True);write(O/'progress.json',dict(message=message,updated=time.time()))
def prepare():
 O.mkdir(parents=True,exist_ok=True)
 if (O/'manifest.json').exists():return
 assert shutil.disk_usage(O).free>10*2**30
 m=read(BASE/'manifest.json');assert m['status']=='complete'
 for p,h in m['hashes'].items():assert sha(BASE/'runtime'/p)==h,p
 configs={a:read(BASE/'configs.json')['lf-'+a] for a in ['epi','disk']}
 for c in configs.values():
  c.update(phase='quality',seeds=SEEDS,validationCapture=False)
  c['options']['lightFieldOptions'].update(profileReuseStages=False,neighborDiagnosticSamples=0,measureReuseSuccess=False)
 pt=copy.deepcopy(read(HIST/'quality/pt-14/settings.json'))
 pt.update(scene=configs['epi']['scene'],phase='quality',seeds=SEEDS)
 pt['options']['lightFieldOptions'].update(calibrationProfile=configs['epi']['options']['lightFieldOptions']['calibrationProfile'],cachePointPrimaryHits=False,separatePrimaryEmission=False)
 configs['pt']=pt;write(O/'configs.json',configs)
 shutil.copy2(BASE/'lf-worker.py',O/'worker.py')
 ref=HIST/'reference-16384spp.npy'
 write(O/'manifest.json',dict(status='prepared',runtime=str(BASE/'runtime'),runtimeHashes=m['hashes'],seeds=SEEDS,reference=str(ref),referenceSHA256=sha(ref),referenceMetadata=read(HIST/'reference.json'),settings='Native Cornell 1440x2560; 4 trees; 3 rounds; 6 neighbors; Point/Hybrid; full sampling; temporal off; primary emission separate; DI reused. EPI uniform8x3, disk gated radius8.',timing='Three rotated processes before and after quality; each 2s preconditioning,24warmup,16fenced frames,profiler/capture/readback off. Conservative maximum integer PT SPP fitting both blocks; adjacent SPP also scored.',metrics='Physical-channel full illumination. epsilon=.01*mean(reference). time-error=ms*mean(per-seed metric squared), MAPE fractional. Paired-seed bootstrap uncertainty excludes timing/reference uncertainty.',heldOut=True))
def cfg(arm,phase='quality',spp=None,seeds=None):
 c=copy.deepcopy(read(O/'configs.json')[arm]);c.update(phase=phase,seeds=SEEDS if seeds is None else seeds)
 if spp is not None:c['options']['samplesPerPixel']=spp
 return c

def launch(label,c):
 f=O/label
 if not (f/'completion.json').exists():
  assert not f.exists(),f
  assert shutil.disk_usage(O).free>5*2**30
  busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True);assert not busy.stdout.strip(),'Renderer already active'
  f.mkdir(parents=True);write(f/'settings.json',c);progress('Running '+label)
  env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))};env.update(LF_EQUAL_TIME_OUTPUT=str(f),LF_EQUAL_TIME_SETTINGS=str(f/'settings.json'),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
  with (f/'process.log').open('w') as log:
   p=subprocess.run([str(BASE/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(O/'worker.py')],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
  assert p.returncode==0 and (f/'completion.json').exists(),f
 assert read(f/'settings.json')==c
 subset(read(f/'effective-properties.json'),{k:v for k,v in c['options'].items() if k!='fixedSeed'})
 assert read(f/'configuration.json')['camera']==read(BASE/'profile/lf-epi-0/configuration.json')['camera']
 assert read(f/'device.json')==read(BASE/'profile/lf-epi-0/device.json')
 assert '(Error)' not in (f/'process.log').read_text(errors='replace'),f
 return f

def validate():
 if (O/'validation.json').exists():return
 checks=[]
 for a,spp,h in [('pt',14,HIST/'quality/pt-14'),('epi',None,BASE/'counts/lf-epi'),('disk',None,BASE/'counts/lf-disk')]:
  f=launch('validation/'+a,cfg(a,spp=spp,seeds=[100000]))
  x=read(f/'samples.json')[0];y=read(h/'samples.json')[0];assert np.array_equal(rgb(f/x['image']).view('u4'),rgb(h/y['image']).view('u4')),a
  checks.append(dict(arm=a,historical=str(h),bitwiseEqual=True))
 write(O/'validation.json',dict(passed=True,checks=checks))

def timer(arm,block,i,spp=None):
 name=arm if spp is None else f'pt{spp}'
 f=launch(f'timing/{block}/{name}-{i}',cfg(arm,'timing',spp,seeds=[]));t=read(f/'timing.json')
 assert len(t['samplesMs'])==16 and t['profilerEnabled']==False
 return st.median(t['samplesMs'])
def timing(arm,block,spp=None):
 v=[timer(arm,block,i,spp) for i in range(3)];return dict(ms=st.median(v),processMedians=v)
def quality(arm,spp=None):
 name=arm if spp is None else f'pt{spp}'
 return launch('quality/'+name,cfg(arm,spp=spp,seeds=SEEDS+[SEEDS[0]]))
def run():
 prepare();validate()
 arms=read(O/'manifest.json').get('arms',['epi','disk'])
 for i in range(3):
  for a in (arms if i%2==0 else arms[::-1]):timer(a,'pre',i)
 before={a:timing(a,'pre') for a in arms}
 pilot=read(O/'manifest.json').get('ptPilotSPP',24)
 ptbefore={pilot:timing('pt','pre',pilot)};initial={}
 for a in arms:
  n=max(1,int(pilot*before[a]['ms']/ptbefore[pilot]['ms']))
  for _ in range(10):
   for z in [n,n+1]:
    if z not in ptbefore:ptbefore[z]=timing('pt','pre',z)
   if ptbefore[n]['ms']<=before[a]['ms']<ptbefore[n+1]['ms']:break
   n+=1 if ptbefore[n+1]['ms']<=before[a]['ms'] else -1
   assert 1<=n<128
  else:raise RuntimeError('PT bracket did not stabilize')
  initial[a]=n
 write(O/'pre-match.json',dict(reuse=before,pt=ptbefore,selected=initial))
 for a in arms:quality(a)
 ns=sorted({n+d for n in initial.values() for d in [0,1]})
 for n in ns:quality('pt',n)
 jobs=[(a,None) for a in arms]+[('pt',n) for n in ns]
 for i in range(3):
  order=jobs[i:]+jobs[:i]
  if i==1:order=order[::-1]
  for a,n in order:timer(a,'post',i,n)
 after={a:timing(a,'post') for a in arms};ptafter={n:timing('pt','post',n) for n in ns};matched={}
 for a in arms:
  n=initial[a]
  for _ in range(10):
   for z in [n,n+1]:
    if z not in ptbefore:ptbefore[z]=timing('pt','pre',z)
    if z not in ptafter:ptafter[z]=timing('pt','post',z)
   fits=lambda z:ptbefore[z]['ms']<=before[a]['ms'] and ptafter[z]['ms']<=after[a]['ms']
   if not fits(n):n-=1;continue
   if fits(n+1):n+=1;continue
   break
  else:raise RuntimeError('Final bracket unstable')
  for z in [n,n+1]:quality('pt',z)
  matched[a]=dict(ptSpp=n,before=before[a],after=after[a],ptBefore=ptbefore[n],ptAfter=ptafter[n],adjacentBefore=ptbefore[n+1],adjacentAfter=ptafter[n+1],boundaryStable=ptbefore[n+1]['ms']>before[a]['ms'] and ptafter[n+1]['ms']>after[a]['ms'])
 write(O/'matching.json',matched);analyze()

def errors(folder,ref,eps):
 samples=read(folder/'samples.json');assert len(samples)==9
 first=rgb(folder/samples[0]['image']);last=rgb(folder/samples[-1]['image']);assert np.array_equal(first.view('u4'),last.view('u4'))
 out=[]
 for row in samples[:-1]:
  im=rgb(folder/row['image']).astype('f8');e=im-ref;denom=ref+eps
  out.append(dict(seed=row['seed'],RMSE=float(np.sqrt(np.mean(e*e))),relRMSE=float(np.sqrt(np.mean((e/denom)**2))),MAPE=float(np.mean(abs(e)/denom))))
 return out

def analyze():
 m=read(O/'manifest.json');assert sha(Path(m['reference']))==m['referenceSHA256'];ref=np.load(m['reference']).astype('f8');eps=float(.01*ref.mean());match=read(O/'matching.json');res={}
 for a,x in match.items():
  for name,arm,n,pre,post in [(a,a,None,x['before'],x['after']),(f"pt{x['ptSpp']}",'pt',x['ptSpp'],x['ptBefore'],x['ptAfter']),(f"pt{x['ptSpp']+1}",'pt',x['ptSpp']+1,x['adjacentBefore'],x['adjacentAfter'])]:
   if name in res:continue
   times=pre['processMedians']+post['processMedians'];t=st.median(times);rows=errors(O/'quality'/name,ref,eps)
   res[name]=dict(frameMs=t,processMedians=times,errors=rows,means={k:st.mean(r[k] for r in rows) for k in METRICS},timeError={k:t*st.mean(r[k]**2 for r in rows) for k in METRICS})
 rng=np.random.default_rng(20261014);idx=rng.integers(0,len(SEEDS),(20000,len(SEEDS)))
 def compare(a,b):
  z={}
  for k in METRICS:
   av=np.array([r[k]**2 for r in res[a]['errors']]);bv=np.array([r[k]**2 for r in res[b]['errors']]);ratios=av[idx].mean(1)/bv[idx].mean(1);ratio=float(av.mean()/bv.mean());ci=np.quantile(ratios,[.025,.975]).tolist()
   z[k]=dict(squaredErrorRatio=ratio,pairedSeed95=ci,timeErrorRatio=res[a]['timeError'][k]/res[b]['timeError'][k],lowerErrorSeeds=int((av<bv).sum()))
  return z
 comparisons={a:compare(a,f"pt{x['ptSpp']}") for a,x in match.items()}
 if 'epi' in res and 'disk' in res:comparisons['epi_vs_disk']=compare('epi','disk')
 for p,h in m['runtimeHashes'].items():assert sha(BASE/'runtime'/p)==h,p
 write(O/'results.json',dict(results=res,matching=match,comparisons=comparisons,epsilon=eps,referenceNoise=m['referenceMetadata']['noise']))
 m.update(status='complete',runtimeUnchanged=True,deterministicReplayAll=True);write(O/'manifest.json',m)
 lines=['Current optimized LF equal-time confirmation — 14 October 2026','',m['settings'],'',m['timing'],'','| Method | Frame ms | RMSE | relRMSE | MAPE % | t RMSE² | t relRMSE² | t MAPE² |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for name,x in res.items():
  e=x['means'];t=x['timeError'];lines.append(f"| {name} | {x['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {t['RMSE']:.6f} | {t['relRMSE']:.6f} | {t['MAPE']:.6f} |")
 lines+=['','PT matches: '+json.dumps({a:dict(spp=x['ptSpp'],boundaryStable=x['boundaryStable']) for a,x in match.items()}),'','Squared-error ratios and paired-seed 95% intervals (below one favors reuse):','',json.dumps(comparisons,indent=2),'',m['metrics'],'','Eight held-out seeds, with deterministic first-seed replay for every quality arm. Existing 16,384-SPP reference; PT14/current-reuse historical native image replay passed bitwise. Reference estimated noise: '+json.dumps(m['referenceMetadata']['noise']), '', 'No luminance conversion, denoising, temporal reuse or accumulated-time comparison. Integer PT matching leaves a timing remainder; adjacent SPP is shown, not silently interpolated. All input options/camera/device audited, runtime hashes unchanged. No production renderer edits.']
 (O/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8');progress('Primary comparison complete');print(json.dumps(comparisons,indent=2),flush=True)
if __name__=='__main__':run()
