"""Opt-in horizontal-motion interlaced TSSA integration/benchmark campaign."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT=b.ROOT; OUT=ROOT.parent/'output/temporal-direct-integration'
SEEDS=[27182819+104729*i for i in range(4)]
FRAMES=36; CHECKPOINTS=[4,35]
KEYS=['RMSE','relRMSE','MAPE']
SOURCES={'cornell':ROOT.parent/'output/ssa-rgb-target-control/b6/rgb/diagnostic/settings.json',
         'coffee':ROOT.parent/'output/coffeemaker-ssa-rgb-target/ssa/diagnostic/settings.json'}
MODES={'off':'Exhaustive','exhaustive':'Exhaustive','profile18':'ArithmeticProfile','sa30':'ArithmeticSpatialAngular'}

def config(scene,arm,phase='quality',small=False,spp=1):
    c=copy.deepcopy(b.read(SOURCES[scene]));c.update(sceneName=scene,arm=arm,phase=phase,
        frames=6 if phase=='validation' else FRAMES,checkpoints=list(range(6)) if phase=='validation' else CHECKPOINTS,
        seeds=[SEEDS[0]] if phase in ['validation','diagnostics','timing'] else SEEDS)
    c['dimensions']=[256,256] if small else [1440,2560]
    o=c['options'];lf=o['lightFieldOptions'];r=o['reSTIRPathTracingOptions']
    o['samplesPerPixel']=spp;o['useReSTIRPT']=arm!='pt'
    r['useTemporalResampling']=arm in ['exhaustive','profile18','sa30']
    lf.update(temporalLookup=MODES.get(arm,'Exhaustive'),temporalSpatialSigma=3.,temporalAngularSigma=.5,
        neighborDiagnosticSamples=0,profileReuseStages=False,measureReuseSuccess=False,
        validateTransport=phase in ['validation','diagnostics'])
    if arm=='pt':lf.update(neighbors='None',rounds=1,epiDirectSpatialRounds=0,jointPoolBuilder='Analytic',
        epiDirectCellEnumeration=False,randomDiskSampling='Distinct',randomDiskGeometry='None',
        jointNeighborSelection='RankedPool',separatePrimaryEmission=False)
    return c

def prepare():
    if (OUT/'campaign-manifest.json').exists():
        m=b.read(OUT/'campaign-manifest.json')
        for scene in SOURCES:assert b.hashes(OUT/('runtime-'+scene))==m['runtimeHashes'][scene], 'Frozen runtime changed'
        for path,h in m.get('sceneInputs',{}).items():assert b.sha(path)==h, 'Scene/calibration changed: '+path
        return
    assert shutil.disk_usage(OUT).free>20*2**30
    runtimes={}
    for scene in SOURCES:
        dest=OUT/('runtime-'+scene);shutil.copytree(b.DEPLOY,dest,ignore=b.IGNORE)
        standard='shaders/Rendering/Materials/StandardMaterialInstance.slang'
        if scene=='cornell':shutil.copy2(ROOT.parent/'output/ssa-rgb-target-control/runtime'/standard,dest/standard)
        assert ('PRIVATE STRICT LAMBERTIAN' in (dest/standard).read_text())==(scene=='cornell')
        runtimes[scene]=b.hashes(dest)
    b.write(OUT/'campaign-manifest.json',dict(settings='Native Go Continuous Point, full sampling, common RGB/luminance reservoir target; 1 tree; S6/S6/A6; separate camera-visible emission, DI reused; Hybrid; 6 bounces. Cornell diffuse emitter-only Standard override, Coffee original materials. No image accumulation.',
        movement='frames0-3 stationary; frames4-35 camera and target translated horizontally by 1mm/frame (1..32mm). Static geometry/lighting.',
        seeds=SEEDS,checkpoints=CHECKPOINTS,historyCap=20,metric='Physical-subpixel RGB RMSE, relRMSE and MAPE; epsilon=.01 mean(reference).',
        reference='Per scene and pose, two independent 2048SPP halves; assess and report noise rather than assume negligible.',
        timing='Three separate processes per arm, 16+frames/2s warmup, 32 moving device-fenced frames each; median of process medians. Largest integer PT SPP within budget, upper adjacent count timed.',
        runtimeHashes=runtimes,sourceSettings={k:dict(path=str(v),sha256=b.sha(v)) for k,v in SOURCES.items()},
        workerSHA256=b.sha(ROOT/'tests/light_field/render_interlaced_temporal_motion.py'),initialFreeBytes=shutil.disk_usage(OUT).free))

def launch(label,c):
    folder=OUT/'campaign'/label
    if (folder/'completion.json').exists():assert b.read(folder/'settings.json')==c;return folder
    if folder.exists():raise RuntimeError('Inspect incomplete run: '+str(folder))
    assert shutil.disk_usage(OUT).free>7*2**30
    folder.mkdir(parents=True);b.write(folder/'settings.json',c)
    print('RUN',label,flush=True);b.write(OUT/'progress.json',dict(active=label))
    env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','FALCOR_'))}
    env.update(LF_EQUAL_TIME_SETTINGS=str(folder/'settings.json'),LF_EQUAL_TIME_OUTPUT=str(folder),FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1')
    start=time.perf_counter()
    with (folder/'process.log').open('w') as log:
        p=subprocess.run([str(OUT/('runtime-'+c['sceneName'])/'Mogwai.exe'),'--headless','--device-type','d3d12',
            '--script',str(ROOT/'tests/light_field/render_interlaced_temporal_motion.py')],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=3600)
    b.write(folder/'process-result.json',dict(code=p.returncode,seconds=time.perf_counter()-start))
    assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert '(Error)' not in (folder/'process.log').read_text(errors='replace'),folder
    return folder

def validate(small=True):
    records=[]
    tag='validation-small' if small else 'validation-native'
    for scene in SOURCES:
        folders={arm:launch(f'{scene}/{tag}/{arm}',config(scene,arm,'validation',small)) for arm in ['off','exhaustive','profile18','sa30']}
        data={a:b.read(p/'trajectories.json')[0]['frames'] for a,p in folders.items()}
        for i in range(6):
            x=b.rgb(folders['exhaustive']/data['exhaustive'][i]['image']);y=b.rgb(folders['profile18']/data['profile18'][i]['image'])
            assert np.array_equal(x.view('u4'),y.view('u4')),('Temporal exhaustive/profile image parity',scene,i)
        for a,rows in data.items():
            assert rows[0]['statistics']['temporalDomains']==0
            assert rows[-1]['statistics']['temporalDomains']==0,'Unsupported vertical motion retained history'
            if a!='off':assert all(r['statistics']['temporalForwardShifts']>0 for r in rows[1:6]),'Horizontal motion lost history'
            records.append(dict(scene=scene,arm=a,temporalInverseTests=sum(r['statistics'].get('temporalInverseTests',0) for r in rows),
                temporalInverseFailures=sum(r['statistics'].get('temporalInverseFailures',0) for r in rows),
                historyRetainedAcrossHorizontalMotion=True if a!='off' else None,verticalReset=True))
        # All modes use identical current-frame initialization before history exists.
        assert all(np.array_equal(b.rgb(folders['off']/data['off'][0]['image']),b.rgb(folders[a]/data[a][0]['image'])) for a in ['exhaustive','profile18','sa30'])
    b.write(OUT/('integration-validation-small.json' if small else 'integration-validation.json'),
        dict(passed=True,nativeValidation=not small,dimensions=[256,256] if small else [1440,2560],exhaustiveProfileImagesBitwise=True,
            transportTolerancePassed=all(x['temporalInverseFailures']==0 for x in records),records=records))

def audit():
    records=[]
    for scene in SOURCES:
        for arm in ['exhaustive','profile18','sa30']:
            c=config(scene,arm,'validation');f=launch(f'{scene}/validation-audit/{arm}',c)
            old=OUT/'campaign'/scene/'validation-native'/arm
            a=b.read(old/'trajectories.json')[0]['frames'];z=b.read(f/'trajectories.json')[0]['frames']
            for x,y in zip(a[:6],z[:6]):assert np.array_equal(b.rgb(old/x['image']),b.rgb(f/y['image'])),('Diagnostic image change',scene,arm,x['frame'])
            sums=[r['statistics'] for r in z]
            affected=sum(r['temporalFailureContributionSum'] for r in sums);total=sum(r['temporalContributionSum'] for r in sums)
            records.append(dict(scene=scene,arm=arm,imagesBitwiseUnchanged=True,
                inverseTests=sum(r['temporalInverseTests'] for r in sums),inverseFailures=sum(r['temporalInverseFailures'] for r in sums),
                affectedContributionFraction=affected/total if total else 0,affectedContributionSum=affected,totalContributionSum=total,
                maximumAffectedContribution=max(r['temporalFailureMaxContribution'] for r in sums)))
    b.write(OUT/'transport-contribution-audit.json',dict(passed=True,records=records,
        interpretation='Affected MIS-weighted physical-channel contribution at the temporal merge, before SSA. Not a bound on final-image error or proof of unbiasedness. Float diagnostic sums have reduction rounding.'))

def timing(scene,arm,spp=1):
    med=[]
    for i in range(3):
        c=config(scene,arm,'timing',spp=spp);c['seeds']=[810000000+i*104729]
        f=launch(f'{scene}/{arm}{spp if arm=="pt" else ""}/timing-{i}',c)
        med.append(float(np.median(b.read(f/'timing.json')['samplesMs'])))
    return dict(ms=float(np.median(med)),processMedians=med)

def match(scene):
    path=OUT/'campaign'/scene/'matching.json'
    if path.exists():return b.read(path)
    arms={a:timing(scene,a) for a in ['off','profile18','sa30']};pt={16:timing(scene,'pt',16)};matched={}
    for arm in arms:
        n=max(1,round(16*arms[arm]['ms']/pt[16]['ms']))
        for _ in range(40):
            for v in [n,n+1]:
                if v not in pt:pt[v]=timing(scene,'pt',v)
            if pt[n]['ms']<=arms[arm]['ms']<pt[n+1]['ms']:break
            n+=1 if pt[n+1]['ms']<=arms[arm]['ms'] else -1
            assert 1<=n<=256
        else:raise RuntimeError('Unstable timing bracket')
        matched[arm]=n
    m=dict(arms=arms,pt=pt,matched=matched);b.write(path,m);return m

def references(scene,total=4096,frames=CHECKPOINTS):
    assert total%4096==0
    for frame in frames:
        folder=OUT/'campaign'/scene/'references';meta=folder/f'frame-{frame}.json'
        if meta.exists() and b.read(meta)['spp']>=total:continue
        if meta.exists():b.write(folder/f'frame-{frame}-{b.read(meta)["spp"]}.json',b.read(meta))
        halves=[];inputs=[]
        for half in range(2):
            acc=None
            for chunk in range(total//4096):
                c=config(scene,'pt','reference',spp=64);c['poseMM']=frame-3
                # Distinct seed ranges for each chunk; chunk zero exactly reuses
                # the initial independent 2048-SPP half without another render.
                c['seeds']=[600000000+100000000*half+1000000*frame+1000000*chunk+7919*i for i in range(32)]
                label=f'{scene}/references/frame-{frame}-half-{half}'+(f'-chunk-{chunk}' if chunk else '')
                p=launch(label,c);r=b.read(p/'reference.json');image=p/r['image'];im=b.rgb(image).astype('f8')
                acc=im if acc is None else acc+im;inputs.append(dict(path=str(image),sha256=b.sha(image),half=half,chunk=chunk))
            halves.append(acc/(total//4096))
        ref=(halves[0]+halves[1])/2;noise=(halves[0]-halves[1])/2;den=ref+.01*ref.mean()
        path=folder/(f'frame-{frame}.npy' if total==4096 else f'frame-{frame}-{total}.npy');np.save(path,ref.astype('f4'))
        b.write(meta,dict(path=str(path),spp=total,inputs=inputs,noise=dict(RMSE=float(np.sqrt(np.mean(noise**2))),
            relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den)))))

def quality(scene,matching):
    for arm in ['off','profile18','sa30']:launch(f'{scene}/{arm}/quality',config(scene,arm))
    for n in sorted(set(matching['matched'].values())):launch(f'{scene}/pt{n}/quality',config(scene,'pt',spp=n))
    for arm in ['profile18','sa30']:launch(f'{scene}/{arm}/diagnostics',config(scene,arm,'diagnostics'))

def analyze():
    result={}
    for scene in SOURCES:
        m=b.read(OUT/'campaign'/scene/'matching.json');table=[]
        for frame in CHECKPOINTS:
            meta=b.read(OUT/'campaign'/scene/'references'/f'frame-{frame}.json');ref=np.load(meta['path']).astype('f8');den=ref+.01*ref.mean()
            names=['off','profile18','sa30']+[f'pt{n}' for n in sorted(set(m['matched'].values()))]
            for arm in names:
                f=OUT/'campaign'/scene/arm/'quality';rows=[]
                for run in b.read(f/'trajectories.json'):
                    row=next(x for x in run['frames'] if x['frame']==frame);im=b.rgb(f/row['image']).astype('f8');err=im-ref
                    rows.append(dict(seed=run['seed'],RMSE=float(np.sqrt(np.mean(err**2))),relRMSE=float(np.sqrt(np.mean((err/den)**2))),MAPE=float(np.mean(abs(err)/den))))
                tm=m['pt'][arm[2:]] if arm.startswith('pt') else m['arms'][arm]
                mean={k:float(np.mean([r[k] for r in rows])) for k in KEYS}
                table.append(dict(arm=arm,frame=frame,poseMM=frame-3,ms=tm['ms'],mean=mean,
                    std={k:float(np.std([r[k] for r in rows],ddof=1)) for k in KEYS},perSeed=rows,
                    timeErrorMeanSquared={k:tm['ms']*mean[k]**2 for k in KEYS},
                    timeErrorMeanOfSquares={k:tm['ms']*float(np.mean([r[k]**2 for r in rows])) for k in KEYS},
                    referenceNoiseFraction={k:meta['noise'][k]/mean[k] for k in KEYS}))
        comparisons=[]
        rng=np.random.default_rng(20261101);indices=rng.integers(0,len(SEEDS),(20000,len(SEEDS)))
        for frame in CHECKPOINTS:
            for arm in ['off','profile18','sa30']:
                r=next(x for x in table if x['frame']==frame and x['arm']==arm)
                p=next(x for x in table if x['frame']==frame and x['arm']=='pt'+str(m['matched'][arm]))
                ci={}
                for k in KEYS:
                    x=np.array([a[k] for a in r['perSeed']]);y=np.array([a[k] for a in p['perSeed']])
                    ratio=x[indices].mean(1)/y[indices].mean(1)
                    ci[k]=dict(ratio=r['mean'][k]/p['mean'][k],pairedSeed95=np.quantile(ratio,[.025,.975]).tolist(),
                        timeErrorRatio=r['timeErrorMeanSquared'][k]/p['timeErrorMeanSquared'][k])
                comparisons.append(dict(arm=arm,frame=frame,ptSPP=m['matched'][arm],msRatio=r['ms']/p['ms'],metrics=ci))
        result[scene]=dict(matching=m,rows=table,comparisons=comparisons,
            uncertainty='Four paired trajectories; bootstrap intervals exclude reference and timing uncertainty. History correlates frames, so checkpoints are not independent seeds.')
    b.write(OUT/'render-results.json',result)

def refine():
    for _ in range(2):
        result=b.read(OUT/'render-results.json');jobs=[]
        for scene,values in result.items():
            for frame in CHECKPOINTS:
                rows=[r for r in values['rows'] if r['frame']==frame]
                meta=b.read(OUT/'campaign'/scene/'references'/f'frame-{frame}.json')
                if max(v for r in rows for v in r['referenceNoiseFraction'].values())>.05 and meta['spp']<65536:
                    jobs.append((scene,frame,meta['spp']*4))
        if not jobs:break
        b.write(OUT/f'render-results-before-refine-{_}.json',result)
        for scene,frame,total in jobs:references(scene,total,[frame])
        analyze()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['prepare','validate','audit','run','refine','analyze'],required=True);args=ap.parse_args()
    if args.phase=='prepare':prepare()
    elif args.phase=='validate':prepare();validate();validate(False)
    elif args.phase=='audit':audit()
    elif args.phase=='refine':prepare();refine()
    elif args.phase=='run':
        prepare();assert b.read(OUT/'integration-validation.json')['passed'] and b.read(OUT/'integration-validation.json')['nativeValidation']
        assert b.read(OUT/'transport-contribution-audit.json')['passed']
        for scene in SOURCES:
            m=match(scene);references(scene);quality(scene,m)
        analyze()
    else:analyze()
if __name__=='__main__':main()
