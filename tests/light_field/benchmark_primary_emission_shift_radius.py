"""Validate LF primary-emission separation and run the requested native factorial.

LF: DI inside, all DI separate, and only primary emission separate.
SV: Hybrid/Reconnection x radii 8/10, DI inside and decoupled shading on.
All quality arms use eight raw frames and fresh matched-SPP PT timing.
"""
import argparse
import copy
from datetime import datetime, timezone
import difflib
import os
from pathlib import Path
import re
import shutil
import statistics as st
import subprocess
import time
import traceback
import xml.etree.ElementTree as ET

import numpy as np
import benchmark_di_policy_equal_time as b

ROOT=b.ROOT
OUT=ROOT/'build/primary-emission-shift-radius/20261013'
OLD=ROOT/'build/di-policy-equal-time/20261013'
ARMS=['lf-inside','lf-separate','lf-primary','sv-hybrid8','sv-hybrid10','sv-reconnection8','sv-reconnection10']
b.OUT=OUT;b.ARMS=ARMS
read,write,sha,rgb=b.read,b.write,b.sha,b.rgb


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        assert read(OUT/'manifest.json')['controllerSHA256']==sha(Path(__file__))
        return
    assert shutil.disk_usage(OUT).free>20*(1<<30)
    b.progress('Freezing the rebuilt renderer and controlled experiment settings')
    shutil.copytree(ROOT/'build/windows-ninja-msvc/bin/Release',OUT/'runtime',ignore=b.IGNORE)
    shutil.copytree(ROOT/'Source',OUT/'source',ignore=b.IGNORE)
    for name in ['cornell_box.pyscene','calibration.json','references.json','sv-worker.py']:
        shutil.copy2(OLD/name,OUT/name)
    worker=(OLD/'lf-worker.py').read_text().replace("assert cfg['options']['lightFieldOptions']['filter'] == 'Point'",'')
    worker=worker.replace('camera = m.scene.camera','''camera = m.scene.camera
for key, value in cfg.get('camera', {}).items():
    setattr(camera, key, float3(*value) if isinstance(value, list) else value)''')
    (OUT/'lf-worker.py').write_text(worker)
    previous=read(OLD/'configs.json');cfgs={}
    for arm in ARMS:
        if arm.startswith('lf'):
            cfg=copy.deepcopy(previous['lf-separate' if arm=='lf-separate' else 'lf-inside'])
            lf=cfg['options']['lightFieldOptions']
            lf.update(separatePrimaryEmission=arm=='lf-primary',calibrationProfile=str(OUT/'calibration.json'))
        else:
            cfg=copy.deepcopy(previous['sv-inside'])
            opt=cfg['options']['reSTIRPathTracingOptions']
            opt.update(shiftMapping='Hybrid' if 'hybrid' in arm else 'Reconnection',
                       spatialGatherRadius=8 if arm.endswith('8') else 10)
        cfg['scene']=str(OUT/'cornell_box.pyscene');cfgs[arm]=cfg
    for kind in ('lf','sv'):
        cfg=copy.deepcopy(previous[kind+'-pt']);cfg['scene']=str(OUT/'cornell_box.pyscene')
        if kind=='lf':cfg['options']['lightFieldOptions'].update(separatePrimaryEmission=False,calibrationProfile=str(OUT/'calibration.json'))
        cfgs[kind+'-pt']=cfg
    write(OUT/'configs.json',cfgs)
    # One planar emitter cannot illuminate another surface or reflect into itself.
    # Black StandardMaterial is not an absorber at grazing incidence (Fresnel).
    scene=emitter_fixture()
    (OUT/'emitter-only.pyscene').write_text(scene)
    import OpenEXR
    OpenEXR.File({}, {'RGB':np.tile(np.array([.25,.5,1],dtype='f4'),(4,8,1))}).write(str(OUT/'constant-env.exr'))
    (OUT/'environment.pyscene').write_text(scene+f"\nsceneBuilder.envMap = EnvMap({str(OUT/'constant-env.exr')!r})\n")
    changes=[]
    for before in (OUT/'before').rglob('*'):
        if not before.is_file():continue
        rel=before.relative_to(OUT/'before');after=OUT/'source'/rel.relative_to('Source')
        changes.extend(difflib.unified_diff(before.read_text().splitlines(True),after.read_text().splitlines(True),fromfile='a/'+rel.as_posix(),tofile='b/'+rel.as_posix()))
    (OUT/'implementation.patch').write_text(''.join(changes))
    for p in [Path(__file__),Path(b.__file__)]:shutil.copy2(p,OUT/p.name)
    frozen={str(p.relative_to(OUT)):sha(p) for name in ['runtime','source'] for p in b.files(OUT/name)}
    for name in ['lf-worker.py','sv-worker.py','configs.json','references.json','cornell_box.pyscene','calibration.json','emitter-only.pyscene','environment.pyscene','constant-env.exr','implementation.patch']:
        frozen[name]=sha(OUT/name)
    write(OUT/'manifest.json',dict(status='prepared',controllerSHA256=sha(Path(__file__)),
        controllerSources={str(p):sha(p) for p in [Path(__file__),Path(b.__file__)]},frozenHashes=frozen,
        seeds=b.SEEDS,conditions='Cornell 1440x2560; Point/center rays; 1 tree; 3 rounds; 6 gated disk proposals; temporal OFF; LF repurposing OFF. SV decoupled shading ON.',
        timing='2s preconditioning, 24 warmup +16 fenced frames, 3 rotated processes before and after quality; median over six process medians. Conservative PT integer fitting both blocks, adjacent integer shown.',
        quality='Eight independent raw frames per arm; full physical LF channels or single-view RGB; no accumulation or denoising.',
        mode='LF separatePrimaryEmission retains zero-scattering emission/environment in the existing target color buffer; sampleDI=true still resamples one-bounce DI. Default false; repurposing must be false.'))


def emitter_fixture():
    scene=(OUT/'cornell_box.pyscene').read_text()
    return ("light = StandardMaterial('Light')\nlight.emissiveColor = float3(17,12,4)\nlight.emissiveFactor = 5\nquadMesh = TriangleMesh.createQuad()\n"+
            scene[scene.index("sceneBuilder.addMeshInstance(\n    sceneBuilder.addNode('Light'"):])


def launch(label,cfg,kind,diagnostic=False):
    folder=OUT/label
    if not (folder/'completion.json').exists():
        assert not folder.exists(),f'Incomplete worker retained: {folder}'
        busy=subprocess.run(['powershell','-NoProfile','-Command','@(Get-Process Mogwai,FalcorTest -ErrorAction SilentlyContinue).Id'],capture_output=True,text=True)
        assert not busy.stdout.strip(),'Another renderer is active'
        assert shutil.disk_usage(OUT).free>8*(1<<30)
        folder.mkdir(parents=True);write(folder/'settings.json',cfg)
        prefix='LF_EQUAL_TIME' if kind=='lf' else 'SV_EQUAL_TIME'
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_EQUAL_TIME'))}
        env.update({prefix+'_OUTPUT':str(folder),prefix+'_SETTINGS':str(folder/'settings.json'),'FALCOR_DEVMODE':'0','PYTHONDONTWRITEBYTECODE':'1'})
        b.progress('Running '+label,active=label)
        start=time.monotonic()
        with (folder/'process.log').open('w') as log:
            p=subprocess.run([str(OUT/'runtime/Mogwai.exe'),'--headless','--device-type','d3d12','--script',str(OUT/(kind+'-worker.py'))],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
        write(folder/'process-result.json',dict(code=p.returncode,seconds=time.monotonic()-start))
        assert p.returncode==0 and (folder/'completion.json').exists(),folder
    assert read(folder/'settings.json')==cfg
    b.subset(read(folder/'effective-properties.json'),{k:v for k,v in cfg['options'].items() if k!='fixedSeed'})
    state=read(folder/'configuration.json')
    b.subset(state,dict(dimensions=cfg['dimensions'],scene=cfg['scene'],accumulation='None',profilerEnabled=False))
    if 'camera' in cfg:b.subset(state['camera'],cfg['camera'])
    elif cfg['dimensions']==[1440,2560]:assert state['camera']==read(OLD/'quality/lf-inside/configuration.json')['camera']
    if kind=='sv':b.subset(read(folder/'vbuffer-properties.json'),cfg['vbufferOptions'])
    assert read(folder/'device.json')==read(OLD/'quality/lf-inside/device.json')
    log=(folder/'process.log').read_text(errors='replace')
    assert '(Error)' not in log and 'Traceback (most recent call last)' not in log,folder
    if cfg['phase']=='timing':
        t=read(folder/'timing.json');assert len(t['samplesMs'])==16 and t['warmupTrials']==24 and t['preconditioningSeconds']==2
    else:assert [r['seed'] for r in read(folder/'samples.json')]==cfg['seeds']
    return folder


def images(folder):return [rgb(folder/r['image']) for r in read(folder/'samples.json')]


def small(arm='lf-primary',spp=1,scene='cornell_box.pyscene',filter='Point',seeds=None):
    cfg=b.config(arm,spp=spp,seeds=seeds or [100000,204729])
    cfg.update(dimensions=[144,256],scene=str(OUT/scene))
    lf=cfg['options']['lightFieldOptions'];lf['filter']=filter
    if filter!='Point':lf.update(neighbors='SpatialOnly',randomDiskGeometry='None',randomDiskSampling='Distinct')
    return cfg


def oracle(folder):
    cfg=read(folder/'settings.json');checks=[]
    for row in read(folder/'samples.json'):
        path=folder/Path(row['neighbors']['path']).name
        retained=np.fromfile(str(path)+'.primary-emission.f32',dtype='<f4').reshape(-1,4)[:,:3]
        r=np.fromfile(str(path)+'.reservoirs.bin',dtype='<f4').reshape(-1,24)
        # DXIL fuses the multiply-add. Evaluate in double and round once to float;
        # separate float multiply/add differs by one ULP at a few emitter samples.
        resolved=(retained.astype('f8')+r[:,6:9].astype('f8')*r[:,5,None].astype('f8')).astype('f4')
        expected=resolved[np.arange(len(r)),np.arange(len(r))%3]
        actual=rgb(folder/row['image']).reshape(-1)
        assert np.array_equal(expected,actual),float(abs(expected-actual).max())
        unique=np.unique(retained)
        assert all(np.any(np.isclose(x,[0,20,60,85],atol=1e-5)) for x in unique),unique
        checks.append(dict(seed=row['seed'],resolveBitwiseEqual=True,retainedValues=list(map(float,unique))))
    return checks


def validate():
    if (OUT/'validation.json').exists():assert read(OUT/'validation.json')['passed'];return
    tree=ET.parse(OUT/'options-tests.xml');assert len(tree.findall('.//testcase'))==3 and not tree.findall('.//failure')
    checks=[]
    # Deterministic zero-scattering reference: known emitters, several trees and filters.
    for spp,filter in [(1,'Point'),(32,'Point'),(4,'Gaussian')]:
        label=f'emitter-{filter}-{spp}'
        seeds=[100000,204728] if filter=='Gaussian' else [100000,204729]
        f=launch('validation/'+label,small(spp=spp,scene='emitter-only.pyscene',filter=filter,seeds=seeds),'lf')
        # ReSTIR's sgCount includes one temporal and one spatial RNG stream;
        # aperture=0 disables the extra DoF stream. PT reserves only SPP streams.
        # Match the actual filter seeds (seed*stride+sampleIdx), not frame seeds.
        pt_seeds=[seed*(spp+2)//spp for seed in seeds] if filter=='Gaussian' else seeds
        pt=launch('validation/'+label+'-pt',small('lf-pt',spp,scene='emitter-only.pyscene',filter=filter,seeds=pt_seeds),'lf')
        errors=[]
        for x,y in zip(images(f),images(pt)):
            err=float(abs(x-y).max());assert err<=2e-5,(label,err)
            errors.append(err)
        checks.append(dict(case=label,maxAbs=errors,reuseSeeds=seeds,ptSeeds=pt_seeds))
    # An all-miss view checks retained primary environment and zero reservoir support.
    for reuse in [True,False]:
        cfg=small('lf-primary' if reuse else 'lf-pt',scene='environment.pyscene')
        cfg['camera']=dict(position=[0,.28,1.2],target=[0,.28,2.4],up=[0,1,0])
        f=launch('validation/environment-'+str(reuse),cfg,'lf')
        for im in images(f):assert np.allclose(im,[.25,.5,1],rtol=0,atol=2e-6),float(im.max())
    checks.append(dict(case='primaryEnvironment',passed=True))
    # Explicit per-target resolve oracle on a normal lit scene and seed replay.
    cfg=small(seeds=[100000,204729,100000]);cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=65536)
    f=launch('validation/resolve-oracle',cfg,'lf');checks.extend(oracle(f))
    im=images(f);assert np.array_equal(im[0],im[2]) and not np.array_equal(im[0],im[1])
    # Enabling this option when ALL DI is already retained must change nothing.
    cfg=small('lf-separate');a=launch('validation/all-di-off',cfg,'lf')
    cfg['options']['lightFieldOptions']['separatePrimaryEmission']=True
    z=launch('validation/all-di-on',cfg,'lf')
    assert all(np.array_equal(x,y) for x,y in zip(images(a),images(z)))
    checks.append(dict(case='allDISeparationIdempotent',bitwiseEqual=True))
    # Native replay protects the old estimator and compatible reference measurements.
    historic_hybrid=ROOT/'build/single-view-restir-equal-time/20261012-cornell/investigation-gris/decoupled-1-radius8/quality'
    for arm,history,spp in [('lf-inside',OLD/'quality/lf-inside',None),('lf-separate',OLD/'quality/lf-separate',None),
        ('sv-reconnection10',OLD/'quality/sv-inside',None),('sv-hybrid8',historic_hybrid,None),
        ('lf-pt',OLD/'quality/lf-pt14',14),('sv-pt',OLD/'quality/sv-pt19',19)]:
        f=launch('validation/replay-'+arm,b.config(arm,spp=spp,seeds=[100000]),arm[:2])
        assert np.array_equal(images(f)[0],images(history)[0]),arm
        checks.append(dict(case=arm,historical=str(history),bitwiseEqual=True))
    write(OUT/'validation.json',dict(passed=True,checks=checks,unitTests=3))


def analyze():
    refs=read(OUT/'references.json');matches=read(OUT/'matching.json');result={};cache={}
    for kind,meta in refs.items():
        assert sha(Path(meta['path']))==meta['sha256']
        reference=np.load(meta['path']);eps=.01*float(reference.mean())
        if 'halves' in meta:
            a,z=[np.load(p) for p in meta['halves']];d=(a-z)/2
            meta['noise']={k:v for k,v in b.score(reference+d,reference,eps).items() if k!='MAPE'}
            del a,z,d
        meta['epsilon']=eps
        for arm in [a for a in ARMS if a.startswith(kind)]:
            m=matches[arm];n=m['ptSpp'];rows={}
            for name,label,ms,spp in [('reuse',arm,b.mean_ms(m['before'],m['after']),1),
                ('pt',kind+'-pt'+str(n),b.mean_ms(m['ptBefore'],m['ptAfter']),n),
                ('adjacent',kind+'-pt'+str(n+1),b.mean_ms(m['adjacentBefore'],m['adjacentAfter']),n+1)]:
                if label not in cache:cache[label]=b.quality(OUT/'quality'/label,reference,eps,ms)
                rows[name]=copy.deepcopy(cache[label]);rows[name].update(spp=spp,frameMs=ms)
                for k in b.METRICS:rows[name]['metrics'][k]['timeError']=ms*st.mean(x[k]**2 for x in rows[name]['perSeed'])
            ratios={}
            for k in b.METRICS:
                x=rows['reuse'];y=rows['pt'];diff=[a[k]-z[k] for a,z in zip(x['perSeed'],y['perSeed'])]
                margin=2.364624251*st.stdev(diff)/np.sqrt(len(diff));avg=st.mean(diff)
                ratios[k]=dict(error=x['metrics'][k]['mean']/y['metrics'][k]['mean'],timeError=x['metrics'][k]['timeError']/y['metrics'][k]['timeError'],
                    pairedDifferenceCI95=[avg-margin,avg+margin],reuseWins=sum(v<0 for v in diff))
            noise={k:meta['noise'][k]/min(x['metrics'][k]['mean'] for x in rows.values()) for k in ['RMSE','relRMSE']}
            cv=max(v['cv'] for v in m.values() if isinstance(v,dict))
            drift=max(abs(m[z]['ms']/m[a]['ms']-1) for a,z in [('before','after'),('ptBefore','ptAfter'),('adjacentBefore','adjacentAfter')])
            result[arm]=dict(rows=rows,ratios=ratios,matching=m,referenceNoiseFractions=noise,
                referencePasses5Percent=all(v<.05 for v in noise.values()),timingMaxCV=cv,timingMaxDrift=drift,timingPasses5Percent=cv<=.05 and drift<=.05)
    write(OUT/'results.json',dict(arms=result,references=refs))
    # Same brightness diagnostic as the previous campaign, not a substitute metric.
    import diagnose_di_policy_regions as region
    regions={}
    for kind,meta in refs.items():
        reference=np.load(meta['path']);masks=dict(all=np.ones(reference.shape,dtype=bool),bright=reference>=10,other=reference<10)
        regions[kind]={arm:region.reduce(OUT/'quality'/arm,reference,masks) for arm in ARMS if arm.startswith(kind)}
    write(OUT/'region-diagnosis.json',dict(definition='Reference component >=10 localizes Cornell emitter region; all primary metrics remain full image.',results=regions))
    report(result,regions)
    m=read(OUT/'manifest.json')
    for rel,digest in m['frozenHashes'].items():assert sha(OUT/rel)==digest,rel
    for path,digest in m['controllerSources'].items():assert sha(Path(path))==digest,path
    m.update(status='complete',frozenInputsUnchanged=True,finishedUTC=datetime.now(timezone.utc).isoformat());write(OUT/'manifest.json',m)
    b.progress('Complete',status='complete')


def report(results,regions):
    lines=['# Primary-emission separation and single-view shift/radius factorial','',read(OUT/'manifest.json')['conditions'],'',
        'LF primary: separatePrimaryEmission=true with sampleDI=true. Camera-visible emission/environment is retained; one-bounce direct lighting and indirect illumination still use reservoirs. LF inside and separate retain their historical semantics. All SV arms use sampleDI=true; ordinary SV already retains primary emission.','',
        '| Method | Frame ms | PT SPP / ms | RMSE / PT | relRMSE / PT | MAPE % / PT | Time-error ratios RMSE / relRMSE / MAPE |',
        '|---|---:|---|---|---|---|---|']
    for arm,r in results.items():
        x=r['rows']['reuse'];y=r['rows']['pt'];e=x['metrics'];p=y['metrics']
        ratios=' / '.join(f"{r['ratios'][k]['timeError']:.3f}" for k in b.METRICS)
        lines.append(f"| {arm} | {x['frameMs']:.4f} | {y['spp']} / {y['frameMs']:.4f} | {e['RMSE']['mean']:.6f} / {p['RMSE']['mean']:.6f} | {e['relRMSE']['mean']:.6f} / {p['relRMSE']['mean']:.6f} | {100*e['MAPE']['mean']:.4f} / {100*p['MAPE']['mean']:.4f} | {ratios} |")
    lines+=['','Eight raw independent frames. RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=.01*mean(R). Full physical LF component errors or ordinary single-view RGB, never interlaced luminance. Time-error is ms*mean(per-seed error squared), with MAPE fractional; its product is heuristic.','',read(OUT/'manifest.json')['timing'],'',
        '| Arm | Stable PT integer boundary | Max timing CV / drift | Reference noise / smallest RMSE, relRMSE |',
        '|---|---|---|---|']
    for arm,r in results.items():
        noise=r['referenceNoiseFractions']
        lines.append(f"| {arm} | {r['matching']['boundaryStable']} | {100*r['timingMaxCV']:.2f}% / {100*r['timingMaxDrift']:.2f}% | {100*noise['RMSE']:.2f}% / {100*noise['relRMSE']:.2f}% |")
    lines+=['','Adjacent PT counts, all timings, paired confidence intervals and per-seed scores are in results.json. A false integer-boundary flag means the conservative count fits both blocks but the next count crossed the budget.','',
        '| Arm | Bright emitter region share of MSE | Bright-region RMS | Other-region RMS |','|---|---:|---:|---:|']
    for kind,arms in regions.items():
        for arm,r in arms.items():
            bright=r['regions']['bright'];other=r['regions']['other']
            lines.append(f"| {arm} | {100*bright['fractionOfTotalSquaredError']:.2f}% | {bright['rmsOverSeeds']:.6f} | {other['rmsOverSeeds']:.6f} |")
    lines+=['','Spatial masks use reference >=10 to localize the emitter; the known emitted RGB is (85,60,20). Masked RMS is sqrt(mean squared error across seeds), while the headline reports mean per-frame RMSE. These masks diagnose error and do not alter the primary full-image scoring.','',
        'Validation includes the options guard, emitter-only agreement with PT at 1/32 trees and a Gaussian-filter check, constant primary environment, exact retained-emission plus reservoir resolve, deterministic seed replay, unchanged behavior with all DI already separated, native prior-mode replay, and reference-compatible native PT replay. The implementation allocates no new buffers and traces no extra primary rays. Existing target-color storage is averaged over initial trees and added once at final resolve. The mode is opt-in and rejects repurposing.','',
        'LF uses the existing 16,384-SPP Point reference; SV uses the 1,048,576-SPP center-ray reference. Their camera domains differ, so use within-domain PT ratios for cross-method efficiency comparisons.','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['validate','run','analyze']);a=p.parse_args()
    try:
        prepare();b.launch=launch;b.validate=validate;b.diagnose=lambda:None;b.analyze=analyze
        if a.phase=='validate':validate()
        elif a.phase=='run':b.run()
        else:analyze()
    except BaseException:
        write(OUT/'failure.json',dict(traceback=traceback.format_exc()));raise
