"""Equal-count, shared-prefix final-A diagnostic. prepare/verify/analyze never render.

Only the explicit validate and run commands launch Mogwai. New output belongs on D:.
"""
from pathlib import Path
import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
import nominal_band_sweep as common

SOURCE = Path(__file__).resolve().parent
FALCOR = SOURCE.parents[1]
PRIOR = Path('D:/Falcor9-Benchmarks/cornell-nominal-band-sweep-rect/20261112T155921945476Z')
ARMS = [dict(name=f'K{k}-R{r}', neighbors=k, residualPixels=r) for k in (3, 6) for r in (2, 4, 8)]
SEEDS = [19349663 + 104729*i for i in range(8)]
INVALID = 0xffffffff


def sample_ids(targets=11059200):
    import numpy as np
    def hash32(x):
        x ^= x >> 16; x = (x*0x7feb352d)&INVALID
        x ^= x >> 15; x = (x*0x846ca68b)&INVALID
        return x ^ (x >> 16)
    return np.array([3*(b*450+hash32(b^0xd53a9b21)%min(450,targets//3-b*450))+c
                     for b in range((targets//3+449)//450) for c in range(3)], dtype=np.uint32)


def prepare(out):
    out=common.inside_d(out)
    if (out/'manifest.json').exists(): return verify(out)
    if (out/'runtime').exists(): raise RuntimeError('Partial setup exists; inspect it before retrying')
    common.check_space(out)
    prior=common.read(PRIOR/'manifest.json'); config=common.read(PRIOR/'config.json')
    common.check_config(config)
    for name in ('cornell_box.pyscene','calibration.json'):
        shutil.copy2(PRIOR/name,out/name)
    config['scene']=str(out/'cornell_box.pyscene')
    config['options']['lightFieldOptions'].update(calibrationProfile=str(out/'calibration.json'),
        epiDirectViewRadius=4.,epiRowRadius=1,epiDirectResidualRadius=8.,epiDirectNominalRowMaskTile=0,
        neighborDiagnosticSamples=0,measureReuseSuccess=False,profileReuseStages=False)
    common.check_config(config)
    assert config['options']['lightFieldOptions']['randomDiskSampling']=='SameViewRect'
    common.write(out/'config.json',config)
    plan=dict(arms=ARMS,seeds=SEEDS,validationSeed=27182819,
        cohort='one fixed hashed pixel per 450 consecutive pixels, all physical RGB channels',
        gate='normal dot >=0.5 and radial depth difference <10% of target distance; same production helper',
        selection='uniform without replacement AFTER gating the complete eligible set; no repeated slots',
        spatialPrefix='single immutable S6->S6 reservoir bank shared by all six A forks',
        mask='for each K, intersect population>=K across all three residuals and all seeds; report coverage',
        metrics='sampled physical-channel full illumination; RMSE, relRMSE, MAPE; epsilon=.01*FULL reference mean',
        uncertainty='paired seed bootstrap 95% CI, conditional on this fixed cohort; not spatial-population confidence',
        ancestry='exact initial target ID carried through existing reservoir choices; one tree; no temporal reuse',
        limitations=['different roots can still be correlated; equal roots do not imply identical shifted radiance',
            'root counts and root-weight concentration are diagnostics, not an independent-sample ESS',
            'shared-support results do not generalize to excluded targets or claim full-image performance',
            'gate acceptance is controlled; positive shifts and MIS weights remain outcomes',
            'varying residual can also change angular/channel composition; recorded IDs permit stratified analysis'],
        performance='diagnostic enumeration/sidecars/forks are excluded from production timing claims',
        retention='compact cohort buffers, summaries and hashes only; no full image or reservoir dumps',
        referenceNoise='existing matching 16384-SPP nominal reference; estimated RMSE noise 0.0038263254',
        rendererStarted=False)
    common.write(out/'plan.json',plan)
    # Copy the validated diffuse-emitter runtime, then update ONLY this diagnostic's module/binary.
    runtime=out/'runtime'
    shutil.copytree(prior['runtime'],runtime,ignore=shutil.ignore_patterns('*.log','*.pdb','*.lib','*.exp','*.ilk','*.pyc','__pycache__','.shadercache'))
    deploy=FALCOR/'build/windows-ninja-msvc/bin/Release'
    shutil.copy2(deploy/'plugins/PathTracer.dll',runtime/'plugins/PathTracer.dll')
    module=FALCOR/'Source/Modules/ReSTIRPathTracing'
    changed=('LFReuse.cs.slang','LFProximitySelect.slang','LFProximityProbe.cs.slang')
    for name in changed: shutil.copy2(module/name,runtime/'shaders/ReSTIRPathTracing'/name)
    # Freeze sources needed to audit the setup. Do not patch previous completed campaigns.
    sources=[module/n for n in (*changed,'ReSTIRPathTracingLF.cpp','ReSTIRPathTracing.h','LFEPINominal.slang','LFCompatibility.slang')]
    sources += [FALCOR/'Source/RenderPasses/PathTracer/PathTracer.cpp']
    for p in sources:
        target=out/'source'/p.relative_to(FALCOR);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    scripts=('nominal_proximity_experiment.py','render_nominal_proximity.py','nominal_band_sweep.py')
    for name in scripts: shutil.copy2(SOURCE/name,out/name)
    reference=prior['reference']
    assert common.digest(reference['path'])==reference['sha256']
    manifest=dict(schema=1,project='Falcor9',createdUTC=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        runtime=str(runtime),runtimeHashes=common.tree_hashes(runtime),reference=reference,
        numpyPath=prior['numpyPath'],camera=prior['camera'],prior=str(PRIOR),
        files={n:common.digest(out/n) for n in (*scripts,'config.json','plan.json','cornell_box.pyscene','calibration.json')},
        sources={str(p):common.digest(p) for p in sources},rendererStarted=False)
    common.write(out/'manifest.json',manifest)
    common.write(out/'setup.json',dict(prepared=True,rendererLaunched=False,gpuValidation='pending',
        expectedCaptureBytesPerSeed=len(sample_ids())*(6*25*16+4),expectedSeeds=len(SEEDS)))
    print('Prepared without rendering:',out)


def verify(out):
    m=common.read(out/'manifest.json')
    for name,digest in m['files'].items():
        assert common.digest(out/name)==digest,('Changed setup',name)
    assert common.tree_hashes(Path(m['runtime']))==m['runtimeHashes'],'Changed frozen runtime'
    assert common.digest(m['reference']['path'])==m['reference']['sha256'],'Changed reference'
    return m


def launch(out,phase):
    m=verify(out)
    if phase=='run':
        validation=common.read(out/'validation-completion.json')
        assert validation['passed'] and validation['manifestID']==common.identity(m)
    modes=('plain','oracle') if phase=='validate' else ('capture',)
    common.write(out/'execution-status.json',dict(phase=phase,rendererStarting=True,manifestID=common.identity(m)))
    for mode in modes:
        common.check_space(out)
        env={k:v for k,v in os.environ.items() if not k.startswith(('LF_','SV_','FALCOR_'))}
        env.update(LF_PROXIMITY_OUT=str(out),LF_PROXIMITY_MODE=mode,
            FALCOR_DEVMODE='0',PYTHONDONTWRITEBYTECODE='1',TMP=str(out/'scratch'),TEMP=str(out/'scratch'))
        (out/'scratch').mkdir(exist_ok=True)
        if mode!='plain':env['LF_NOMINAL_PROXIMITY_FORK']='1'
        if mode=='oracle':env['LF_PROXIMITY_ORACLE']='1'
        with (out/f'{mode}.log').open('w') as log:
            subprocess.run([str(Path(m['runtime'])/'Mogwai.exe'),'--headless','--device-type','d3d12',
                '--script',str(out/'render_nominal_proximity.py')],cwd=m['runtime'],env=env,
                stdout=log,stderr=subprocess.STDOUT,check=True)
    if phase=='validate':
        a=common.read(out/'plain.json');b=common.read(out/'oracle.json')
        assert a['imageSHA256']==b['imageSHA256']==b['forkImageSHA256'],'Instrumentation changed normal output'
        assert b['passed'] and b['oracleEnabled']
        common.write(out/'validation-completion.json',dict(passed=True,manifestID=common.identity(m),
            productionImageBitwise=True,compiledFullRowOracle=True,probeMatchesGather=True))
    else:
        for seed in SEEDS: assert (out/f'captures/{seed}.json').exists()
        common.write(out/'render-completion.json',dict(complete=True,seeds=SEEDS,manifestID=common.identity(m)))
        analyze(out)


def load_capture(path):
    import numpy as np
    meta=common.read(path.with_suffix('.json'));n=meta['sampleCount']
    for key in ('probeMismatches','supportMismatches','selectionErrors','invalidRoots'):
        assert all(meta[key+str(i)]==0 for i in range(6)),key
    head=np.fromfile(path,dtype='<f4').reshape(6,n,4,4)
    inputs=np.fromfile(str(path)+'.samples.f32',dtype='<f4').reshape(6,n,7,3,4)
    emission=np.fromfile(str(path)+'.emission.f32',dtype='<f4')
    ids=head[:,:,1,3].copy().view('<u4'); expected=sample_ids(meta['targetCount'])
    assert np.array_equal(ids,np.broadcast_to(expected,ids.shape))
    assert len(emission)==n
    return meta,head,inputs,emission


def metrics(image,ref,epsilon):
    import numpy as np
    d=np.asarray(image,dtype=np.float64)-ref;r=d/(ref+epsilon)
    assert np.isfinite(r).all()
    return dict(RMSE=float(np.sqrt(np.mean(d*d))),relRMSE=float(np.sqrt(np.mean(r*r))),MAPE=float(np.mean(abs(r))))


def lineage(weights,roots):
    """Positive input roots and concentration after combining weights of identical roots."""
    import numpy as np
    w=np.asarray(weights,dtype=np.float64);roots=np.asarray(roots)
    positive=w>0
    assert not np.any(positive & (roots==INVALID))
    same=roots[...,None]==roots[:,None,:]
    positive_pairs=positive[...,None]&positive[:,None,:]
    duplicate_pairs=np.triu(same&positive_pairs,k=1).sum((1,2))
    earlier=np.tril(same&positive_pairs,k=-1).any(2)
    unique=(positive&~earlier).sum(1)
    denom=(w[...,None]*w[:,None,:]*same).sum((1,2))
    concentration=np.divide(w.sum(1)**2,denom,out=np.zeros(len(w)),where=denom>0)
    return dict(meanPositiveInputs=float(positive.sum(1).mean()),meanDistinctRoots=float(unique.mean()),
        fractionWithDuplicateRoots=float((duplicate_pairs>0).mean()),meanRootWeightConcentration=float(concentration.mean()))


def masked_lineage(selected, mask):
    # Slice scalar fields BEFORE boolean target indexing. Mixing the boolean
    # index with separated scalar indices moves the target axis ahead of seeds.
    weights = selected[:, :, :, 0, 0][:, mask, :]
    roots = selected[:, :, :, 0, 2].copy().view('<u4')[:, mask, :]
    assert weights.shape == roots.shape
    return lineage(weights.reshape(-1, 7), roots.reshape(-1, 7))


def analyze(out):
    import numpy as np
    m=verify(out);reference=np.load(m['reference']['path'],mmap_mode='r')
    ids=sample_ids();ref=np.asarray(reference).reshape(-1)[ids].astype(np.float64)
    epsilon=.01*float(np.mean(reference,dtype=np.float64))
    data=[load_capture(out/f'captures/{s}.f32') for s in SEEDS]
    views=np.fromfile(data[0][0]['nominalMap'],dtype='u1')
    assert len(views)>=11059200 and np.all(views[:11059200]<66)
    head=np.stack([d[1] for d in data]);population=head[:,:,:,0,3]
    # Point geometry is seed-independent. A moving eligibility mask would confound this test.
    assert np.array_equal(population,np.broadcast_to(population[:1],population.shape))
    assert np.array_equal(population[:,0:3],population[:,3:6])
    assert np.all(np.diff(population[:,:3],axis=1)>=0),'Nested bands are not nested'
    masks={k:np.all(population[:,0:3]>=k,axis=(0,1)) for k in (3,6)}
    np.savez_compressed(out/'common-masks.npz',targets=ids,mask3=masks[3],mask6=masks[6])
    images=np.stack([np.add(d[1][:,:,0,1],d[3][None,:],dtype=np.float32) for d in data])
    results=[];raw_metrics={}
    for a,arm in enumerate(ARMS):
        mask=masks[arm['neighbors']]
        if not np.any(mask):
            results.append(dict(**arm,targets=0,conclusion='No common full-count targets'));continue
        per_seed=[metrics(image[a,mask],ref[mask],epsilon) for image in images]
        raw_metrics[a]=per_seed
        selected=np.stack([d[2][a] for d in data])
        source_ids=selected[:,:,:,0,3].copy().view('<u4')
        valid=source_ids!=INVALID
        assert np.all(head[:,a,mask,0,2]==arm['neighbors'])
        distances=np.linalg.norm(selected[:,:,:,1,:3]-head[:,a,:,None,1,:3],axis=-1)
        gate_valid=valid[:,:,:6]&mask[None,:,None]
        shifts=gate_valid & (selected[:,:,:6,1,3]>0) & (selected[:,:,:6,2,3]>0)
        safe=np.where(valid,source_ids,0)
        dv=views[safe].astype(np.int32)-views[ids][None,:,None].astype(np.int32)
        dy=(safe//4320).astype(np.int32)-(ids//4320)[None,:,None].astype(np.int32)
        # Match the shader's staged FP32 address residual, then convert to logical pixels.
        dx=np.float32((safe%4320).astype('f4')-head[:,a,:,None,3,0])
        shear=np.float32(np.float32(3)*head[:,a,:,None,3,3])
        residual=np.float32(dx-np.float32(shear*dv.astype('f4')))/np.float32(3)
        assert np.all(abs(dv[:,:,:6][gate_valid])<=4) and np.all(abs(dy[:,:,:6][gate_valid])<=1)
        assert np.all(abs(residual[:,:,:6][gate_valid])<=arm['residualPixels'])
        measured=distances[:,:,:6][gate_valid]
        lin=masked_lineage(selected, mask)
        channels={str(c):[metrics(image[a,mask&(ids%3==c)],ref[mask&(ids%3==c)],epsilon)
                          for image in images] for c in range(3) if np.any(mask&(ids%3==c))}
        results.append(dict(**arm,targets=int(mask.sum()),cohortTargets=len(mask),coverage=float(mask.mean()),
            metrics={key:float(np.mean([v[key] for v in per_seed])) for key in common.METRICS},perSeed=per_seed,
            perChannel=channels,meanSeedVariance=float(np.var(images[:,a,mask].astype('f8'),axis=0,ddof=1).mean()),
            hitDistanceMeters=dict(mean=float(measured.mean()),p50=float(np.median(measured)),p95=float(np.quantile(measured,.95))),
            meanAbsViewOffset=float(abs(dv[:,:,:6][gate_valid]).mean()),
            meanAbsEPIResidualPixels=float(abs(residual[:,:,:6][gate_valid]).mean()),
            sameViewFraction=float((dv[:,:,:6][gate_valid]==0).mean()),
            sameChannelFraction=float(((safe[:,:,:6]%3)==(ids%3)[None,:,None])[gate_valid].mean()),
            positiveShiftFraction=float(shifts.sum()/gate_valid.sum()),ancestry=lin))
    # Paired bootstrap over seeds; does not treat spatially correlated subpixels as independent trials.
    rng=np.random.default_rng(99117);resamples=rng.integers(0,len(SEEDS),(10000,len(SEEDS)))
    comparisons=[]
    for k,base in ((3,0),(6,3)):
        if base not in raw_metrics:continue
        for a in (base+1,base+2):
            for metric in common.METRICS:
                delta=np.array([raw_metrics[a][i][metric]-raw_metrics[base][i][metric] for i in range(len(SEEDS))])
                comparisons.append(dict(neighbors=k,broad=ARMS[a]['residualPixels'],tight=2,metric=metric,
                    broadMinusTight=float(delta.mean()),seedBootstrap95=np.quantile(delta[resamples].mean(1),[.025,.975]).tolist()))
    common.write(out/'results.json',dict(rows=results,pairedComparisons=comparisons,epsilon=epsilon,
        scope='fixed sampled cohort, full illumination, physical channels, common geometry masks; not full-image timing'))
    print('Analyzed:',out/'results.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','verify','validate','run','analyze'));p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();out=common.inside_d(a.out)
    if a.action=='prepare':prepare(out)
    elif a.action=='verify':verify(out);print('Frozen setup verified; no renders')
    elif a.action=='analyze':analyze(out)
    else:launch(out,a.action)
