"""Score the saved eight-seed EPIDirect run; render only a matching PT reference."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import numpy as np
ROOT=next(p/'Falcor' for p in Path(__file__).resolve().parents if (p/'Falcor/tests/light_field').is_dir())
sys.path.insert(0,str(ROOT/'tests/light_field'))
import benchmark_lf_baseline_ablation as b

OUT=ROOT.parent/'output/epi-direct-angular-geometry-jacobian/20261031-full-spacing'
PARENT=ROOT/'build/lf-diffuse-four-selectors/20261028-t1-r3-k6'
b.ROOT=ROOT;b.OUT=OUT
METRICS=['RMSE','relRMSE','MAPE']


def reference(chunks):
    refdir=OUT/'reference'
    halves=[];inputs=[]
    saved=b.read(OUT/'config.json')
    c=b.read(PARENT/'references/69p696mm/half-0-chunk-0/settings.json')
    c['scene']=saved['scene']
    c['options']['lightFieldOptions']['calibrationProfile']=saved['options']['lightFieldOptions']['calibrationProfile']
    for key in ['maxSurfaceBounces','maxDiffuseBounces','maxSpecularBounces','maxTransmissionBounces','useRussianRoulette','emissiveSampler']:
        assert c['options'][key]==saved['options'][key],key
    for key in ['representation','filter','interlacedViewMode','boundary','repurposing','primarySampling']:
        assert c['options']['lightFieldOptions'][key]==saved['options']['lightFieldOptions'][key],key
    assert not c['options']['useReSTIRPT'] and not c['options']['lightFieldOptions']['separatePrimaryEmission']
    assert c['options']['samplesPerPixel']==64 and c['dimensions']==saved['dimensions']
    for half in range(2):
        total=None
        for chunk in range(chunks):
            cc=copy.deepcopy(c)
            cc['seeds']=[50000000+half*100000000+1000003*i for i in range(128*chunk,128*(chunk+1))]
            assert not set(cc['seeds'])&set(saved['seeds'])
            folder=b.launch(f'reference/half-{half}-chunk-{chunk}',cc)
            meta=b.read(folder/'reference.json');assert meta['spp']==8192
            path=folder/meta['image'];image=b.rgb(path).astype('f8')
            total=image if total is None else total+image
            inputs.append(dict(path=str(path),sha256=b.sha(path),spp=8192,half=half,chunk=chunk))
        halves.append(total/chunks)
    ref=(halves[0]+halves[1])/2
    noise=(halves[0]-halves[1])/2
    epsilon=float(.01*ref.mean());den=ref+epsilon
    noiseMetrics=dict(RMSE=float(np.sqrt(np.mean(noise**2))),
                      relRMSE=float(np.sqrt(np.mean((noise/den)**2))),MAPE=float(np.mean(abs(noise)/den)))
    np.save(refdir/f'reference-{chunks*16384}.npy',ref)
    meta=dict(spp=chunks*16384,path=str(refdir/f'reference-{chunks*16384}.npy'),
              sha256=b.sha(refdir/f'reference-{chunks*16384}.npy'),epsilon=epsilon,
              noise=noiseMetrics,inputs=inputs,
              estimation='Reference=(A+B)/2; noise proxy=(A-B)/2 from independent equal-SPP halves.',
              sceneSHA256=b.sha(OUT/'cornell_box.pyscene'),calibrationSHA256=b.sha(OUT/'calibration.json'),
              materialShaderSHA256=b.sha(OUT/'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang'),
              transport='Matching three-bounce full-illumination PT. Primary emission included in both reference and scored images.')
    b.write(refdir/f'metadata-{chunks*16384}.json',meta)
    return ref,meta


def score(ref):
    folder=OUT/'id-control';samples=b.read(folder/'samples.json')
    assert len(samples)==8 and b.read(OUT/'validation.json')['passed']
    den=ref+.01*ref.mean();rows=[]
    for row in samples:
        path=folder/row['image'];im=b.rgb(path).astype('f8');assert im.shape==ref.shape
        error=im-ref
        rows.append(dict(seed=row['seed'],image=str(path),sha256=b.sha(path),
            RMSE=float(np.sqrt(np.mean(error**2))),relRMSE=float(np.sqrt(np.mean((error/den)**2))),
            MAPE=float(np.mean(abs(error)/den))))
    return rows


def main():
    audit=dict(createdUTC=datetime.now(timezone.utc).isoformat(),
        inputRun=str(OUT),operation='Matching reference + offline errors only; no rerender of EPIDirect, no time matching.',
        rejectedReferences={str(PARENT/'references/69p696mm/metadata.json'):'Different camera spacing: 1.056 mm/view.',
            str(ROOT/'build/lf-baseline-ablation/20261021-continuous/references/full/metadata.json'):'Different Cornell material/lighting model.',
            str(ROOT/'build/lf-quilt-lambertian-support/20261028/reference.exr'):'Quilt camera sampling, resolution and six-bounce transport differ.'})
    b.write(OUT/'error-scoring-plan.json',audit)
    history=[]
    for chunks in [1,2,4]:
        ref,meta=reference(chunks);rows=score(ref)
        means={k:float(np.mean([r[k] for r in rows])) for k in METRICS}
        ratios={k:meta['noise'][k]/min(r[k] for r in rows) for k in METRICS}
        history.append(dict(referenceSPP=meta['spp'],mean=means,noiseFractionOfSmallestSeedError=ratios))
        if max(ratios.values())<=.05:break
        b.status(f"Reference {meta['spp']} SPP needs extension",noiseFractions=ratios)
    rng=np.random.default_rng(20261031);indices=rng.integers(0,len(rows),(20000,len(rows)))
    summary={}
    for k in METRICS:
        a=np.array([r[k] for r in rows])
        summary[k]=dict(mean=float(a.mean()),sampleStdDev=float(a.std(ddof=1)),min=float(a.min()),max=float(a.max()),
                        meanBootstrap95=np.quantile(a[indices].mean(1),[.025,.975]).tolist())
    result=dict(settings=b.read(OUT/'manifest.json')['settings'],perSeed=rows,summary=summary,
        reference=meta,referenceConvergence=history,referenceNoiseFractionOfSmallestSeedError=ratios,
        referencePasses5Percent=max(ratios.values())<=.05,
        metrics='All full-image physical R/G/B subpixels independently in linear radiance, no luminance conversion. '
                'RMSE=sqrt(mean((I-R)^2)); relRMSE=sqrt(mean(((I-R)/(R+epsilon))^2)); MAPE=mean(abs(I-R)/(R+epsilon)); epsilon=.01*mean(R).',
        uncertainty='Bootstrap intervals describe variation of the mean across the eight saved seeds; exclude reference uncertainty.',
        frameTime=None,timeError=None,matchedPT=None,
        timingReason='Saved capture frames include diagnostic shader work; no suitable independent timing measurement for this configuration.')
    b.write(OUT/'errors.json',result)
    b.write(OUT/'reference/metadata.json',meta)
    lines=['# Saved optimized EPIDirect run: full-image error metrics','',result['settings'],'',
           f"Scored all eight saved images against a new matching {meta['spp']:,}-SPP PT reference. No EPIDirect images rerendered. No equal-time PT comparison.",'',
           '| Metric | Mean per-seed error | Across-seed SD | Bootstrap 95% interval of mean |','|---|---:|---:|---|']
    for k,s in summary.items():
        lo,hi=s['meanBootstrap95'];lines.append(f"| {k} | {s['mean']:.9f} | {s['sampleStdDev']:.9f} | [{lo:.9f}, {hi:.9f}] |")
    lines+=['',f"Mean MAPE as a percentage: {100*means['MAPE']:.5f}%.",'',
            '| Seed | RMSE | relRMSE | MAPE (fraction) |','|---|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['seed']} | {r['RMSE']:.9f} | {r['relRMSE']:.9f} | {r['MAPE']:.9f} |")
    lines+=['','## Definitions and reference validation','',result['metrics'],'',result['uncertainty'],'',
            f"Reference epsilon: {meta['epsilon']:.12g}. Noise proxy: {meta['noise']}. Noise relative to the smallest per-seed error: {ratios}. Passes 5% threshold: {result['referencePasses5Percent']}.",'',
            'Saved references with other materials, smaller spacing or quilt sampling were not used. See error-scoring-plan.json for exclusions and errors.json for exact inputs/hashes and reference convergence.','',
            'Full illumination includes camera-visible emission and reflected direct illumination. Primary emission separation changes the estimator, not what is scored.','',
            'No frame time, time-error or PT win/loss is inferred from instrumented capture times. These require a separate timing/matched-PT experiment.']
    (OUT/'ERRORS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if Path(__file__).resolve()!=OUT/'score-errors.py':shutil.copy2(__file__,OUT/'score-errors.py')
    b.status('Completed: offline errors against matching PT reference',referenceSPP=meta['spp'],mean=means)


if __name__=='__main__':main()
