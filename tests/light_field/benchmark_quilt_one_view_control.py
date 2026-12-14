"""One-view spatial-disk control, matched to emission-separated quilt runs.

Uses the original reference and eight seeds. Times all four view-window sizes
with primary emission separated, then captures only the new one-view images.
"""
import copy
from pathlib import Path
import shutil
import numpy as np
from benchmark_quilt_view_ablation import Campaign, ROOT, FAILURES, summarize, score_error
from single_view_equal_time import read,write,rgb,sha

BASE=ROOT/'build/lf-quilt-view-ablation/20261022'
PREVIOUS=ROOT/'build/lf-quilt-view-investigation/emission-separated'
OUT=ROOT/'build/lf-quilt-one-view-control/20261022'
ARMS=['quilt1','quilt8','quilt32','quilt66']


def run():
    campaign=Campaign(BASE)
    OUT.mkdir(parents=True,exist_ok=True)
    configs={a:read(PREVIOUS/'quality'/a/'settings.json') for a in ARMS[1:]}
    configs['quilt1']=copy.deepcopy(configs['quilt8'])
    configs['quilt1']['arm']='quilt1'
    configs['quilt1']['options']['lightFieldOptions']['quiltViewCount']=1
    for a,c in configs.items():
        expected=copy.deepcopy(configs['quilt8']);expected['arm']=a
        expected['options']['lightFieldOptions']['quiltViewCount']=int(a[5:])
        assert c==expected
        assert c['options']['lightFieldOptions']['separatePrimaryEmission']
        assert c['options']['reSTIRPathTracingOptions']['sampleDI']
    for name in ['worker.py','native-device-camera.json']:
        if not (OUT/name).exists():shutil.copy2(BASE/name,OUT/name)
        assert sha(OUT/name)==sha(BASE/name)
    campaign.out=OUT
    protocol=dict(parent=str(PREVIOUS),reference=str(BASE/'reference.exr'),referenceSHA256=sha(BASE/'reference.exr'),
        rendererHashes=campaign.manifest['rendererHashes'],seeds=configs['quilt1']['seeds'],
        description='Native 66-view quilt, radius10, six fixed proposals, Point/Hybrid, primary emission separated, DI reused, temporal off. N=1 selects only the target view.',
        quality='Eight new N=1 seeds; reuse the same eight-seed emission-separated N=8/32/66 captures.',
        timing='All four sizes freshly timed: three rotating repetitions, 2 s precondition, 24 warmup, 16 fenced frames, no profiler/capture/statistics readback.')
    if (OUT/'protocol.json').exists():assert read(OUT/'protocol.json')==protocol
    else:write(OUT/'protocol.json',protocol)

    if not (OUT/'validation.json').exists():
        cfg=copy.deepcopy(configs['quilt1'])
        cfg.update(phase='validation',dimensions=[352,192],seeds=[713,714,715])
        cfg['options']['lightFieldOptions']['validateTransport']=True
        f=campaign.launch('validation/quilt1',cfg)
        rows=read(f/'samples.json')
        for r in rows:
            s=r['statistics'];assert s['reuseInverseTests']>0
            assert all(s[k]==0 for k in FAILURES) and s['temporalDomains']==0
            rgb(f/r['image'],[352,192])
        write(OUT/'validation.json',dict(passed=True,strictHybridTransport=True,frames=3))

    for repetition in range(3):
        order=ARMS[repetition:]+ARMS[:repetition]
        for arm in order:
            cfg=copy.deepcopy(configs[arm]);cfg.update(phase='timing',seeds=[])
            campaign.launch(f'timing/{arm}/{repetition}',cfg)
    timings={a:summarize([read(OUT/f'timing/{a}/{i}/timing.json')['samplesMs'] for i in range(3)]) for a in ARMS}
    write(OUT/'timings.json',timings)

    # The separated-emission diagnostic also exports ~1.75 GiB of full buffers.
    # Bound temporary disk use by exporting one seed per worker, retaining only
    # the selected addresses and counters needed by this experiment.
    diagnostics=[];diagnostic_samples=[]
    for i,seed in enumerate(configs['quilt1']['seeds'][:3]):
        cfg=copy.deepcopy(configs['quilt1']);cfg.update(phase='diagnostics',seeds=[seed])
        cfg['options']['lightFieldOptions'].update(neighborDiagnosticSamples=4096,measureReuseSuccess=True)
        f=campaign.launch(f'diagnostics-bounded/quilt1/{i}',cfg)
        row=read(f/'samples.json')[0]
        discarded=[]
        for suffix in ('.primary-emission.f32','.reservoirs.bin'):
            p=(f/('neighbors-00.u32'+suffix)).resolve()
            assert p.is_relative_to(OUT.resolve())
            if p.exists():
                discarded.append(dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,
                    reason='Temporary full-buffer sidecar; this control uses only neighbor addresses and counters'))
        if discarded:write(f/'discarded-temporary-dumps.json',discarded)
        for item in discarded:(OUT/item['path']).unlink()
        meta=row['neighbors'];assert meta['slots']==6 and meta['rounds']==1
        ids=np.fromfile(f/'neighbors-00.u32',dtype='<u4').reshape(meta['sampleCount'],6)
        valid=ids!=meta['invalidId'];assert valid.any()
        target=np.arange(meta['sampleCount'])*meta['sampleStride']
        own=(5-(target//4092)//682)*11+(target%4092)//372
        q=np.where(valid,ids,0)
        views=(5-(q//4092)//682)*11+(q%4092)//372
        assert np.all((views==own[:,None])[valid])
        assert row['statistics']['temporalDomains']==0
        diagnostics.append(dict(seed=row['seed'],sampledTargets=meta['sampleCount'],
            sameViewVerified=True,validFraction=float(valid.mean()),
            selfFraction=float(((ids==target[:,None])&valid).mean()),statistics=row['statistics']))
        diagnostic_samples.append(dict(row,sourceFolder=str(f.relative_to(OUT))))
    write(OUT/'diagnostics.json',diagnostics)
    write(OUT/'diagnostic-samples.json',diagnostic_samples)

    # Capture last: eight native EXRs occupy about1.25GiB; timing needs no images.
    f=campaign.launch('quality/quilt1',configs['quilt1'])
    reference=rgb(BASE/'reference.exr').astype('f8');emitter=reference.max(axis=2)>20
    masks={'all':np.ones(emitter.shape,dtype=bool),'emitter':emitter,'non_emitter':~emitter}
    epsilon=read(BASE/'reference.json')['epsilon']
    samples=[]
    for row in read(f/'samples.json'):
        a=rgb(f/row['image'],[4092,4092]).astype('f8');error=a-reference
        sq=np.mean(error*error,axis=2);relsq=np.mean((error/(reference+epsilon))**2,axis=2)
        samples.append(dict(seed=row['seed'],image=str((f/row['image']).relative_to(OUT)),sha256=sha(f/row['image']),
            **score_error(error,reference,epsilon),regions={k:dict(mse=float(sq[m].mean()),rmse=float(np.sqrt(sq[m].mean())),
                relmse=float(relsq[m].mean()),relrmse=float(np.sqrt(relsq[m].mean())),totalSSEShare=float(sq[m].sum()/sq.sum()))
                for k,m in masks.items()}))
    new=dict(samples=samples,RMSE=float(np.mean([r['RMSE'] for r in samples])),
        relRMSE=float(np.mean([r['relRMSE'] for r in samples])),
        perViewRMSE=np.mean([r['perViewRMSE'] for r in samples],axis=0).tolist(),
        regions={k:{metric:float(np.mean([r['regions'][k][metric] for r in samples]))
            for metric in ('mse','rmse','relmse','relrmse','totalSSEShare')} for k in masks})
    results={'quilt1':new,**read(PREVIOUS/'results.json')}
    write(OUT/'quality-metrics.json',results)
    rng=np.random.default_rng(20261023);bs=rng.integers(0,8,size=(20000,8))
    comparisons={}
    for a in ARMS[1:]:
        comparisons[a+'/quilt1']={}
        assert [r['seed'] for r in results[a]['samples']]==[r['seed'] for r in samples]
        for region in masks:
            x=np.array([r['regions'][region]['mse'] for r in results[a]['samples']])
            y=np.array([r['regions'][region]['mse'] for r in samples])
            ratios=x[bs].mean(axis=1)/y[bs].mean(axis=1)
            comparisons[a+'/quilt1'][region]=dict(mseRatio=float(x.mean()/y.mean()),
                ci95=np.percentile(ratios,[2.5,97.5]).tolist(),seedsWon=int((x<y).sum()))
    write(OUT/'paired-comparisons.json',comparisons)
    campaign.check_runtime()
    assert sha(BASE/'reference.exr')==protocol['referenceSHA256']
    write(OUT/'completion.json',dict(complete=True,rendererUnchanged=True,sameViewVerified=True,newQualityImages=8))
    campaign.progress('One-view control rendering and scoring complete')
    print({a:dict(ms=timings[a]['medianMs'],RMSE=results[a]['RMSE'],relRMSE=results[a]['relRMSE']) for a in ARMS},flush=True)
    print(comparisons,flush=True)


if __name__=='__main__':run()
