"""Score EPI-8 and extend the error, timing and correlation comparisons."""
from datetime import datetime, timezone
from pathlib import Path
import math
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_epi8_extension import DEST, ARMS
from benchmark_quilt_lambertian_support import OUT
from benchmark_quilt_view_ablation import SEEDS
from benchmark_quilt_donor_correlation import SEEDS as PROBE_SEEDS
from analyze_quilt_lambertian_support import geometry, student_t_quantile
from single_view_equal_time import read, write, rgb, sha
from epi_transport_probe import read_rich
import analyze_quilt_noise_correlation as noise
import analyze_quilt_donor_correlation as neighbors

ANALYSIS=DEST/'analysis'
LABELS={a:('Spatial-only' if a=='spatial_r10' else a.upper().replace('_','-')) for a in ARMS}
LUMA=np.array([.299,.587,.114])


def paired_difference(a,b,adjusted=True):
    a,b=np.asarray(a),np.asarray(b);d=a-b
    t=student_t_quantile(1-.05/(2*(3 if adjusted else 1)),len(d)-1)
    margin=float(t*d.std(ddof=1)/math.sqrt(len(d)))
    return dict(difference=float(d.mean()),ci95=[float(d.mean()-margin),float(d.mean()+margin)],
                relativeMSEChangePercent=float(100*(a.mean()/b.mean()-1)),seedsLower=int((d<0).sum()),
                familyAdjustment=3 if adjusted else 1)


def quality():
    if (ANALYSIS/'quality.json').exists():return read(ANALYSIS/'quality.json')
    module,g,masks=geometry();halves=[];inputs=[]
    for half in range(2):
        acc=np.zeros((4092,4092,3),'f8')
        for batch in range(2):
            folder=OUT/f'reference/half{half}/batch{batch}'
            path=folder/read(folder/'reference.json')['image'];acc+=rgb(path)
            inputs.append(dict(path=str(path),sha256=sha(path)))
        halves.append(acc/2)
    reference=(halves[0]+halves[1])/2;reference_noise=(halves[0]-halves[1])/2;del halves
    emitter=np.load(OUT/'analysis/primary-emitter-mask.npz')['mask'];expected=np.array([85.,60.,20.])
    assert np.max(abs(reference.reshape(-1,3)[emitter]-expected))<1e-5
    reference.reshape(-1,3)[emitter]-=expected
    refnoise={'full':float(np.mean(reference_noise**2))}
    for name,mask in masks.items():refnoise[name]=float(np.mean(reference_noise.reshape(-1,3)[g['target'][mask]]**2))
    regions={name:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for name in ['full']+list(masks)}
    rows=read(DEST/'quality/epi_8/samples.json');assert [r['seed'] for r in rows]==SEEDS
    emitter_checks=[];per_view=[]
    for row in rows:
        path=DEST/'quality/epi_8'/row['image'];image=rgb(path).astype('f8')
        err=float(np.max(abs(image.reshape(-1,3)[emitter]-expected)));assert err<1e-5
        emitter_checks.append(err);image.reshape(-1,3)[emitter]-=expected
        e=image-reference;del image
        for name,r in regions.items():
            er=e if name=='full' else e.reshape(-1,3)[g['target'][masks[name]]]
            nr=reference_noise if name=='full' else reference_noise.reshape(-1,3)[g['target'][masks[name]]]
            mse=float(np.mean(er*er));cross=float(np.mean(er*nr))
            r['perSeedMSE'].append(mse);r['perSeedMSEHalfA'].append(mse+refnoise[name]-2*cross)
            r['perSeedMSEHalfB'].append(mse+refnoise[name]+2*cross)
        per_view.append((e*e).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
        inputs.append(dict(path=str(path),seed=row['seed'],sha256=sha(path)))
        print('Scored EPI-8 seed '+str(row['seed']),flush=True)
    for r in regions.values():r['MSE']=float(np.mean(r['perSeedMSE']));r['RMSE']=math.sqrt(r['MSE'])
    old=read(OUT/'analysis/scores.json');comparisons={}
    for baseline in ['spatial_r10','epi_6','epi_12']:
        comparisons[baseline]={}
        for name,r in regions.items():
            b=old['arms'][baseline]['regions'][name]
            c=paired_difference(r['perSeedMSE'],b['perSeedMSE'],name=='full')
            c['referenceHalfComparisons']=[paired_difference(r[k],b[k],name=='full') for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            def sign(v):return -1 if v['ci95'][1]<0 else 1 if v['ci95'][0]>0 else 0
            c['referenceHalfConclusionStable']=all(sign(x)==sign(c) for x in c['referenceHalfComparisons'])
            comparisons[baseline][name]=c
    gates={name:math.sqrt(refnoise[name]/r['MSE']) for name,r in regions.items()}
    assert all(v<=.05 for v in gates.values()),gates
    result=dict(regions=regions,comparisons=comparisons,seeds=SEEDS,perViewMSE=per_view,referenceSPP=4096,
        referenceNoiseRMSEFraction=gates,referenceNoisePassed=True,primaryEmissionMaxErrors=emitter_checks,inputs=inputs)
    write(ANALYSIS/'quality.json',result);return result


def neighbor_selection():
    module,g,_=geometry();records=[]
    folder=DEST/'neighbors/epi_8';rows=read(folder/'samples.json')
    for i,row in enumerate(rows):
        ids=np.fromfile(folder/f'neighbors-{i:02d}.u32','<u4').reshape(len(g['target']),6)
        valid=ids!=0xffffffff;safe=np.where(valid,ids,0).astype('i8');x,y,view=module.coords(safe)
        assert np.array_equal(valid.sum(axis=1),np.minimum(6,g['eligible']))
        width=np.minimum(g['end']-g['first'],9);own=g['view']
        first=np.clip(np.maximum(own-width//2,0),g['first'],g['end']-width)
        assert np.all(((view>=first[:,None])&(view<first[:,None]+width[:,None])&(view!=own[:,None]))[valid])
        assert np.all((y==g['y'][:,None])[valid])
        expected=np.floor(g['x'].astype('f4')[:,None]+g['shear'][:,None]*(view-own[:,None]).astype('f4')+np.float32(.5)).astype('i8')
        assert np.all((x==expected)[valid])
        for slot in range(1,6):assert not np.any(valid[:,slot]&np.any(ids[:,slot,None]==ids[:,:slot],axis=1))
        records.append(dict(seed=row['seed'],inBoundsFraction=float(valid.mean()),
            sampledUnderfilledTargets=int(np.sum(valid.sum(axis=1)<6)),
            meanViewGap=float(abs(view-own[:,None])[valid].mean()),
            fullFrameUnavailableSlots=row['statistics']['neighborOutOfBounds']))
    result=dict(selectionChecksPassed=True,records=records)
    write(ANALYSIS/'neighbor-selection.json',result);return result


def output_correlation():
    destination=ANALYSIS/'output-correlation';destination.mkdir(exist_ok=True)
    if (destination/'epi_8.json').exists():return read(destination/'epi_8.json')
    original=OUT/'analysis/noise-correlation';metadata=read(original/'pair-metadata.json')
    archive=np.load(original/'pairs.npz');ids=archive['sampledPixelIDs'];groups=[]
    for key in metadata:
        if key=='spatial_1':continue
        pi=archive[key+'_p'];qi=archive[key+'_q']
        groups.append(dict(key=key,pi=pi,qi=qi,masks=dict(surface_pairs=np.ones(len(pi),bool),
            same_plane=archive[key+'_same'],all65_same_plane=archive[key+'_all65'])))
    # Reuse the exact estimator and exact pair populations from the prior audit.
    noise.OUT=DEST;noise.DEST=destination
    result=noise.measure_arm('epi_8',groups,ids,metadata,SEEDS)
    write(destination/'provenance.json',dict(pairArchive=str(original/'pairs.npz'),pairSHA256=sha(original/'pairs.npz'),
        analyzerSource=str(Path(noise.__file__)),analyzerSHA256=sha(Path(noise.__file__))))
    return result


def incoming_correlation():
    path=ANALYSIS/'incoming-correlation.json'
    if path.exists():return read(path)
    folder=DEST/'probes/epi_8';hs=[];ds=[];inputs=[]
    original=read(OUT/'analysis/donor-correlation/probe-inputs.json')['arms']['spatial_r10']
    assert [r['seed'] for r in read(folder/'samples.json')]==PROBE_SEEDS
    for i,seed in enumerate(PROBE_SEEDS):
        p=folder/f'neighbors-{i:02d}.u32';h,d=read_rich(p)
        oh,_=read_rich(Path(original[i]['path']))
        for key in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
            assert np.array_equal(h[key],oh[key]),(seed,key)
        hs.append(h);ds.append(d);inputs.append(dict(seed=seed,path=str(p),sha256=sha(p)))
    h={k:np.stack([r[k] for r in hs]) for k in hs[0]};d={k:np.stack([r[k] for r in ds]) for k in ds[0]}
    _,_,_,masks=neighbors.geometry_masks(h['targetID'][0])
    valid=d['sourceID']!=0xffffffff;assert np.all(valid[:,masks[neighbors.PRIMARY]])
    source=neighbors.rgb_fields(d,'source')*d['sourceWeight'][...,None]
    shifted=neighbors.rgb_fields(d,'shifted')*(d['sourceWeight']*d['jacobian'])[...,None]
    weighted=shifted*(d['correction']*d['forwardMIS'])[...,None]/7
    central=neighbors.rgb_fields(h,'central')*h['centralWeight'][...,None]
    central_weighted=central*h['centralMIS'][...,None]/7
    reference=rgb(OUT/'reference.exr').reshape(-1,3).astype('f8')
    emitter=np.load(OUT/'analysis/primary-emitter-mask.npz')['mask'];reference[emitter]-=[85.,60.,20.]
    source_ref=np.where(valid[...,None],reference[np.where(valid,d['sourceID'],0)],0)
    values=dict(source=source,source_pt_residual=source-source_ref,shift_before_mis=shifted,weighted_donor=weighted)
    assert all(np.isfinite(v).all() for v in values.values())
    predicted=central_weighted+weighted.sum(axis=2)
    actual=neighbors.rgb_fields(h,'result')*h['resultWeight'][...,None]
    error=abs(actual@LUMA-predicted@LUMA);assert np.all(error<5e-5*np.maximum(1,abs(actual@LUMA)))
    cohorts={}
    for name,mask in masks.items():
        stages={stage:dict(luminance=neighbors.measure((v[:,mask]@LUMA)[...,None]),rgb=neighbors.measure(v[:,mask])) for stage,v in values.items()}
        cohorts[name]=dict(targetCount=int(mask.sum()),stages=stages,counts=neighbors.diagnostic_counts(h,d,mask,weighted))
    result=dict(cohorts=cohorts,seeds=PROBE_SEEDS,inputs=inputs,pairedInitialPathsBitwiseEqual=True,
        maxLuminanceReconstructionError=float(error.max()),analyzerSourceSHA256=sha(Path(neighbors.__file__)))
    write(path,result);return result


def report(q,selection,output,incoming):
    old=read(OUT/'analysis/summary.json');old_rows={r['arm']:r for r in old['rows']}
    times=read(DEST/'timings.json');original_noise=OUT/'analysis/noise-correlation'
    previous_incoming=read(OUT/'analysis/donor-correlation/summary.json')['arms']
    baseline=old_rows['spatial_r10']['MSE'];rows=[]
    for arm in ARMS:
        quality_result=q['regions']['full'] if arm=='epi_8' else old_rows[arm]
        no=output if arm=='epi_8' else read(original_noise/f'{arm}.json')
        inc=incoming if arm=='epi_8' else previous_incoming[arm]
        neighbor=inc['cohorts'][neighbors.PRIMARY]['stages']['shift_before_mis']['luminance']
        row=dict(arm=arm,MSE=quality_result['MSE'],RMSE=quality_result['RMSE'],
            MSEChangePercent=100*(quality_result['MSE']/baseline-1),medianMs=times[arm]['medianMs'],
            p90Ms=times[arm]['p90Ms'],timingCV=times[arm]['processMedianCV'],
            angularOutputCorrelation=no['results']['angular_1']['same_plane']['luminance']['rho'],
            withinViewOutputCorrelation=no['results']['spatial_1']['same_plane']['luminance']['rho'],
            incomingNeighborCorrelation=neighbor['pooledRho'],incomingNeighborCorrelationCI95=neighbor['pooledRhoCI95'],
            varianceEquivalentNeighbors=neighbor['equivalentCount'],varianceEquivalentNeighborsCI95=neighbor['equivalentCountCI95'])
        rows.append(row)
    result=dict(createdUTC=datetime.now(timezone.utc).isoformat(),rows=rows,qualityComparisons=q['comparisons'],
        primaryReferenceNoisePassed=q['referenceNoisePassed'],neighborSelection=selection,
        primaryEmissionSeparated=True,qualitySeeds=SEEDS,correlationProbeSeeds=PROBE_SEEDS,
        note='EPI-8 is a follow-up extension. Other quality and correlation measurements are reused; all six timings are refreshed together.',
        planSHA256=sha(DEST/'plan.json'),analyzerSHA256=sha(Path(__file__)))
    write(ANALYSIS/'summary.json',result)
    colors=['#555e6b','#2563eb','#f59e0b','#0891b2','#7c3aed','#db2777']
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.7))
    labels=[LABELS[a] for a in ARMS]
    axes[0].bar(labels,[r['MSEChangePercent'] for r in rows],color=colors);axes[0].axhline(0,color='black',lw=.8)
    axes[0].set_ylabel('MSE change versus spatial-only (%)');axes[0].set_title('8 paired quality seeds')
    axes[1].bar(labels,[r['medianMs'] for r in rows],color=colors);axes[1].set_ylabel('Complete-quilt frame latency (ms)')
    axes[1].set_title('Refreshed timings · 3 processes per method')
    for ax in axes:ax.tick_params(axis='x',rotation=15)
    fig.suptitle('Falcor 9.0 · Lambertian Cornell · 18.409 mm/view · six neighbors')
    fig.tight_layout();fig.savefig(ANALYSIS/'comparison.png',dpi=180);plt.close(fig)
    table=''.join(f'<tr><td>{LABELS[r["arm"]]}</td><td>{r["MSE"]:.8f}</td><td>{r["MSEChangePercent"]:+.2f}%</td><td>{r["medianMs"]:.3f}</td><td>{r["p90Ms"]:.3f}</td></tr>' for r in rows)
    corr=''.join(f'<tr><td>{LABELS[r["arm"]]}</td><td>{r["angularOutputCorrelation"]:.5f}</td><td>{r["withinViewOutputCorrelation"]:.5f}</td><td>{r["incomingNeighborCorrelation"]:+.5f}</td><td>{r["varianceEquivalentNeighbors"]:.3f}</td></tr>' for r in rows)
    contrast=''.join(f'<tr><td>EPI-8 / {LABELS[a]}</td><td>{v["full"]["relativeMSEChangePercent"]:+.3f}%</td><td>[{v["full"]["ci95"][0]:+.7f}, {v["full"]["ci95"][1]:+.7f}]</td><td>{v["full"]["seedsLower"]}/8</td></tr>' for a,v in q['comparisons'].items())
    html=f'''<!doctype html><html><head><meta charset="utf-8"><title>EPI-8 quilt benchmark</title><style>body{{font:16px/1.5 system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#202832}}table{{border-collapse:collapse;margin:20px 0;font-variant-numeric:tabular-nums}}th,td{{padding:8px 13px;border-bottom:1px solid #ddd;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}</style></head><body>
<h1>EPI-8 added to the Lambertian quilt benchmark</h1>
<p>Falcor 9.0, frozen original renderer and scene, 4092×4092 quilt, 18.409 mm/view, one fresh tree per pixel, six neighbors, one reuse round, temporal reuse off. EPI-8 selects six distinct other views from a centered/clamped pool of up to eight in-bounds views. Pure EPI projections; no disk offsets. The internal window parameter is nine, including the target.</p>
<p>Eight original paired quality seeds and the original independent 4096-spp PT reference are reused. Primary emission is separated. All six configurations were timed again together using three processes each, with 24 warmup and 16 measured frames after two seconds of preconditioning. The reported median is the median of the three process medians, matching the original protocol. Quality images for the five existing configurations are reused. This is a follow-up extension, not part of the original preregistered five-method comparison.</p>
<img src="comparison.png" alt="Error and refreshed timing with EPI-8">
<table><tr><th>Method</th><th>MSE</th><th>Versus spatial</th><th>Median ms</th><th>P90 ms</th></tr>{table}</table>
<h2>Paired quality comparisons</h2><p>Approximate paired Student-t intervals, adjusted over these three extension contrasts. Intervals are for absolute MSE differences. Both reference halves are checked separately; the reference-noise gate is unchanged.</p><table><tr><th>Comparison</th><th>MSE change</th><th>Adjusted 95% difference interval</th><th>Seeds with lower MSE</th></tr>{contrast}</table>
<h2>Correlation comparisons</h2><p>Final-output noise uses the exact geometry-selected pixel pairs and eight-seed estimator from the previous experiment. Incoming-neighbor covariance uses 16 seeds and the same 2,786 targets where every method has six geometrically available slots. Zero contributions remain included. Incoming statistics are after shifting and before MIS. Variance-equivalent count is not a literal count or proof of independence.</p><table><tr><th>Method</th><th>Adjacent-view output ρ</th><th>Adjacent-pixel output ρ</th><th>Incoming-neighbor ρ</th><th>Equivalent neighbors</th></tr>{corr}</table>
<h2>Validation</h2><p>Strict reduced-resolution transport validation passed with unchanged tolerances. Neighbor addresses, uniqueness, view exclusion, support membership and underfilled counts were checked. The instrumented EPI-8 HDR matches the quality HDR bit-for-bit. Captured initial target paths match the existing experiment for all 16 probe seeds. Runtime and scene hashes are verified before and after workers.</p>
<p><a href="summary.json">Extended table and comparisons</a> · <a href="quality.json">Per-seed quality and reference checks</a> · <a href="incoming-correlation.json">Incoming-neighbor measurements</a> · <a href="output-correlation/epi_8.json">Output correlation curves</a> · <a href="../plan.json">Extension plan</a></p></body></html>'''
    (ANALYSIS/'report.html').write_text(html,encoding='utf-8')
    print(json.dumps(rows,indent=2),flush=True)


def main():
    assert read(DEST/'render-completion.json')['complete']
    ANALYSIS.mkdir(exist_ok=True)
    q=quality();selection=neighbor_selection();output=output_correlation();incoming=incoming_correlation()
    report(q,selection,output,incoming)
    (ANALYSIS/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(DEST/'completion.json',dict(complete=True,report=str(ANALYSIS/'report.html'),
        analyzerSHA256=sha(Path(__file__)),timeUTC=datetime.now(timezone.utc).isoformat()))


if __name__=='__main__':main()
