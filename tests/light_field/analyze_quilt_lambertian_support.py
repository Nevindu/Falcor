"""Score the strict Lambertian campaign, with paired seed-level uncertainty."""
import argparse
import importlib.util
import math
from functools import lru_cache
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from single_view_equal_time import read, write, rgb, sha
from benchmark_quilt_lambertian_support import ROOT, OUT, PARENT, ARMS, SUPPORT
from epi_transport_probe import read_rich

W=4092; TW=372; TH=682
LUMA=np.array([.299,.587,.114])
PAIRS=[(a,'spatial_r10') for a in ARMS[1:]]+[
    ('epi_12','epi_6'),('epi_32','epi_12'),('epi_65','epi_32'),('epi_65','epi_6')]


@lru_cache(None)
def student_t_quantile(probability,df):
    nodes,weights=np.polynomial.legendre.leggauss(128)
    coefficient=math.gamma((df+1)/2)/(math.sqrt(df*math.pi)*math.gamma(df/2))
    lo,hi=0.,32.
    for _ in range(64):
        mid=(lo+hi)/2;x=(nodes+1)*mid/2
        cdf=.5+mid/2*np.sum(weights*coefficient*(1+x*x/df)**(-(df+1)/2))
        if cdf<probability:lo=mid
        else:hi=mid
    return (lo+hi)/2


def geometry():
    spec=importlib.util.spec_from_file_location('cornell_geometry',PARENT/'investigation-existing/analyze.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    g=dict(np.load(PARENT/'eligible-views.npz'))
    v=np.load(PARENT/'investigation-existing/eligible65-visibility.npz')
    same=np.zeros(len(g['target']),bool);same[v['sampleIndex']]=v['samePlaneOtherCount']==65
    masks={'all65_same_plane':(g['eligible']==65)&same,
           'all65_some_other_surface':(g['eligible']==65)&~same,
           'under_six_eligible':g['eligible']<6}
    return module,g,masks


def ci_difference(a,b,adjusted=False):
    d=np.asarray(a,dtype='f8')-np.asarray(b,dtype='f8')
    confidence=student_t_quantile(1-.05/(2*(len(PAIRS) if adjusted else 1)),len(d)-1)
    half=float(confidence*d.std(ddof=1)/np.sqrt(len(d)))
    return dict(meanDifference=float(d.mean()),ci95=[float(d.mean()-half),float(d.mean()+half)],
                familyAdjusted=adjusted,seedsWon=int((d<0).sum()),ratio=float(np.mean(a)/np.mean(b)))


def primary_mask(module):
    path=OUT/'analysis/primary-emitter-mask.npz'
    if path.exists():return np.load(path)['mask']
    mask=np.zeros(W*W,bool)
    for begin in range(0,W*W,262144):
        ids=np.arange(begin,min(begin+262144,W*W),dtype='i8')
        _,obj,_,_=module.hit(ids);mask[ids]=obj==8
    np.savez_compressed(path,mask=mask)
    return mask


def score(module,g,masks):
    dest=OUT/'analysis';dest.mkdir(exist_ok=True)
    if (dest/'scores.json').exists():return read(dest/'scores.json')
    halves=[]
    for h in range(2):
        folders=sorted((OUT/f'reference/half{h}').glob('batch*'))
        acc=np.zeros((W,W,3),'f8')
        for folder in folders:acc+=rgb(folder/read(folder/'reference.json')['image'])
        halves.append(acc/len(folders))
    reference=(halves[0]+halves[1])*.5
    noise=(halves[0]-halves[1])*.5
    del halves
    emitter=primary_mask(module)
    expected=np.array([85.,60.,20.]);assert emitter.any()
    assert np.max(np.abs(reference.reshape(-1,3)[emitter]-expected))<1e-5
    # Subtract the deterministic camera-visible emission from every image and
    # reference. Secondary illumination from the emitter remains in the score.
    reference.reshape(-1,3)[emitter]-=expected
    noise_mse={'full':float(np.mean(noise**2))}
    for name,mask in masks.items():noise_mse[name]=float(np.mean(noise.reshape(-1,3)[g['target'][mask]]**2))
    results={};emitter_checks=[]
    for arm in ARMS:
        folder=OUT/'quality'/arm;rows=read(folder/'samples.json')
        assert len(rows)==8
        regions={name:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for name in ['full']+list(masks)}
        perview=[]
        for row in rows:
            image=rgb(folder/row['image']).astype('f8')
            error_light=float(np.max(np.abs(image.reshape(-1,3)[emitter]-expected)))
            assert error_light<1e-5,(arm,row['seed'],error_light)
            emitter_checks.append(dict(arm=arm,seed=row['seed'],maxPrimaryError=error_light))
            image.reshape(-1,3)[emitter]-=expected
            error=image-reference;del image
            full_mse=float(np.mean(error**2));cross=float(np.mean(error*noise))
            regions['full']['perSeedMSE'].append(full_mse)
            regions['full']['perSeedMSEHalfA'].append(full_mse+noise_mse['full']-2*cross)
            regions['full']['perSeedMSEHalfB'].append(full_mse+noise_mse['full']+2*cross)
            squared=error**2
            tiles=squared.reshape(6,TH,11,TW,3).mean(axis=(1,3,4))
            perview.append(tiles[::-1].reshape(66).tolist());del squared
            sample_error=error.reshape(-1,3)[g['target']]
            sample_noise=noise.reshape(-1,3)[g['target']]
            for name,mask in masks.items():
                mse=float(np.mean(sample_error[mask]**2));cr=float(np.mean(sample_error[mask]*sample_noise[mask]))
                regions[name]['perSeedMSE'].append(mse)
                regions[name]['perSeedMSEHalfA'].append(mse+noise_mse[name]-2*cr)
                regions[name]['perSeedMSEHalfB'].append(mse+noise_mse[name]+2*cr)
            del error
        for r in regions.values():
            r['MSE']=float(np.mean(r['perSeedMSE']));r['RMSE']=float(np.sqrt(r['MSE']))
        results[arm]=dict(regions=regions,perViewMSE=perview,seeds=[r['seed'] for r in rows])
        print('Scored '+arm,flush=True)
    gate={name:dict(referenceNoiseMSE=value,
        noiseRMSEFraction=float(np.sqrt(value/min(results[a]['regions'][name]['MSE'] for a in ARMS)))) for name,value in noise_mse.items()}
    result=dict(arms=results,referenceSPP=read(OUT/'reference.json')['spp'],referenceNoise=gate,
        referenceNoisePassed=all(v['noiseRMSEFraction']<=.05 for v in gate.values()),
        primaryEmissionChecks=emitter_checks,primaryEmitterPixels=int(emitter.sum()),
        cohortCounts={'full':W*W,**{k:int(v.sum()) for k,v in masks.items()}},
        cohortDefinition='Diagnostic regions use the fixed 65,154 geometry samples from the matching camera/geometry; full is every quilt pixel.',
        analyzerSHA256=sha(Path(__file__)))
    write(dest/'scores.json',result)
    return result


def diagnostics(module,g,masks):
    results={};headers={};paired=True
    for arm in ARMS:
        folder=OUT/'neighbors'/arm;rows=read(folder/'samples.json');entries=[]
        for i,row in enumerate(rows):
            meta=row['neighbors'];ids=np.fromfile(folder/f'neighbors-{i:02d}.u32','<u4').reshape(meta['sampleCount'],6)
            assert len(ids)==len(g['target']) and np.array_equal(np.arange(len(ids))*meta['sampleStride'],g['target'])
            valid=ids!=0xffffffff;safe=np.where(valid,ids,0).astype('i8');x,y,view=module.coords(safe)
            if arm!='spatial_r10':
                assert np.array_equal(valid.sum(1),np.minimum(6,g['eligible']))
                width=np.minimum(g['end']-g['first'],SUPPORT[arm]);own=g['view']
                first=np.clip(np.maximum(own-width//2,0),g['first'],g['end']-width)
                assert np.all(((view>=first[:,None])&(view<first[:,None]+width[:,None])&(view!=own[:,None]))[valid])
                assert np.all((y==g['y'][:,None])[valid])
                expected=np.floor(g['x'].astype('f4')[:,None]+g['shear'][:,None]*(view-own[:,None]).astype('f4')+np.float32(.5)).astype('i8')
                assert np.all((x==expected)[valid])
                for slot in range(1,6):assert not np.any(valid[:,slot]&np.any(ids[:,slot,None]==ids[:,:slot],axis=1))
            else:
                assert np.all((view==g['view'][:,None])[valid])
                radius_squared=(x-g['x'][:,None])**2+(y-g['y'][:,None])**2
                assert np.all(radius_squared[valid]<=100)
            stats=row['statistics'];gap=np.abs(view-g['view'][:,None])
            entries.append(dict(seed=row['seed'],validFraction=float(valid.mean()),meanViewGap=float(gap[valid].mean()),
                p90ViewGap=float(np.percentile(gap[valid],90)),sampledUnderfilledTargets=int((valid.sum(1)<6).sum()),
                fullFrameUnavailableSlots=stats['neighborOutOfBounds'],statistics=stats))
        hs=[];ds=[]
        for i in range(2):
            h,d=read_rich(OUT/f'probes/{arm}/neighbors-{i:02d}.u32');hs.append(h);ds.append(d)
        h={k:np.stack([x[k] for x in hs]) for k in hs[0]};d={k:np.stack([x[k] for x in ds]) for k in ds[0]}
        headers[arm]=h
        if arm!=ARMS[0]:
            for key in ['targetID','centralWeight','centralM','centralR','centralG','centralB','centralSeed','centralFlags']:
                assert np.array_equal(h[key],headers[ARMS[0]][key]),(arm,key)
        valid=d['sourceID']!=0xffffffff;active=valid&(d['sourceWeight']>0)
        central=np.stack([h['central'+c] for c in 'RGB'],axis=-1).astype('f8')@LUMA
        shifted=np.stack([d['shifted'+c] for c in 'RGB'],axis=-1).astype('f8')@LUMA
        sw=shifted*d['jacobian']*d['sourceWeight']*d['correction']*d['forwardMIS']
        sw=np.where(valid&np.isfinite(sw),sw,0.)
        cw=central*h['centralWeight']*h['centralMIS'];total=cw+sw.sum(2)
        positive=active&(shifted>0)&(d['jacobian']>0)
        own=np.divide(cw,total,out=np.zeros_like(cw),where=total>0)
        rich=dict(activeSourceFraction=float(active.mean()),positiveDonorFraction=float(positive.mean()),
            reverseZeroGivenOwnActive=float((d['reverseHat'][(central[:,:,None]>0)&valid]==0).mean()),
            ownSelectionProbability=float(own[total>0].mean()))
        results[arm]=dict(neighbors=entries,richProbe=rich)
    deficits={a:[r['fullFrameUnavailableSlots'] for r in results[a]['neighbors']] for a in ARMS[1:]}
    assert all(v==deficits[ARMS[1]] for v in deficits.values()),deficits
    output=dict(arms=results,pairedInitialPathsBitwiseEqual=True,selectionChecksPassed=True,angularDeficitsIdentical=True)
    write(OUT/'analysis/diagnostics.json',output)
    return output


def report(scores,diag):
    dest=OUT/'analysis';timings=read(OUT/'timings.json');comparisons={}
    for a,b in PAIRS:
        byregion={}
        for region in scores['cohortCounts']:
            x=scores['arms'][a]['regions'][region];y=scores['arms'][b]['regions'][region]
            c=ci_difference(x['perSeedMSE'],y['perSeedMSE'],region=='full')
            c['referenceHalfDifferences']=[ci_difference(x[k],y[k],region=='full') for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            def conclusion(entry):
                return -1 if entry['ci95'][1]<0 else 1 if entry['ci95'][0]>0 else 0
            c['referenceHalfConclusionsStable']=all(conclusion(h)==conclusion(c) for h in c['referenceHalfDifferences'])
            byregion[region]=c
        comparisons[a+'/'+b]=byregion
    write(dest/'comparisons.json',comparisons)
    baseline=scores['arms']['spatial_r10']['regions']['full']['MSE']
    rows=[]
    for arm in ARMS:
        r=scores['arms'][arm]['regions']['full'];tm=timings[arm]
        row=dict(arm=arm,MSE=r['MSE'],RMSE=r['RMSE'],MSEChangePercent=100*(r['MSE']/baseline-1),
            medianMs=tm['medianMs'],p90Ms=tm['p90Ms'],timingCV=tm['processMedianCV'])
        rows.append(row)
    half_stable=all(v['full']['referenceHalfConclusionsStable'] for v in comparisons.values())
    write(dest/'summary.json',dict(rows=rows,comparisons=comparisons,referenceNoise=scores['referenceNoise'],
        referenceNoisePassed=scores['referenceNoisePassed'],referenceHalfConclusionsStable=half_stable,
        analyzerSHA256=sha(Path(__file__)),diagnostics=diag,qualityBudget='one fresh path + six donor slots; not equal-time accumulation'))
    labels=['Spatial','EPI-6','EPI-12','EPI-32','EPI-65']
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    colors=['#6b7280','#2563eb','#0891b2','#7c3aed','#db2777']
    axes[0].bar(labels,[r['MSEChangePercent'] for r in rows],color=colors)
    axes[0].axhline(0,color='black',lw=.8);axes[0].set_ylabel('MSE change versus spatial (%)')
    axes[0].set_title('Whole quilt · 8 paired seeds')
    axes[1].bar(labels,[r['medianMs'] for r in rows],color=colors)
    axes[1].set_ylabel('Complete-quilt frame latency (ms)');axes[1].set_title('3 independent timing repetitions')
    fig.suptitle('Lambertian Cornell · emission-only light · 18.409 mm/view')
    fig.tight_layout();fig.savefig(dest/'comparison.png',dpi=170);plt.close(fig)
    table=''.join(f"<tr><td>{labels[i]}</td><td>{r['MSE']:.7f}</td><td>{r['RMSE']:.6f}</td><td>{r['MSEChangePercent']:+.2f}%</td><td>{r['medianMs']:.2f}</td><td>{r['p90Ms']:.2f}</td></tr>" for i,r in enumerate(rows))
    contrasts=''.join(f"<tr><td>{name}</td><td>{100*(v['full']['ratio']-1):+.2f}%</td><td>[{v['full']['ci95'][0]:.6g}, {v['full']['ci95'][1]:.6g}]</td><td>{v['full']['seedsWon']}/8</td></tr>" for name,v in comparisons.items())
    cohorts=''
    for region,count in scores['cohortCounts'].items():
        if region=='full':continue
        base=scores['arms']['spatial_r10']['regions'][region]['MSE']
        cohorts+=f'<tr><td>{region}</td><td>{count:,}</td>'+''.join(f"<td>{100*(scores['arms'][a]['regions'][region]['MSE']/base-1):+.2f}%</td>" for a in ARMS[1:])+'</tr>'
    text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Strict Lambertian quilt support benchmark</title>
<style>body{{font:16px system-ui;max-width:1150px;margin:35px auto;padding:0 24px;line-height:1.5;color:#222}}table{{border-collapse:collapse;width:100%;margin:20px 0}}td,th{{padding:10px;text-align:left;border-bottom:1px solid #ddd}}th{{background:#f3f4f6}}img{{max-width:100%}}</style>
<h1>Angular support on strictly Lambertian Cornell</h1>
<p>4092 × 4092 quilt, 66 views, 18.409167 mm adjacent spacing. Seven PBRT Lambertian reflectors; light radiance [85,60,20] with zero scattering. Spatial radius 10 px; all arms use six donor slots, one fresh path, one reuse round, Point/Hybrid, no temporal reuse, unchanged defensive pairwise MIS. Camera-visible emission is subtracted for scoring. A private runtime implements the emission-only light; production files are unchanged.</p>
<p>Eight paired quality seeds. EPI labels count eligible <b>other</b> views in the support pool, not selected donors. Views are sampled uniformly without replacement; no spatial fallback or same-surface gate. Quality fixes sampling effort, while timing is measured separately: this is not an equal-time accumulated-image experiment.</p>
<img src="comparison.png" alt="Error and timing by angular support">
<table><tr><th>Method</th><th>MSE</th><th>RMSE</th><th>MSE vs spatial</th><th>Median ms</th><th>p90 ms</th></tr>{table}</table>
<h2>Predeclared whole-quilt comparisons</h2><p>Confidence intervals concern paired mean MSE differences, with Student-t (7 degrees of freedom), Bonferroni-adjusted over eight contrasts for 95% family coverage under paired-t assumptions. Negative intervals favor the numerator. Ratios are descriptive effect sizes. Pixels are not treated as independent trials.</p>
<table><tr><th>Comparison</th><th>MSE change</th><th>Adjusted 95% MSE-difference interval</th><th>Seeds won</th></tr>{contrasts}</table>
<h2>Fixed diagnostic regions</h2><p>These are sampled geometry cohorts, not full-frame masks and not donor-selection filters. Their analyses are exploratory; use the whole-quilt result for the headline.</p>
<table><tr><th>Region</th><th>Targets</th><th>EPI-6</th><th>EPI-12</th><th>EPI-32</th><th>EPI-65</th></tr>{cohorts}</table>
<h2>Verification</h2><p>Reference: {scores['referenceSPP']} spp, independent halves; noise gate passed: <b>{scores['referenceNoisePassed']}</b>; whole-quilt conclusions stable against both reference halves: <b>{half_stable}</b>. Captured initial paths match bit-for-bit across all arms. Selection bounds, uniqueness and support checks passed; angular unavailable-slot counts match across supports. Rich instrumentation preserves first-seed HDR bit-for-bit in every arm. Primary-emitter pixels are exactly the expected emission within 1e-5 in all quality images. Material types were audited in every worker; strict reduced-resolution transport validation passed without changing tolerances.</p>
<p>Timing: synchronized complete-quilt frames, 2-second preconditioning, 24 warmup and 16 measured frames per process, three rotating repetitions; capture, profiler and diagnostics disabled. Two-seed donor diagnostics are explanatory only. Existing geometry masks were reused only after camera and geometry compatibility checks. Material setup and failed preflight logs are retained.</p>
<p><a href="summary.json">Summary and comparisons</a> · <a href="scores.json">Per-seed and per-view errors</a> · <a href="diagnostics.json">Donor diagnostics</a> · <a href="../manifest.json">Runtime provenance</a> · <a href="../plan.json">Protocol</a></p></html>'''
    (dest/'report.html').write_text(text,encoding='utf-8')
    return rows


def main():
    assert read(OUT/'render-completion.json')['complete']
    assert read(OUT/'native-device-camera.json')['camera']==read(PARENT/'native-device-camera.json')['camera']
    assert (OUT/'cornell_box.pyscene').read_text().split('# Create geometry')[1]==(PARENT/'cornell_box.pyscene').read_text().split('# Create geometry')[1]
    module,g,masks=geometry();scores=score(module,g,masks);diag=diagnostics(module,g,masks)
    rows=report(scores,diag)
    write(OUT/'completion.json',dict(complete=True,referenceNoisePassed=scores['referenceNoisePassed'],rows=rows))
    print(rows,flush=True)
    assert scores['referenceNoisePassed'],'Reference extension required'


if __name__=='__main__':main()
