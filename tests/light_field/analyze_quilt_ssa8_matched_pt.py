"""Score actual matched-budget PT images against three-round SSA-8."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_ssa8_matched_pt import OUT, ORIGINAL, PARENT, SEEDS
from analyze_quilt_ssa_support import cohorts
from analyze_quilt_schedules import paired
from single_view_equal_time import read, write, sha, rgb

A=OUT/'analysis'


def reference(level):
    halves=[];inputs=[]
    expected={x['path']:x['sha256'] for x in read(PARENT/'analysis/quality.json')['referenceInputs']}
    for folders in level['halves']:
        acc=np.zeros((4092,4092,3),'f8');samples=0
        for name in folders:
            folder=Path(name);meta=read(folder/'reference.json');p=folder/meta['image'];digest=sha(p)
            if str(p) in expected:assert digest==expected[str(p)]
            acc+=rgb(p)*float(meta['spp']);samples+=meta['spp']
            inputs.append(dict(path=str(p),sha256=digest,spp=meta['spp']))
        assert samples*2==level['spp'];halves.append(acc/samples)
    return (halves[0]+halves[1])/2,(halves[0]-halves[1])/2,inputs


def score():
    level=read(OUT/'reference-level.json');match=read(OUT/'matching.json')
    levelhash=sha(OUT/'reference-level.json');matchhash=sha(OUT/'matching.json')
    if (A/'scores.json').exists():
        old=read(A/'scores.json')
        if old['referenceLevelSHA256']==levelhash and old['matchingSHA256']==matchhash:return old
    _,g,masks,emitter,_=cohorts();ref,noise,refinputs=reference(level);emission=np.array([85.,60.,20.])
    assert np.max(abs(ref.reshape(-1,3)[emitter]-emission))<1e-5
    ref.reshape(-1,3)[emitter]-=emission
    noise_mse={'full':float(np.mean(noise**2))}
    noise_mse.update({k:float(np.mean(noise.reshape(-1,3)[g['target'][v]]**2)) for k,v in masks.items()})
    expected={x['path']:x['sha256'] for x in read(PARENT/'analysis/quality-SSA-8.json')['inputs']}
    results={}
    for arm in ['reuse','pt','next']:
        folder=Path(match['qualitySources'][arm]);samples=read(folder/'samples.json');assert [r['seed'] for r in samples]==SEEDS
        regions={k:dict(perSeedMSE=[],perSeedMSEHalfA=[],perSeedMSEHalfB=[]) for k in ['full']+list(masks)}
        inputs=[];perview=[];light_errors=[];light_values=[]
        spp=1 if arm=='reuse' else match['spp']+(arm=='next')
        unit_roundoff=2.**-24
        gamma=(spp+3)*unit_roundoff/(1-(spp+3)*unit_roundoff)
        light_bound=gamma*emission
        for i,row in enumerate(samples):
            p=folder/row['image'];digest=sha(p)
            if arm=='reuse':assert digest==expected[str(p)]
            image=rgb(p,[4092,4092]).astype('f8');light=image.reshape(-1,3)[emitter]
            lo=light.min(0);hi=light.max(0)
            assert np.array_equal(lo,hi),(arm,i,'Primary emission varies across emitter pixels')
            if light_values:assert np.array_equal(lo,light_values[0]),(arm,i,'Primary emission varies across seeds')
            assert np.all(abs(lo-emission)<=light_bound),(arm,i,'Primary emission exceeds FP32 summation bound',lo)
            light_values.append(lo.tolist());light_errors.append(float(np.max(abs(lo-emission))))
            # An emission-only primary hit contains no stochastic transport.
            # Remove its measured deterministic FP32 value, including the few
            # ULPs introduced by non-power-of-two PT accumulation/normalization.
            image.reshape(-1,3)[emitter]=0.;error=image-ref;del image
            for name,r in regions.items():
                er=error if name=='full' else error.reshape(-1,3)[g['target'][masks[name]]]
                nr=noise if name=='full' else noise.reshape(-1,3)[g['target'][masks[name]]]
                mse=float(np.mean(er*er));cross=float(np.mean(er*nr))
                r['perSeedMSE'].append(mse);r['perSeedMSEHalfA'].append(mse+noise_mse[name]-2*cross)
                r['perSeedMSEHalfB'].append(mse+noise_mse[name]+2*cross)
            perview.append((error*error).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
            inputs.append(dict(path=str(p),seed=row['seed'],sha256=digest))
            print(f'Scored {arm} {i+1}/{len(samples)} against {level["spp"]}-spp reference',flush=True)
        for r in regions.values():
            r['MSE']=float(np.mean(r['perSeedMSE']));r['RMSE']=float(np.sqrt(r['MSE']))
            r['perSeedRMSE']=np.sqrt(r['perSeedMSE']).tolist();r['meanPerSeedRMSE']=float(np.mean(r['perSeedRMSE']))
        results[arm]=dict(regions=regions,perViewMSE=perview,inputs=inputs,primaryEmissionMaxErrors=light_errors,
            primaryEmissionAudit=dict(spp=spp,expected=emission.tolist(),measuredPerSeed=light_values,
                absoluteRoundoffBound=light_bound.tolist(),bound='gamma_(spp+3) * emission, unit roundoff 2^-24',
                spatiallyAndSeedConstant=True,scoring='Remove the measured deterministic primary-emission value on the fixed emitter mask; all non-emitter pixels unchanged.'))
    comparisons={}
    for key in ['pt','next']:
        comparisons[key]={}
        for name in regions:
            a=results['reuse']['regions'][name];b=results[key]['regions'][name]
            c=paired(a['perSeedMSE'],b['perSeedMSE'],1)
            c['referenceHalves']=[paired(a[k],b[k],1) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
            direction=lambda x: -1 if x['ci95'][1]<0 else 1 if x['ci95'][0]>0 else 0
            c['halfConclusionStable']=all(direction(x)==direction(c) for x in c['referenceHalves'])
            comparisons[key][name]=c
    gate={arm:float(np.sqrt(noise_mse['full']/x['regions']['full']['MSE'])) for arm,x in results.items()}
    output=dict(arms=results,comparisons=comparisons,seeds=SEEDS,referenceSPP=level['spp'],referenceInputs=refinputs,
        referenceNoiseMSE=noise_mse,referenceNoiseRMSEFraction=gate,referenceNoisePassed=all(v<=.05 for v in gate.values()),
        referenceLevelSHA256=levelhash,matchingSHA256=matchhash,
        primary='One paired 95% t(15) full-quilt SSA-minus-matched-PT MSE comparison; no image averaging. Positive difference means PT has lower error. Successor and geometry comparisons are exploratory.',
        referenceNote='Shared finite-reference error is retained, not subtracted. Independent half references test the direction of the result.')
    write(A/'scores.json',output);write(A/f'scores-reference-{level["spp"]}.json',output)
    print('Reference-noise fractions: '+str(gate),flush=True);return output


def report():
    q=read(A/'scores.json');match=read(OUT/'matching.json');assert q['referenceNoisePassed']
    device=read(OUT/'native-device-camera.json')['device'];rows=[]
    for key,label,spp in [('reuse','SSA-8',1),('pt',f'PT {match["spp"]} spp',match['spp']),('next',f'PT {match["nextSpp"]} spp',match['nextSpp'])]:
        r=q['arms'][key]['regions']['full'];t=match['timing'][key]
        rows.append(dict(key=key,label=label,spp=spp,MSE=r['MSE'],RMSE=r['RMSE'],timeMs=t['medianMs'],
            timeMSE=t['medianMs']*r['MSE'],processMedianCV=t['processMedianCV'],perSeedMSE=r['perSeedMSE']))
    delta=q['comparisons']['pt']['full'];successor=q['comparisons']['next']['full']
    summary=dict(rows=rows,comparison=delta,nextComparison=successor,matching=match,referenceSPP=q['referenceSPP'],
        referenceNoiseRMSEFraction=q['referenceNoiseRMSEFraction'],device=device,
        timeMSEReuseOverPT=rows[0]['timeMSE']/rows[1]['timeMSE'])
    write(A/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained');colors=['#259e99','#3486b9','#9aaab5']
    for i,row in enumerate(rows):
        axes[0].bar(i,row['timeMs'],color=colors[i]);axes[1].bar(i,row['MSE'],color=colors[i])
    axes[0].axhline(rows[0]['timeMs'],color='#687784',ls='--');axes[0].set(ylabel='Complete frame (ms)',title='Actual render time')
    axes[1].set(ylabel='Mean linear RGB MSE',title='Error against PT reference')
    for ax in axes:ax.set(xticks=range(3),xticklabels=[r['label'] for r in rows])
    fig.savefig(A/'comparison.png',dpi=160);plt.close(fig)
    level=read(OUT/'reference-level.json');ref,_,_=reference(level)
    view=33;y=(5-view//11)*682;x=(view%11)*372
    reference_tile=ref[y:y+682,x:x+372];panels=[('Reference',reference_tile)]
    for row in rows:
        p=Path(q['arms'][row['key']]['inputs'][0]['path']);tile=rgb(p)[y:y+682,x:x+372]
        panels.append((row['label'],tile))
    fig,axes=plt.subplots(2,4,figsize=(12,10),layout='constrained')
    errors=[np.sqrt(np.mean((tile-reference_tile)**2,axis=2)) for _,tile in panels]
    limit=float(np.percentile(np.concatenate([e.ravel() for e in errors[1:]]),99))
    for i,((label,tile),error) in enumerate(zip(panels,errors)):
        display=np.maximum(tile,0)/(1+np.maximum(tile,0));display=display**(1/2.2)
        axes[0,i].imshow(display);axes[0,i].set_title(label);axes[0,i].axis('off')
        im=axes[1,i].imshow(error,cmap='magma',vmin=0,vmax=limit);axes[1,i].axis('off')
    fig.colorbar(im,ax=axes[1,:],label='Per-pixel RGB root mean square error, shared scale',shrink=.8)
    fig.suptitle('View 33, first quality seed; common Reinhard display mapping. Errors below.')
    fig.savefig(A/'view33.png',dpi=150);plt.close(fig)
    table=''.join(f'<tr><td>{r["label"]}</td><td>{r["timeMs"]:.3f}</td><td>{r["MSE"]:.7f}</td><td>{r["RMSE"]:.6f}</td><td>{r["timeMSE"]:.6f}</td></tr>' for r in rows)
    ci=', '.join(f'{x:+.2f}%' for x in delta['relativeCI95'])
    conclusion=f'SSA-8 MSE is {delta["relativePercent"]:+.2f}% relative to matched-budget PT ({match["spp"]} spp). PT uses {match["utilizationPercent"]:.2f}% of the SSA-8 frame-time budget.'
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SSA-8 versus matched-time PT</title>
<style>body{{font:16px/1.6 system-ui;max-width:1200px;margin:36px auto;padding:0 22px;color:#203342}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:10px;border-bottom:1px solid #ccd7de;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}h2{{margin-top:34px}}</style>
<h1>SSA-8 versus matched-time PT</h1><p><b>{conclusion}</b></p>
<p>Falcor 9; fully Lambertian Cornell with emission-only light; 4092×4092 quilt, 66 views, 18.409167 mm per view. SSA-8 uses two radius-10 spatial rounds followed by one Pure EPI round selecting six distinct neighbors from up to eight other in-bounds views. One fresh path per pixel, six neighbors each round, Point/Hybrid, temporal off. Conventional PT uses the same camera/filter, scene, six-bounce limits, Russian roulette, NEE and MIS, without reuse. Deterministic primary emission is subtracted from both methods and the reference for scoring.</p>
<table><tr><th>Method</th><th>ms/frame</th><th>RGB MSE</th><th>sqrt(mean MSE)</th><th>Time × MSE</th></tr>{table}</table><img src="comparison.png" alt="Actual frame timing and mean error">
<h2>What the time match means</h2><p>PT at {match['spp']} spp is the largest measured integer sample count within the SSA-8 budget. PT at {match['nextSpp']} spp exceeds it and is included as a sensitivity control. Unused budget: {match['unusedMs']:.3f} ms; utilization: {match['utilizationPercent']:.2f}%. These are actual rendered images at their measured costs, not interpolated errors or exactly identical runtimes. Sample count was selected using timing only, before scoring quality.</p>
<p>Hardware: {device['adapter']}, {device['api']}. Timings include a complete renderFrame plus device.wait and exclude startup/compilation, seed assignment, captures, statistics readback and profiling. Each process uses 2 seconds preconditioning, 24 warmup frames and 16 measured frames. The headline is the median of three process medians from the post-quality rotated SSA/PT/PT-next verification. The same under/over-budget bracket was confirmed before quality. Raw timings, pilot search, calibration attempts and drift are retained.</p>
<h2>Quality and uncertainty</h2><p>Sixteen paired seeds, scored individually against a {q['referenceSPP']}-spp PT reference. Positive SSA-minus-PT change means PT has lower error. SSA-8 versus matched PT: {delta['relativePercent']:+.2f}% MSE; paired 95% interval [{ci}]. SSA-8 has lower MSE in {delta['seedsLower']}/16 seeds. Independent reference-half conclusion stable: {delta['halfConclusionStable']}. The interval is an absolute paired-difference interval scaled by observed PT mean MSE, not a ratio confidence interval. There is one primary comparison; the successor and geometry results are exploratory.</p>
<p>The reference starts with the saved 4096-spp reference and is refined with independent PT samples only if its estimated noise exceeds 5% of a method's RMSE. The accepted reference-noise/RMSE fractions are {q['referenceNoiseRMSEFraction']}. No reference noise is subtracted. Time × MSE is descriptive efficiency at the measured frame costs, not an additionally rendered equal-time result.</p>
<img src="view33.png" alt="Reference and first-seed SSA/PT view 33 images with error maps"><p>The example uses the same view and seed, a common display mapping and a shared error-map scale. Quantitative scores use full linear HDR over the entire quilt, not these displayed crops.</p>
<h2>Validation and provenance</h2><p>The private runtime is an exact copy of the validated SSA-support runtime, with no shader changes. A fresh SSA-8 frame matches the archived image bit for bit; all sixteen archived SSA images are checked against their recorded hashes. Reduced-resolution strict transport validation passes with unchanged tolerances. PT repeats deterministically at the same seed. Device, camera, effective settings, material identities and primary emission are checked. Reusing archived SSA images does not reuse old timing: both methods are measured freshly in this campaign.</p>
<p>Primary-emission precision audit: non-power-of-two PT sample counts produce a few ULPs of deterministic rounding on the emission-only light. The initial fixed 1e-5 absolute analysis guard flagged this; it was replaced by a conservative FP32 summation bound gamma_(spp+3)×emission and exact checks that light pixels are constant across positions and all sixteen seeds. Scoring removes this measured deterministic primary component. Non-emitter pixels and renderer/transport tolerances are unchanged; measured values and bounds are retained in scores.json.</p>
<p><a href="summary.json">Summary</a> · <a href="scores.json">Per-seed errors, reference halves and regions</a> · <a href="../matching.json">Accepted timing bracket</a> · <a href="../plan.json">Protocol recorded before running</a> · <a href="../manifest.json">Runtime and input hashes</a> · <a href="../reference-level.json">Reference batches</a> · <a href="../../ssa-support/analysis/report.html">SSA angular-support experiment</a></p></html>'''
    (A/'report.html').write_text(page,encoding='utf-8');(A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),createdUTC=datetime.now(timezone.utc).isoformat()))
    print(conclusion,flush=True);print('Report: '+str(A/'report.html'),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['score','report','all'],default='all');args=p.parse_args();A.mkdir(exist_ok=True)
    if args.phase in ['score','all']:score()
    if args.phase in ['report','all']:report()


if __name__=='__main__':main()
