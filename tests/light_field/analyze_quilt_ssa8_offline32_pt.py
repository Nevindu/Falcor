"""Offline 5-second quilt comparison, emission-separated linear HDR metrics."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmark_quilt_ssa8_offline32_pt import OUT, ORIGINAL, PREVIOUS, SEEDS
from analyze_quilt_ssa8_matched_pt import reference
from analyze_quilt_schedules import paired
from single_view_equal_time import read, write, sha, rgb

A=OUT/'analysis'


def score():
    level=read(OUT/'reference-level.json');match=read(OUT/'matching.json');assert match['accepted']
    hashes=dict(referenceLevelSHA256=sha(OUT/'reference-level.json'),matchingSHA256=sha(OUT/'matching.json'))
    if (A/'scores.json').exists():
        old=read(A/'scores.json')
        if all(old[k]==v for k,v in hashes.items()):return old
    ref,noise,refinputs=reference(level)
    # Check every old reference file against the preceding accepted campaign.
    expected={r['path']:r['sha256'] for r in read(PREVIOUS/'analysis/scores.json')['referenceInputs']}
    for row in refinputs:
        if row['path'] in expected:assert row['sha256']==expected[row['path']]
    emitter=np.load(ORIGINAL/'analysis/primary-emitter-mask.npz')['mask']
    emission=np.array([85.,60.,20.]);assert np.max(abs(ref.reshape(-1,3)[emitter]-emission))<1e-5
    ref.reshape(-1,3)[emitter]=0;noise.reshape(-1,3)[emitter]=0
    noise_mse=float(np.mean(noise*noise));results={}
    for arm in ['SSA-8','PT']:
        rows=[];inputs=[];mse=[];half_a=[];half_b=[];perview=[];light_values=[]
        folders=[Path(f) for f in match['qualitySources'][arm]]
        for folder in folders:
            for row in read(folder/'samples.json'):
                p=folder/row['image'];image=rgb(p,[4092,4092]).astype('f8')
                light=image.reshape(-1,3)[emitter];lo=light.min(0);hi=light.max(0)
                assert np.array_equal(lo,hi),(arm,'Spatially varying primary emission')
                if light_values:assert np.array_equal(lo,light_values[0]),(arm,'Seed-varying primary emission')
                spp=32 if arm=='SSA-8' else match['calibration']['ptSPP']
                u=2.**-24;gamma=(spp+3)*u/(1-(spp+3)*u)
                assert np.all(abs(lo-emission)<=gamma*emission)
                light_values.append(lo.tolist());image.reshape(-1,3)[emitter]=0
                error=image-ref;del image
                value=float(np.mean(error*error));cross=float(np.mean(error*noise))
                mse.append(value);half_a.append(value+noise_mse-2*cross);half_b.append(value+noise_mse+2*cross)
                perview.append((error*error).reshape(6,682,11,372,3).mean(axis=(1,3,4))[::-1].reshape(66).tolist())
                inputs.append(dict(path=str(p),sha256=sha(p),seed=row['seed']))
                rows.append(row)
                print(f'Scored offline {arm} {len(rows)}/16 against {level["spp"]} spp',flush=True)
        assert [r['seed'] for r in rows]==SEEDS
        flatseeds=[s for r in rows for s in r['frameSeeds']];assert len(flatseeds)==len(set(flatseeds))
        assert all(r['frames']==match['calibration']['frames'][arm] for r in rows)
        results[arm]=dict(MSE=float(np.mean(mse)),RMSE=float(np.sqrt(np.mean(mse))),perSeedMSE=mse,
            perSeedMSEHalfA=half_a,perSeedMSEHalfB=half_b,perViewMSE=perview,inputs=inputs,
            referenceNoiseSubtractedMSE=float(np.mean(mse)-noise_mse),
            elapsedMs=[r['elapsedMs'] for r in rows],frames=rows[0]['frames'],sppPerFrame=spp,
            initialSamplesPerPixel=rows[0]['initialSamplesPerPixel'],
            primaryEmissionAudit=dict(expected=emission.tolist(),measuredPerSeed=light_values,
                bound=(gamma*emission).tolist(),spatiallyAndSeedConstant=True,
                scoring='Zero the measured deterministic primary emission on the fixed emitter mask; non-emitter pixels unchanged.'))
    a,b=results['SSA-8'],results['PT'];comparison=paired(a['perSeedMSE'],b['perSeedMSE'],1)
    comparison['referenceHalves']=[paired(a[k],b[k],1) for k in ['perSeedMSEHalfA','perSeedMSEHalfB']]
    sign=lambda r: -1 if r['ci95'][1]<0 else 1 if r['ci95'][0]>0 else 0
    comparison['halfConclusionStable']=all(sign(r)==sign(comparison) for r in comparison['referenceHalves'])
    gate={arm:noise_mse/r['MSE'] for arm,r in results.items()}
    result=dict(arms=results,comparison=comparison,seeds=SEEDS,referenceSPP=level['spp'],referenceInputs=refinputs,
        referenceNoiseMSE=noise_mse,referenceNoiseMSEFraction=gate,referenceNoisePassed=all(v<=.05 for v in gate.values()),
        primary='Raw emission-separated whole-quilt linear RGB MSE; one paired 95% t(15) SSA-minus-PT difference.',
        referenceNote='Raw primary MSE retains reference noise. Noise-subtracted MSE is a secondary estimated error sensitivity only. Reference gate is 5% of MSE, not 5% of RMSE. Half-reference comparisons test conclusion stability.',**hashes)
    write(A/'scores.json',result);write(A/f'scores-reference-{level["spp"]}.json',result)
    print('Reference-noise / MSE: '+str(gate),flush=True);return result


def report():
    q=read(A/'scores.json');match=read(OUT/'matching.json');assert q['referenceNoisePassed']
    rows=[]
    for arm in ['SSA-8','PT']:
        r=q['arms'][arm];t=np.array(r['elapsedMs'])
        rows.append(dict(label='SSA-8, 32-tree RIS' if arm=='SSA-8' else f'PT, {r["sppPerFrame"]} spp/frame',arm=arm,
            meanSeconds=float(t.mean()/1000),medianSeconds=float(np.median(t)/1000),minSeconds=float(t.min()/1000),maxSeconds=float(t.max()/1000),
            utilizationPercent=float(t.mean()/50),frames=r['frames'],initialSamplesPerPixel=r['initialSamplesPerPixel'],
            MSE=r['MSE'],RMSE=r['RMSE'],referenceNoiseSubtractedMSE=r['referenceNoiseSubtractedMSE'],timeMSE=float(t.mean()/1000*r['MSE'])))
    c=q['comparison'];change=c['relativePercent'];winner='SSA-8' if change<0 else 'PT'
    reduction=100*(1-min(r['MSE'] for r in rows)/max(r['MSE'] for r in rows))
    conclusion=f'{winner} has {reduction:.2f}% lower MSE in this five-second offline comparison.'
    summary=dict(rows=rows,comparison=c,conclusion=conclusion,acceptedTimingAttempt=match['calibration']['attempt'],referenceSPP=q['referenceSPP'],referenceNoiseMSE=q['referenceNoiseMSE'],
        referenceNoiseMSEFraction=q['referenceNoiseMSEFraction'],timeMSEReuseOverPT=rows[0]['timeMSE']/rows[1]['timeMSE'],
        device=read(OUT/'native-device-camera.json')['device'])
    write(A/'summary.json',summary)
    colors=['#259e99','#3486b9'];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for i,r in enumerate(rows):
        axes[0].bar(i,r['meanSeconds'],color=colors[i]);axes[1].bar(i,r['MSE'],color=colors[i])
    axes[0].axhline(5,color='#687784',ls='--');axes[0].set(ylabel='Mean elapsed seconds',title='Offline render time including accumulation')
    axes[1].set(ylabel='Whole-quilt linear RGB MSE',title=f'Error against {q["referenceSPP"]:,}-spp PT reference')
    for ax in axes:ax.set(xticks=range(2),xticklabels=['SSA-8, 32 trees','PT'])
    fig.savefig(A/'comparison.png',dpi=160);plt.close(fig)
    ref,_,_=reference(read(OUT/'reference-level.json'));view=33;y=(5-view//11)*682;x=(view%11)*372
    ref_tile=ref[y:y+682,x:x+372];panels=[('Reference',ref_tile)]
    for r in rows:panels.append((r['label'],rgb(Path(q['arms'][r['arm']]['inputs'][0]['path']))[y:y+682,x:x+372]))
    fig,axes=plt.subplots(2,3,figsize=(10,10),layout='constrained');errors=[np.sqrt(np.mean((v-ref_tile)**2,axis=2)) for _,v in panels]
    limit=float(np.percentile(np.concatenate([e.ravel() for e in errors[1:]]),99))
    for i,((label,tile),err) in enumerate(zip(panels,errors)):
        positive=np.maximum(tile,0);axes[0,i].imshow((positive/(1+positive))**(1/2.2));axes[0,i].set_title(label);axes[0,i].axis('off')
        im=axes[1,i].imshow(err,cmap='magma',vmin=0,vmax=limit);axes[1,i].axis('off')
    fig.colorbar(im,ax=axes[1,:],label='RGB RMSE per pixel; common scale',shrink=.8)
    fig.suptitle('View 33, first seed; shared Reinhard display mapping. Errors below.')
    fig.savefig(A/'view33.png',dpi=150);plt.close(fig)
    table=''.join(f'<tr><td>{r["label"]}</td><td>{r["meanSeconds"]:.4f}</td><td>{r["minSeconds"]:.4f}–{r["maxSeconds"]:.4f}</td><td>{r["frames"]}</td><td>{r["initialSamplesPerPixel"]}</td><td>{r["MSE"]:.8g}</td><td>{r["RMSE"]:.6g}</td></tr>' for r in rows)
    ptcal=match['calibration'];timing_rows=''.join(f'<tr><td>{key}</td><td>{v["medianMs"]:.3f}</td><td>{v["processMedianCV"]*100:.3f}%</td></tr>' for key,v in ptcal['timings'].items())
    ci=', '.join(f'{v:+.7g}' for v in c['ci95']);noise_rows='; '.join(f'{k}: {v*100:.2f}%' for k,v in q['referenceNoiseMSEFraction'].items())
    refinement=''
    if ptcal.get('timingOnlyRefinement'):
        old=read(OUT/'matching-0.json')
        refinement=f'<p>The first capture campaign used 64-spp PT batches. Its mean times were SSA {old["meanMs"]["SSA-8"]/1000:.4f} s and PT {old["meanMs"]["PT"]/1000:.4f} s, failing the preset 3% time-match threshold. All those captures are retained. Before any image scoring, the timing-only tie break was refined: 64- and 128-spp PT batches both fit 1,792 total spp, so choose the one closer to SSA elapsed time. The original three-process calibration was reused; both methods then received a fresh 16-run capture campaign. Only the accepted campaign enters the primary comparison. The decision and source calibration are recorded in matching.json.</p>'
    page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Offline 5 s: 32-tree SSA-8 versus PT</title>
<style>body{{font:16px/1.6 system-ui;max-width:1250px;margin:36px auto;padding:0 22px;color:#203342}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #ccd7de;text-align:right}}th:first-child,td:first-child{{text-align:left}}img{{max-width:100%}}h2{{margin-top:34px}}.scroll{{overflow-x:auto}}</style>
<h1>Offline five seconds: 32-tree SSA-8 versus PT</h1><p><b>{conclusion}</b></p>
<p>Falcor 9, fully Lambertian Cornell with emission-only light; native 4092×4092 quilt, 66 views, 18.409167 mm per view. Temporal reuse off, deterministic primary emission separated, six-bounce limits, Russian roulette, NEE and MIS. Point filtering and Hybrid shifting. Sixteen independent paired seed blocks.</p>
<div class="scroll"><table><tr><th>Method</th><th>Mean seconds</th><th>Time range</th><th>Frames</th><th>Fresh trees / pixel total</th><th>RGB MSE</th><th>RMSE</th></tr>{table}</table></div><img src="comparison.png" alt="Offline render time and mean error">
<h2>What 32 trees and three rounds mean</h2><p>Each SSA frame traces 32 fresh path trees per pixel and combines their candidates through luminance initial RIS into the initial reservoir. It then runs two same-view radius-10 spatial rounds and one Pure EPI angular round. Each round requests six neighbors. The final angular pass chooses six distinct other views from a centered/clamped support of up to eight in-bounds views, without a same-view fallback. The renderer shades the selected result; Falcor’s double-precision AccumulatePass averages these fresh frame outputs. This is 32 initial trees per frame, not 32 output reservoirs. Temporal reservoir reuse is disabled.</p>
<p>PT averages fresh paths without reservoir reuse, and uses the same double-precision frame accumulation. The listed total is fresh paths/trees per pixel over the complete offline image. The underlying runtime is exactly the frozen runtime from the preceding SSA-8 matched-PT comparison; no shader or transport changes were made.</p>
<h2>Five-second budget and timing</h2><p>Fixed integer frame counts were selected before quality, using timing only. Actual elapsed time includes accumulator reset, seed assignment, complete rendering, double accumulation and a GPU completion fence per frame. Startup, shader compilation, warmup, captures and disk writes are excluded. No profiling or diagnostic readback occurs in the timed interval. The methods target a nominal five-second budget; actual times and the integer-frame gap are reported rather than padded or interpolated.</p>
<p>Calibration measured three rotated processes per setting, with 24 warmup and 16 measured frames. PT was tested at 32, 64 and 128 spp/frame; the selected batch size maximizes complete-frame path count within five seconds. The attainable PT sample counts were {ptcal['ptAttainableSPP']}; selected: {ptcal['ptSPP']} spp/frame. Four quality blocks of four seeds alternate method order. Frame counts remain fixed even if a realization runs faster or slower, avoiding sample-dependent stopping. Hardware: {summary['device']['adapter']}, {summary['device']['api']}.</p>
<table><tr><th>Calibration setting</th><th>Median frame ms</th><th>Process-median CV</th></tr>{timing_rows}</table>{refinement}
<h2>Error, uncertainty and reference accuracy</h2><p>Primary metric: mean of the sixteen full-quilt linear RGB MSEs, with primary emission removed. SSA-minus-PT mean difference: {c['difference']:+.7g}; paired two-sided 95% t(15) interval [{ci}]. SSA has lower MSE in {c['seedsLower']}/16 runs. Its raw MSE is {change:+.2f}% relative to PT. Both independent half-reference comparisons preserve the conclusion: {c['halfConclusionStable']}. There is one primary comparison.</p>
<p>The accepted reference has {q['referenceSPP']:,} spp, formed from two independent equal-sample halves. Estimated reference-noise MSE is {q['referenceNoiseMSE']:.7g}; as a fraction of each measured MSE: {noise_rows}. The offline protocol requires this fraction ≤5%. This is a 5%-of-MSE criterion, distinct from the preceding single-frame experiment’s stricter 5%-of-RMSE criterion. Primary results retain reference noise without subtraction. As a secondary sensitivity estimate, subtracting the estimated shared reference floor yields SSA MSE {rows[0]['referenceNoiseSubtractedMSE']:.8g} and PT MSE {rows[1]['referenceNoiseSubtractedMSE']:.8g}. Half-reference results and per-seed errors are retained in the data.</p>
<img src="view33.png" alt="Reference and offline SSA/PT view 33, with error maps"><p>One shared view and seed; common display mapping and error-map scale. Scoring uses full linear HDR over all views, not the displayed crop.</p>
<h2>Validation and provenance</h2><p>The 32-tree settings pass the existing strict transport checks without changing tolerances. Repeated seeds render identically. Double accumulation agrees with the arithmetic mean of raw frames. Effective settings, material identities, camera, device, primary emission and all HDR captures are audited. Every timed frame uses a fresh seed; seed lists and measured times are saved. Runtime and input hashes are checked before and after workers. The emission-only light is spatially and seed constant; its deterministic primary component is removed on the fixed emitter mask. Non-emitter pixels are untouched.</p>
<p><a href="summary.json">Summary</a> · <a href="scores.json">Per-run scores and reference checks</a> · <a href="../matching.json">Timing and frame counts</a> · <a href="../plan.json">Preregistered protocol</a> · <a href="../validation.json">Validation</a> · <a href="../manifest.json">Provenance</a> · <a href="../reference-level.json">Reference inputs</a> · <a href="../../ssa8-matched-pt/analysis/report.html">Previous single-frame comparison</a></p></html>'''
    (A/'report.html').write_text(page,encoding='utf-8');(A/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),createdUTC=datetime.now(timezone.utc).isoformat()))
    print(conclusion,flush=True);print(str(A/'report.html'),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['score','report','all'],default='all');args=p.parse_args();A.mkdir(exist_ok=True)
    if args.phase in ['score','all']:score()
    if args.phase in ['report','all']:report()


if __name__=='__main__':main()
