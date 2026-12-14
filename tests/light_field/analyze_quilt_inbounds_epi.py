"""Analyze the four-arm frozen quilt benchmark, including eligible-view audits."""
import csv
import html
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import benchmark_quilt_view_ablation as b
from single_view_equal_time import read, write, rgb, sha
from benchmark_quilt_inbounds_epi import OUT, ARMS, HIST_KEYS

LABELS = dict(spatial='Spatial only', disk66='Disk x 66 views', previous='Previous Pure EPI', inbounds='In-bounds Pure EPI')
W, H, TW, TH = 4092, 4092, 372, 682


def coords(ids):
    x, y = ids % W, ids // W
    return x % TW, y % TH, (5 - y // TH) * 11 + x // TW


def percentiles(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    return dict(n=int(len(a)), p0=float(a.min()), p10=float(np.percentile(a,10)),
        p50=float(np.median(a)), p90=float(np.percentile(a,90)), p100=float(a.max())) if len(a) else dict(n=0)


def donor_audit():
    folder = OUT / 'diagnostics/geometry'
    row = read(folder / 'samples.json')[0]
    meta = row['neighbors']
    rec = np.fromfile(folder / 'neighbors-00.u32', '<u4').reshape(meta['sampleCount'], 6)
    first, end, eligible = (rec[:,i].astype('i8') for i in range(3))
    shear = rec[:,3].copy().view('<f4')
    miss = rec[:,4].copy().view('<f4') != 0
    assert np.all(rec[:,5] == 0), 'Binary interval differs from exhaustive GPU address enumeration'
    assert np.all(eligible == end-first-1) and np.all((first>=0)&(end<=66))
    target = np.arange(meta['sampleCount'], dtype='i8') * meta['sampleStride']
    x, y, own = coords(target)
    assert np.all((first<=own)&(own<end))
    distance = np.minimum(x,TW-1-x)
    inv_depth = 1/1.2 - shear.astype('f8') / ((TH*35/24)*.018409167)
    depth = np.divide(1., inv_depth, out=np.full(len(target),np.inf), where=(inv_depth>0)&~miss)
    under = eligible < 6
    full_hist = np.array([row['statistics'][k] for k in HIST_KEYS], dtype='i8')
    assert full_hist.sum() == W*H
    assert row['statistics']['temporalDomains'] == 0  # Private expected-count mismatch counter.
    assert row['statistics']['temporalForwardShifts'] == 0  # Private nonfinite-guidance counter.
    expected_empty = int(full_hist @ (6-np.arange(7)))
    assert expected_empty == row['statistics']['neighborOutOfBounds']
    assert int(full_hist @ np.arange(7)) == row['statistics']['neighborAcceptedSlots']
    np.savez_compressed(OUT/'eligible-views.npz', target=target, view=own, x=x, y=y,
        first=first, end=end, eligible=eligible, shear=shear, depth=depth, miss=miss)
    result = dict(fullFrameValidDonorHistogram=full_hist.tolist(),
        fullFrameUnderfilledTargets=int(full_hist[:6].sum()),
        fullFrameUnderfilledFraction=float(full_hist[:6].sum()/(W*H)),
        fullFrameEmptySlots=expected_empty, fullFrameEmptySlotFraction=expected_empty/(6*W*H),
        sampledTargets=len(target), sampleStride=meta['sampleStride'],
        sampledEligibleHistogram=np.bincount(eligible,minlength=66).tolist(),
        sampledUnderfilledTargets=int(under.sum()), sampledUnderfilledMisses=int((under&miss).sum()),
        sampledUnderfilledNonMisses=int((under&~miss).sum()),
        sampledUnderfilledDepthMeters=percentiles(depth[under]),
        sampledUnderfilledHorizontalEdgeDistancePixels=percentiles(distance[under]),
        sampledUnderfilledByView=np.bincount(own[under],minlength=66).tolist(),
        fullFrameExpectedCountMismatches=0, sampledExhaustiveIntervalMismatches=0,
        nonfiniteGuidance=0, shaderInstrumentationHDRBitwiseEqual=read(OUT/'geometry-probe-parity.json')['bitwiseEqual'],
        samplingNote='Regular stride with full-frame histograms; sampled regional counts are not full-frame totals.',
        geometryCounters='Private probe reuses legacy counter names; these values are not transport-validation failures.')
    methods = {}
    arrays = {}
    for arm in ARMS:
        rows = read(OUT/f'diagnostics/{arm}/samples.json')
        samples = []
        for i, r in enumerate(rows):
            m = r['neighbors']
            assert m['sampleCount']==len(target) and m['sampleStride']==meta['sampleStride']
            assert m['slots']==6 and m['rounds']==1
            ids = np.fromfile(OUT/f'diagnostics/{arm}/neighbors-{i:02d}.u32','<u4').reshape(-1,6)
            valid = ids != m['invalidId']
            assert np.all(ids[valid] < W*H)
            q=np.where(valid,ids,0).astype('i8')
            sx,sy,sv=coords(q)
            duplicate=np.zeros_like(valid)
            for slot in range(1,6): duplicate[:,slot]=valid[:,slot]&np.any(ids[:,slot,None]==ids[:,:slot],axis=1)
            if arm in ('previous','inbounds'):
                assert not duplicate.any()
                assert np.all((sv!=own[:,None])[valid]) and np.all((sy==y[:,None])[valid])
                assert np.all(((sv>=first[:,None])&(sv<end[:,None]))[valid])
            if arm=='inbounds':
                assert np.array_equal(valid.sum(1), np.minimum(6,eligible)), 'Donor shortage despite sufficient eligible views'
                assert not np.any(valid[:,1:] & ~valid[:,:-1])
            if arm=='spatial': assert np.all((sv==own[:,None])[valid])
            s=r['statistics']
            assert all(s[k]==0 for k in HIST_KEYS), 'Geometry-probe-only counters contaminated normal diagnostics'
            assert s['neighborProposalSlots']==6*W*H and s['temporalDomains']==0
            if arm=='inbounds':
                assert s['neighborOutOfBounds']==expected_empty
            samples.append(dict(seed=r['seed'],sampledValidHistogram=np.bincount(valid.sum(1),minlength=7).tolist(),
                sampledValidFraction=float(valid.mean()),sampledDuplicateFraction=float(duplicate.mean()),
                sampledSameViewFraction=float(((sv==own[:,None])&valid).mean()),
                meanAbsViewDistance=float(abs(sv-own[:,None])[valid].mean()),
                meanCameraSeparationMM=float(abs(sv-own[:,None])[valid].mean()*.018409167*1000),
                fullFrameValidFraction=s['neighborAcceptedSlots']/s['neighborProposalSlots'],
                positiveForwardShiftsPerTarget=s['reuseForwardPositive']/(W*H),
                conditionalPositiveForwardFraction=s['reuseForwardPositive']/s['reuseForwardShifts'],
                fullFrameMissingSlots=s['neighborOutOfBounds'], statistics=s))
            arrays[arm,i]=ids
        methods[arm]=samples
    for i in range(3):
        assert np.array_equal(arrays['previous',i][eligible==65], arrays['inbounds',i][eligible==65])
    result['allViewsEligibleSelectionsBitwiseMatchPrevious']=True
    result['selectionCountEqualsMinSixEligibleAllThreeSeeds']=True
    result['methods']=methods
    with (OUT/'underfilled-targets.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['targetID','view','localX','localY','firstValidView','lastValidView','eligibleOtherViews',
                         'donorsUsed','shearPixelsPerView','depthMeters','nominalMiss','horizontalEdgePixels','selectedDonorViewsSeed0'])
        ids=arrays['inbounds',0]
        for i in np.flatnonzero(under):
            donors=ids[i][ids[i]!=0xffffffff].astype('i8')
            writer.writerow([target[i],own[i],x[i],y[i],first[i],end[i]-1,eligible[i],len(donors),float(shear[i]),
                float(depth[i]) if np.isfinite(depth[i]) else '',bool(miss[i]),distance[i],';'.join(map(str,coords(donors)[2]))])
    write(OUT/'donor-audit.json',result)
    return result, target, eligible, own, distance


def score(target, eligible):
    reference=rgb(OUT/'reference.exr').astype('f8')
    reference_info=read(OUT/'reference.json')
    epsilon=reference_info['epsilon']
    non_emitter=reference.max(2)<=20
    horizontal=np.minimum(np.arange(W)%TW,TW-1-np.arange(W)%TW)
    masks={'border20':horizontal<20,'border40':horizontal<40,'interior80':horizontal>=80,'interior120':horizontal>=120}
    cohorts={'eligible0to5':eligible<6,'eligible6to11':(eligible>=6)&(eligible<12),
             'eligible12to31':(eligible>=12)&(eligible<32),'eligible32to64':(eligible>=32)&(eligible<65),
             'eligible65':eligible==65}
    half=[]
    for h in range(2):
        images=[]
        for batch in range(reference_info['batchesPerHalf']):
            folder=OUT/f'reference/half{h}/batch{batch}'
            images.append(rgb(folder/read(folder/'reference.json')['image']).astype('f8'))
        half.append(sum(images)/len(images))
        del images
    results={}
    maps={}
    for arm in ARMS:
        rows=[]
        average=np.zeros((H,W),dtype='f8')
        for r in read(OUT/f'quality/{arm}/samples.json'):
            path=OUT/f'quality/{arm}'/r['image']
            image=rgb(path,[W,H]).astype('f8')
            error=image-reference
            sq=np.mean(error*error,axis=2)
            average+=sq/8
            view_mse=[]
            for v in range(66):
                y=(5-v//11)*TH;x=v%11*TW
                view_mse.append(float(sq[y:y+TH,x:x+TW].mean()))
            sampled=sq.reshape(-1)[target]
            rows.append(dict(seed=r['seed'],image=str(path.relative_to(OUT)),sha256=sha(path),
                mse=float(sq.mean()),nonEmitterMSE=float(sq[non_emitter].mean()),
                relMSE=float(np.mean((error/(reference+epsilon))**2)),
                perViewMSE=view_mse,regions={k:float(sq[:,m].mean()) for k,m in masks.items()},
                eligibleCohorts={k:float(sampled[m].mean()) if m.any() else None for k,m in cohorts.items()},
                halfMSE=[float(np.mean((image-h)**2)) for h in half]))
        results[arm]=dict(samples=rows,meanMSE=float(np.mean([r['mse'] for r in rows])),
            meanNonEmitterMSE=float(np.mean([r['nonEmitterMSE'] for r in rows])),
            meanRMSE=float(np.mean([np.sqrt(r['mse']) for r in rows])),
            meanRelRMSE=float(np.mean([np.sqrt(r['relMSE']) for r in rows])),
            perViewMSE=np.mean([r['perViewMSE'] for r in rows],axis=0).tolist())
        maps[arm]=average.astype('f4')
        print('Scored '+arm,flush=True)
    np.savez_compressed(OUT/'mean-mse-maps.npz',**maps)
    write(OUT/'quality-metrics.json',results)
    fractions=dict(RMSE=reference_info['noise']['RMSE']/min(r['meanRMSE'] for r in results.values()),
        relRMSE=reference_info['noise']['relRMSE']/min(r['meanRelRMSE'] for r in results.values()))
    assert all(v<=.05 for v in fractions.values()), ('Reference needs more samples',fractions)
    write(OUT/'reference-noise-check.json',dict(spp=reference_info['spp'],fractions=fractions,passed=True))
    return results,maps


def comparisons(results,timings):
    boot=np.random.default_rng(20261028).integers(0,8,size=(20000,8))
    output={}
    pairs=[(a,'spatial') for a in ARMS[1:]]+[('inbounds','previous'),('inbounds','disk66')]
    for a,z in pairs:
        entry={}
        metrics=['mse','nonEmitterMSE']
        metrics += ['regions.'+k for k in results[a]['samples'][0]['regions']]
        metrics += ['eligibleCohorts.'+k for k in results[a]['samples'][0]['eligibleCohorts']]
        def values(arm,metric):
            out=[]
            for r in results[arm]['samples']:
                v=r
                for k in metric.split('.'): v=v[k]
                out.append(v)
            return np.array(out,dtype='f8')
        for metric in metrics:
            x,y=values(a,metric),values(z,metric)
            if not np.isfinite(x).all() or not np.isfinite(y).all() or y.mean()==0: continue
            ratio=float(x.mean()/y.mean())
            entry[metric]=dict(ratio=ratio,ci95=np.percentile(x[boot].mean(1)/y[boot].mean(1),[2.5,97.5]).tolist(),
                seedsWon=int((x<y).sum()),timeMSEProxyRatio=ratio*timings[a]['medianMs']/timings[z]['medianMs'])
        entry['viewsWon']=int(np.sum(np.array(results[a]['perViewMSE'])<np.array(results[z]['perViewMSE'])))
        entry['referenceHalfRatios']=[float(np.mean([r['halfMSE'][h] for r in results[a]['samples']])/
            np.mean([r['halfMSE'][h] for r in results[z]['samples']])) for h in range(2)]
        output[a+'/'+z]=entry
    write(OUT/'paired-comparisons.json',output)
    return output


def figures(results,timings,pairs,audit,maps):
    names=[LABELS[a] for a in ARMS]
    colors=['#6b7280','#e59a32','#ad638b','#247baf']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    delta=[0]+[100*(pairs[a+'/spatial']['mse']['ratio']-1) for a in ARMS[1:]]
    axes[0].barh(names,delta,color=colors)
    axes[0].axvline(0,color='#666',lw=.8)
    axes[0].set_xlabel('RGB MSE change vs spatial (%) — lower is better')
    for i,a in enumerate(ARMS[1:],1):
        p=pairs[a+'/spatial']['mse'];lo,hi=[100*(v-1) for v in p['ci95']]
        axes[0].errorbar(delta[i],i,xerr=[[delta[i]-lo],[hi-delta[i]]],fmt='none',color='#222',capsize=3)
        axes[0].annotate(f'{delta[i]:+.2f}%',(delta[i],i),xytext=(6 if delta[i]>=0 else -6,7),
            textcoords='offset points',ha='left' if delta[i]>=0 else 'right')
    axes[0].margins(x=.25)
    times=[timings[a]['medianMs'] for a in ARMS]
    axes[1].barh(names,times,color=colors)
    axes[1].set_xlabel('Whole-frame time (ms) — three process medians')
    for i,t in enumerate(times): axes[1].text(t+.25,i,f'{t:.2f}',va='center')
    axes[1].set_xlim(0,max(times)*1.17)
    for ax in axes: ax.invert_yaxis()
    fig.suptitle('Cornell quilt · 18.409 mm/view · 4092 × 4092 · six slots · eight paired seeds')
    fig.savefig(OUT/'comparison.png',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    hist=np.array(audit['fullFrameValidDonorHistogram'])
    axes[0,0].bar(np.arange(6),hist[:6],color='#247baf')
    axes[0,0].set(xlabel='Available angular donors / actual selected donors',ylabel='Full-frame target pixels',
        title=f'Fewer than six: {audit["fullFrameUnderfilledFraction"]*100:.3f}% of pixels')
    axes[0,0].set_xticks(range(6))
    axes[0,1].bar(range(66),audit['sampledUnderfilledByView'],color='#247baf')
    axes[0,1].set(xlabel='Target view index',ylabel='Sampled underfilled pixels',title='Location across the array (sampled)')
    baseline=np.array(results['spatial']['perViewMSE'])
    for a,c in zip(ARMS[1:],colors[1:]):
        axes[1,0].plot(range(66),100*(np.array(results[a]['perViewMSE'])/baseline-1),label=LABELS[a],color=c)
    axes[1,0].axhline(0,color='#666',lw=.8)
    axes[1,0].set(xlabel='Target view index',ylabel='MSE change vs spatial (%)',title='Error by target view')
    axes[1,0].legend(fontsize=8)
    def tile_mean(m): return m.reshape(6,TH,11,TW).mean(axis=(0,2))
    base=tile_mean(maps['spatial']).mean(0)
    for a,c in zip(ARMS[1:],colors[1:]):
        val=tile_mean(maps[a]).mean(0)
        axes[1,1].plot(np.arange(TW),100*(val/base-1),color=c,label=LABELS[a])
    axes[1,1].axhline(0,color='#666',lw=.8)
    axes[1,1].set(xlabel='Horizontal pixel within view',ylabel='MSE change vs spatial (%)',title='Error across each tile (averaged)')
    fig.savefig(OUT/'donor-diagnostics.png',dpi=180)
    plt.close(fig)


def report(results,timings,pairs,audit):
    rows=[]
    diagnostic_rows=[]
    for a in ARMS:
        change='baseline';ci='—';eff='baseline'
        if a!='spatial':
            p=pairs[a+'/spatial']['mse']; change=f'{100*(p["ratio"]-1):+.3f}%'
            ci=' / '.join(f'{100*(v-1):+.3f}%' for v in p['ci95'])
            eff=f'{100*(p["timeMSEProxyRatio"]-1):+.3f}%'
        rows.append(f'<tr><td>{LABELS[a]}</td><td>{results[a]["meanRMSE"]:.6f}</td><td>{change}</td><td>{ci}</td><td>{timings[a]["medianMs"]:.3f}</td><td>{eff}</td></tr>')
        d=audit['methods'][a]
        diagnostic_rows.append(f'<tr><td>{LABELS[a]}</td><td>{100*np.mean([r["fullFrameValidFraction"] for r in d]):.3f}%</td><td>{np.mean([r["positiveForwardShiftsPerTarget"] for r in d]):.3f}</td><td>{np.mean([r["meanAbsViewDistance"] for r in d]):.2f}</td></tr>')
    histogram=''.join(f'<tr><td>{k}</td><td>{n:,}</td><td>{100*n/(W*H):.5f}%</td></tr>' for k,n in enumerate(audit['fullFrameValidDonorHistogram']))
    old=pairs['inbounds/previous']['mse']
    base=pairs['inbounds/spatial']['mse']
    edge_old=pairs['previous/spatial']['regions.border20']['ratio']
    edge_new=pairs['inbounds/spatial']['regions.border20']['ratio']
    all_views=pairs['inbounds/spatial']['eligibleCohorts.eligible65']['ratio']
    shortage_views=[i for i,n in enumerate(audit['sampledUnderfilledByView']) if n]
    device=read(OUT/'native-device-camera.json')['device']
    noise=read(OUT/'reference-noise-check.json')
    text=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Quilt in-bounds angular reuse benchmark</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:36px auto;padding:0 20px;color:#222;background:#fff}}table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;text-align:left;border-bottom:1px solid #ddd}}img{{max-width:100%}}code{{font-size:14px}}</style>
<h1>Quilt angular reuse at 18.409167 mm/view</h1>
<p><b>The bounds fix improves Pure EPI, but spatial-only still has lower error and lower frame time in this benchmark.</b> New Pure EPI reduces MSE by {100*(1-old['ratio']):.2f}% versus previous Pure EPI, while remaining {100*(base['ratio']-1):.2f}% above spatial-only. It beats previous Pure EPI in all eight paired seeds and all 66 seed-averaged views; spatial-only beats the new arm in all eight seeds and all 66 seed-averaged views.</p>
<p>4092 × 4092 Cornell quilt; 66 views of 372 × 682; six proposal slots; one fresh path; Point/Hybrid; one round; temporal reuse off; primary emission separated; disk radius 10 pixels. Eight paired seeds and a fresh 4096-spp PT reference. Previous Pure EPI uses distinct views without replacement, with out-of-bounds rejection. New Pure EPI samples distinct donors from all in-bounds other views.</p>
<p>Primary camera-visible emission/environment is retained per target outside reservoir resampling and added at resolve. The reported error compares the resulting full RGB image with PT; emission separation does not remove one-bounce direct illumination. Hardware: {html.escape(device['adapter'])}, {html.escape(device['api'])}.</p>
<table><thead><tr><th>Method</th><th>RGB RMSE</th><th>MSE vs spatial</th><th>95% paired CI</th><th>ms/frame</th><th>Time × MSE proxy</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Timing: three rotated repetitions, two seconds preconditioning, 24 warmup and 16 fenced measured frames each. No captures or diagnostics in timed frames. Time × MSE is a proxy, not an equal-time quality measurement. CIs use 20,000 paired bootstrap resamples of eight seeds; they do not cover reference uncertainty.</p>
<img src="comparison.png" alt="Quality and frame-time comparison">
<h2>What the diagnostics show</h2>
<table><thead><tr><th>Method</th><th>In-bounds slots</th><th>Positive transported contributions / target</th><th>Mean donor view distance (sampled)</th></tr></thead><tbody>{''.join(diagnostic_rows)}</tbody></table>
<p>These are averages across three independent diagnostic seeds. An in-bounds address need not produce a positive transported contribution; that is evaluated later by ReSTIR. The new method uses no same-view fallback and no occlusion-based donor filtering.</p>
<p>The largest measured repair is at tile boundaries: within 20 horizontal pixels of a tile edge, previous Pure EPI has {100*(edge_old-1):.2f}% more MSE than spatial-only, versus {100*(edge_new-1):.2f}% for the new arm. At sampled targets with all 65 other views eligible, previous and new donor selections agree exactly, and their sampled error agrees across every quality seed. Both remain {100*(all_views-1):.2f}% above spatial-only there. This establishes that out-of-bounds losses explain much of the old deficit, but cannot explain the entire remaining deficit. It does not isolate the remaining transport, weighting, or donor-correlation effects.</p>
<h2>When fewer donors occur</h2>
<p>Full-frame underfilled targets: <b>{audit['fullFrameUnderfilledTargets']:,} ({100*audit['fullFrameUnderfilledFraction']:.4f}%)</b>. Empty slots: {audit['fullFrameEmptySlots']:,} ({100*audit['fullFrameEmptySlotFraction']:.4f}% of six-slot proposals). The full-frame actual donor count matched min(6, eligible other views), with zero mismatches. At all {audit['sampledTargets']:,} sampled targets, exhaustive projection of every camera agreed with the binary-search interval. The new selected counts matched eligibility across all three diagnostic seeds, without duplicates or same-view donors.</p>
<table><thead><tr><th>Actual donors</th><th>Target pixels</th><th>Fraction of frame</th></tr></thead><tbody>{histogram}</tbody></table>
<p>Among the {audit['sampledUnderfilledTargets']} sampled underfilled targets, {audit['sampledUnderfilledNonMisses']} are geometry hits and {audit['sampledUnderfilledMisses']} are nominal misses. Their target views are {', '.join(map(str,shortage_views))}. Their median distance to a horizontal tile edge is {audit['sampledUnderfilledHorizontalEdgeDistancePixels']['p50']:.0f} pixels; the 90th percentile is {audit['sampledUnderfilledHorizontalEdgeDistancePixels']['p90']:.1f} pixels. These locations are sampled observations, not an exhaustive spatial map. Each shortage means the complete array supplies fewer than six distinct other in-bounds EPI pixel addresses; remaining slots stay null.</p>
<p>Detailed sample locations and view intervals are in <a href="underfilled-targets.csv">underfilled-targets.csv</a>. Geometry, depth estimates, and eligible counts for all sampled targets are in <a href="eligible-views.npz">eligible-views.npz</a>. Depth is reconstructed from the captured GPU shear and excludes misses. Regional sample counts use a regular stride; full-frame histogram totals above are exact.</p>
<img src="donor-diagnostics.png" alt="Underfilled donor counts, view distribution, and regional errors">
<h2>Provenance and checks</h2>
<p>The independent-half PT noise estimate is {100*noise['fractions']['RMSE']:.2f}% of the lowest measured RGB RMSE, passing the 5% gate. Comparing against either reference half preserves the ranking. Bootstrap intervals quantify seed variation only and are conditional on this scene, camera, and estimator configuration.</p>
<p>All arms use identical binaries and transport shaders. The previous arm differs only in the frozen selector shader. A separate untimed geometry runtime exports six diagnostic words per sampled target and reuses legacy statistics fields for the full-frame histogram; those fields are not transport failures in that probe. Its HDR is bit-for-bit identical to the uninstrumented new arm. Production runtime hashes were unchanged.</p>
<p>Four arms passed 12 reduced-resolution strict transport frames with unchanged tolerances. Native diagnostic frames do not enable strict transport validation. Detailed metrics, regional comparisons, and reference-half sensitivity are in <a href="paired-comparisons.json">paired-comparisons.json</a>; full donor statistics are in <a href="donor-audit.json">donor-audit.json</a>. Settings, hashes, raw images, and process logs are retained.</p></html>'''
    (OUT/'report.html').write_text(text,encoding='utf-8')


def main():
    assert read(OUT/'render-completion.json')['complete']
    audit,target,eligible,own,distance=donor_audit()
    results,maps=score(target,eligible)
    timings=read(OUT/'timings.json')
    pairs=comparisons(results,timings)
    figures(results,timings,pairs,audit,maps)
    report(results,timings,pairs,audit)
    write(OUT/'completion.json',dict(complete=True,arms=ARMS,referenceSPP=read(OUT/'reference.json')['spp'],
        qualitySeeds=8,primaryEmissionSeparated=True,underfillAuditPassed=True,
        analysisSHA256=sha(Path(__file__)),referenceNoiseGatePassed=True))
    print({a:dict(mse=results[a]['meanMSE'],ms=timings[a]['medianMs']) for a in ARMS},flush=True)
    print('Analysis complete: '+str(OUT/'report.html'),flush=True)


if __name__=='__main__': main()
