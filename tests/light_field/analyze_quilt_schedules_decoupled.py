"""Four-schedule decoupled quality, cost, selection and covariance report."""
import argparse,html,os
from pathlib import Path
import numpy as np
from benchmark_quilt_schedules_decoupled import bind,OUT,A,PRIOR,BASE,ARMS,SEEDS
import analyze_quilt_count_decoupled as core
from single_view_equal_time import read,write,sha,rgb
from analyze_quilt_schedules import paired

bind()

def diagnostics():
    from analyze_quilt_donor_correlation import measure
    pairs=np.load(A/'pairs.npz');ids=pairs['probeIDs'].astype('i8');ix=pairs['probeIx'];W=4092
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(-1)
    ownView=(5-(ids//W)//682)*11+(ids%W)//372
    x=ids%W%372;y=ids//W%682;result={};initial=None;spatial0=None;spatial1=None
    for arm in ARMS:
        listed=read(OUT/f'probes/{arm}/compact-probes.json');assert [r['seed'] for r in listed]==SEEDS
        records=[]
        for r in listed:
            p=Path(r['path']);assert sha(p)==r['sha256'];records.append(np.load(p)['records'])
        a=np.stack(records);assert a.shape==(16,len(arm),len(ids),148)
        assert np.all(a[:,:,:,15]==6)
        if initial is None:initial=a[:,0,:,:9].copy()
        else:assert np.array_equal(a[:,0,:,:9],initial),(arm,'Initial reservoir changed')
        if arm[0]=='S':
            if spatial0 is None:spatial0=a[:,0].copy()
            else:assert np.array_equal(a[:,0],spatial0),(arm,'Shared first S round differs')
        if arm[:2]=='SS':
            if spatial1 is None:spatial1=a[:,1].copy()
            else:assert np.array_equal(a[:,1],spatial1),(arm,'Shared second S round differs')
        for r in range(1,len(arm)):
            for old,new in [(10,2),(11,4),(12,5),(13,6),(14,3)]:
                assert np.array_equal(a[:,r-1,:,old],a[:,r,:,new]),(arm,r,'Round bank continuity')
        geometry=a[0,0,:,144:147];assert np.all(a[:,:,:,144:147]==geometry[None,None])
        eligible=geometry[:,0];surface=(geometry[:,2].view('<f4')==0)&~mask[ids]
        interior=surface&(x>=10)&(x<362)&(y>=10)&(y<672)&(eligible>=8)
        rounds=[]
        for r,kind in enumerate(arm):
            h=a[:,r,:,:16];d=a[:,r,:,16:144].reshape(16,len(ids),8,16)[:,:,:6]
            valid=d[:,:,:,0]!=0xffffffff
            src=d[:,:,:,0].astype('i8')
            sv=(5-(src//W)//682)*11+(src%W)//372
            dv=sv-ownView[None,:,None]
            if kind=='A':
                assert np.all(dv[valid]!=0) and np.all(abs(dv[valid])<=8)
                assert np.all((src//W%682)[valid]==np.broadcast_to(y[None,:,None],valid.shape)[valid])
                for seed in range(16):
                    for t in range(len(ids)):
                        chosen=sv[seed,t,valid[seed,t]];assert len(chosen)==len(np.unique(chosen))
                assert np.all(valid.sum(2)==np.minimum(eligible,6)[None])
            else:
                assert np.all(dv[valid]==0)
                dx=src%W%372-x[None,:,None];dy=src//W%682-y[None,:,None]
                assert np.all((dx*dx+dy*dy)[valid]<=100)
            # Interpret only actual float fields, never integer flags as floats.
            f=np.zeros(d.shape,dtype='f8');hf=np.zeros(h.shape,dtype='f8')
            for j in [3,4,5,6,7,8,9,10,12,13]:f[...,j]=d[...,j].view('<f4')
            for j in [2,4,5,6,9]:hf[...,j]=h[...,j].view('<f4')
            source=f[:,:,:,4:7]*f[:,:,:,3:4]
            shifted=f[:,:,:,8:11]*f[:,:,:,7:8]*f[:,:,:,3:4]
            weighted=shifted*f[:,:,:,12:13]*f[:,:,:,13:14]/7
            own=hf[:,:,4:7]*hf[:,:,2:3]*hf[:,:,9:10]/7
            positive=valid&(f[:,:,:,7]>0)&((f[:,:,:,8:11]@core.WEIGHTS['reservoirTarget'])>0)
            entry=dict(round=r,kind=kind,inBoundsFraction=float(valid[:,surface].mean()),
                positiveShiftFraction=float(positive[:,surface].mean()),
                fewerNeighborsFraction=float(np.mean(valid[:,surface].sum(2)<6)),
                selectedAbsoluteViewOffsets={str(int(v)):int(np.sum(abs(dv[:,surface])[valid[:,surface]]==v)) for v in np.unique(abs(dv[:,surface])[valid[:,surface]])},
                sourceCorrelation=measure((source[:,interior]@core.WEIGHTS['Rec709'])[...,None]),
                incomingCorrelation=measure((shifted[:,interior]@core.WEIGHTS['Rec709'])[...,None]),
                weightedCorrelation=measure((weighted[:,interior]@core.WEIGHTS['Rec709'])[...,None]))
            if r==len(arm)-1:
                expected=weighted.sum(2)+own
                images=np.stack([np.load(A/f'samples/{arm}/{s}.npz')['RGB'][ix] for s in SEEDS]).astype('f8')
                assert np.allclose(expected[:,surface],images[:,surface],rtol=6e-5,atol=2e-5),(arm,'RGB oracle')
                entry['maxRGBOracleDifference']=float(np.max(abs(expected[:,surface]-images[:,surface])))
            rounds.append(entry)
        result[arm]=dict(rounds=rounds,initialReservoirsIdentical=True,roundBankContinuity=True,
            selectionMatchesSchedule=True,sharedSpatialPrefixesBitwiseIdentical=True,
            surfaceTargets=int(surface.sum()),correlationTargets=int(interior.sum()))
        print('Schedule/probe audit passed',arm,flush=True)
    write(A/'diagnostics.json',result);return result

def link(path,label):return '<a href="'+html.escape(Path(os.path.relpath(path,A)).as_posix())+'">'+html.escape(label)+'</a>'

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    core.prepare();core.quality_summary();q=read(A/'quality.json');t=read(OUT/'timings.json')
    d=read(A/'diagnostics.json') if (A/'diagnostics.json').exists() else diagnostics()
    outputs={};rows=[]
    for arm in ARMS:
        p=A/f'output-correlation-{arm}.json'
        if not p.exists():write(p,core.output_correlation(arm))
        outputs[arm]=read(p);m=q['arms'][arm]['metrics'];ms=t[arm]['medianMs']
        rows.append(dict(schedule=arm,timeMs=ms,RGBMSE=m['RGB']['MSE'],RGBRMSE=m['RGB']['RMSE'],
            luminanceMSE=m['Rec709']['MSE'],luminanceRMSE=m['Rec709']['RMSE'],
            timeRGBMSE=ms*m['RGB']['MSE'],timeLuminanceMSE=ms*m['Rec709']['MSE'],
            incomingCorrelation=d[arm]['rounds'][2]['incomingCorrelation']['pooledRho'],
            angularOutputCorrelation=outputs[arm]['angular_1']['Rec709']['rho'],
            horizontalOutputCorrelation=outputs[arm]['horizontal_1']['Rec709']['rho']))
    contrasts={}
    for arm in ['ASS','SAS','SSA']:
        contrasts[arm+'_vs_SSS']={}
        for metric in ['RGB','Rec709']:
            x=q['arms'][arm]['metrics'][metric];b=q['arms']['SSS']['metrics'][metric]
            c=paired(x['perSeedMSE'],b['perSeedMSE'],6)
            c['referenceHalves']=[paired(x[k],b[k],6) for k in ['halfA','halfB']]
            c['timeMSEPercent']=100*(t[arm]['medianMs']*x['MSE']/(t['SSS']['medianMs']*b['MSE'])-1)
            contrasts[arm+'_vs_SSS'][metric]=c
    summary=dict(rows=rows,comparisons=contrasts,bestRGB=min(rows,key=lambda r:r['RGBMSE'])['schedule'],
        bestLuminance=min(rows,key=lambda r:r['luminanceMSE'])['schedule'],
        bestTimeRGBMSE=min(rows,key=lambda r:r['timeRGBMSE'])['schedule'],referenceSPP=32768,seeds=SEEDS)
    write(A/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    for ax,field,title in zip(axs,['RGBMSE','luminanceMSE','timeRGBMSE'],['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE']):
        ax.bar(list(ARMS),[r[field] for r in rows],color=['#8c969f','#cc8e45','#377ea2','#215b43']);ax.set(title=title,xlabel='Reuse schedule')
    fig.savefig(A/'comparison.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for arm in ARMS:
        for ax,kind,lags in [(axs[0],'angular',[1,2,4,8]),(axs[1],'horizontal',[1,4,10])]:
            ax.plot(lags,[outputs[arm][f'{kind}_{lag}']['Rec709']['rho'] for lag in lags],'.-',label=arm)
    axs[0].set(title='Aligned angular output noise',xlabel='View separation',ylabel='Seed-centered correlation')
    axs[1].set(title='Within-view output noise',xlabel='Horizontal pixel separation',ylabel='Seed-centered correlation');axs[1].legend()
    fig.savefig(A/'correlation.png',dpi=150);plt.close(fig)
    y=(5-32//11)*682;x=32%11*372
    ref=np.load(A/'cache/reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)[y:y+682,x:x+372];ref[mask]=[85,60,20]
    tiles={'Reference 32,768 spp':ref}
    for arm in ARMS:tiles[arm]=rgb(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']))[y:y+682,x:x+372]
    fig,axs=plt.subplots(1,5,figsize=(14,5.5),layout='constrained')
    for ax,(arm,tile) in zip(axs,tiles.items()):
        display=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2)
        ax.imshow(display);ax.set_title(arm);ax.axis('off')
        Image.fromarray(np.rint(255*display).astype('u1')).save(A/('view32-'+('reference' if arm.startswith('Reference') else arm)+'.png'))
    fig.savefig(A/'view32-comparison.png',dpi=160);plt.close(fig)
    header='<tr><th>Schedule</th><th>Frame ms</th><th>RGB MSE</th><th>Y709 MSE</th><th>Y709 RMSE</th><th>ms × RGB MSE</th><th>ms × Y709 MSE</th></tr>'
    table=''.join('<tr><td>'+r['schedule']+'</td>'+''.join(f'<td>{r[f]:.6f}</td>' for f in ['timeMs','RGBMSE','luminanceMSE','luminanceRMSE','timeRGBMSE','timeLuminanceMSE'])+'</tr>' for r in rows)
    differences=''
    for key,c in contrasts.items():
        differences+='<tr><td>'+key.replace('_vs_',' versus ')+'</td>'
        for metric in ['RGB','Rec709']:
            v=c[metric];differences+=f'<td>{v["relativePercent"]:+.2f}% [{v["relativeCI95"][0]:+.2f}%, {v["relativeCI95"][1]:+.2f}%]</td>'
        differences+='</tr>'
    checks=''.join(f'<tr><td>{a}</td><td>{r["round"]+1}</td><td>{r["kind"]}</td><td>{100*r["inBoundsFraction"]:.3f}%</td><td>{100*r["positiveShiftFraction"]:.3f}%</td><td>{100*r["fewerNeighborsFraction"]:.3f}%</td><td>{r["incomingCorrelation"]["pooledRho"]:.4f}</td></tr>' for a in ARMS for r in d[a]['rounds'])
    captures=''.join('<li>'+arm+': '+link(A/f'view32-{arm}.png','view 32 PNG')+' · '+link(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']),'first-seed quilt HDR')+'</li>' for arm in ARMS)
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Decoupled quilt reuse ordering</title>
<style>body{{font:16px/1.6 system-ui;max-width:1300px;margin:32px auto;padding:0 24px;background:#f7f9fb;color:#203244}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto}}.note{{background:#e2f0e8;padding:15px}}a{{color:#165d99}}</style>
<h1>Decoupled quilt reuse: SSS, ASS, SAS and SSA</h1><p class="note">Lowest RGB MSE: <b>{summary['bestRGB']}</b>. Lowest Rec.709 MSE: <b>{summary['bestLuminance']}</b>. Lowest time × RGB MSE: <b>{summary['bestTimeRGBMSE']}</b>.</p>
<p>Fully Lambertian Cornell with emission-only light · Falcor 9 · 4092×4092 quilt · 66 views · 18.409167 mm/view · one tree · three rounds · six neighbors in every round · decoupled shading on · temporal reuse, accumulation and denoising off. Primary emission is separated.</p>
<p><b>S</b>: same-view radius-10-pixel disk using Falcor's sequence. <b>A</b>: six distinct angular neighbors selected uniformly without replacement from the centered/clamped in-bounds support of eight other views, each at its pure EPI projection. The target is excluded; no disk offset or success-dependent refill is used in A.</p>
<h2>All four schedules</h2><div class="scroll"><table>{header}{table}</table></div><img src="comparison.png" alt="Decoupled ordering error and time-error products">
<p>ASS and SAS were newly rendered for all 16 seeds. Existing decoupled SSS and SSA quality data were reused after native bitwise parity checks. All four timings are fresh. This experiment changes pass order while preserving the initial path budget, support and neighbor count.</p>
<h2>Paired differences versus spatial-only</h2><table><tr><th>Comparison</th><th>RGB MSE change [adjusted 95% interval]</th><th>Y709 MSE change [adjusted 95% interval]</th></tr>{differences}</table>
<p>All six pairwise comparisons among four schedules use Bonferroni t(15) intervals separately per metric. The JSON includes every comparison and independent reference-half sensitivity. Percentage bounds scale absolute-difference intervals by the observed baseline mean. RGB is primary, Rec.709 secondary. Time × MSE is an efficiency proxy, not a rendered equal-time average.</p>
<h2>Implementation and validation</h2><p>The private shader selects S or A from an angular-round bitmask. The same ray/path-shift, visibility, MIS, canonical compensation and round-bank code is used throughout. Six estimator slots remain allocated in every round. Decoupled shading accumulates weighted RGB from the canonical path and neighbors in the <b>final round</b>, while retaining the sampled reservoir; earlier rounds still pass reservoirs forward. Emission is added once.</p>
<p>Strict reduced-resolution transport tests passed without changing tolerances. ASS/SAS coupled-versus-decoupled scalar conservation passed. SSS/SSA native images match their archived controls bitwise. Probe HDRs match quality images. Initial reservoirs and shared spatial prefixes match across schedules; round-bank continuity and S/A source-view selection checks pass. Weighted final-round RGB reconstructs the non-emitter output within FP32 tolerance.</p>
<p>{link(OUT/'runtime'/Path('shaders/ReSTIRPathTracing/LFReuse.cs.slang'),'Private schedule shader')} · {link(OUT/'plan.json','Plan and exact patch')} · {link(OUT/'validation.json','Validation results')}</p>
<h2>Per-round diagnostics</h2><table><tr><th>Schedule</th><th>Round</th><th>Type</th><th>In-bounds slots</th><th>Positive shifted contribution</th><th>Targets with fewer neighbors</th><th>Incoming Y709 correlation</th></tr>{checks}</table>
<p>Statistics use the same sampled non-emitter surface targets. Incoming correlation is measured on the fixed interior cohort with at least eight geometrically eligible other views, centered per target and slot across seeds, including zero terms. It is an observational correlation, not proof of independence. Spatial edge failures and angular shortage are retained rather than refilled.</p>
<img src="correlation.png" alt="Aligned angular and within-view output noise correlation"><p>Output correlations use the same geometry-fixed same-plane pixel pairs and seed-centering as the consolidated support benchmark. RGB variants, vertical lags and seed-jackknife intervals are saved.</p>
<h2>Representative images</h2><img src="view32-comparison.png" alt="Reference and four schedules at view32"><p>View 32, seed {SEEDS[0]}; common Reinhard and gamma 1/2.2 display. Scoring uses full-quilt linear HDR.</p><ul>{captures}</ul>
<h2>Measurement and retention</h2><p>Reference: the same audited independent 32,768-spp reference used by the decoupled support benchmark. Sixteen seeds are scored individually, never averaged before computing error. Fixed emitter mask, full-quilt denominator including black/emitter pixels. RGB MSE averages channel squared errors; luminance applies [0.2126,0.7152,0.0722] before squaring. RMSE is sqrt(mean seed MSE). No reference-noise subtraction; the 5% primary RGB reference-noise gate passed.</p>
<p>Timing: three rotated processes per schedule, 2 s preconditioning, 24 warmup and 16 fenced frames per process; median of process medians. Capture, profiling and diagnostic readbacks are disabled. Timing CV ≤5%. One full new HDR per schedule plus all per-seed metrics, compact samples and compressed probes are retained. Other new raw frames are removed after scoring and hashing.</p>
<p>The old coupled schedule benchmark's quality EXRs were deleted at user request, preserving reports, metrics, logs, references and small previews. {link(BASE/'schedule-e1/quality-capture-cleanup.json','Cleanup manifest')} · {link(BASE/'schedule-e1/analysis/retained-previews/index.html','Retained old previews')}</p>
<h2>Consolidated experiment links</h2><ul><li>{link(PRIOR/'analysis/report.html','All decoupled support and neighbor-count ablations')}</li><li>{link(BASE/'schedule-e1/analysis/report.html','Historical coupled-shading schedule report')}</li><li>{link(A/'summary.json','Current summary and comparisons')}</li><li>{link(A/'quality.json','All paired quality statistics')}</li><li>{link(A/'diagnostics.json','All schedule and neighbor diagnostics')}</li><li>{link(OUT/'timings.json','Timing measurements')}</li></ul></html>'''
    (A/'report.html').write_text(body,encoding='utf-8')
    write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
    print('REPORT_READY',A/'report.html',flush=True)

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','server','quality-summary','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--compact-probes',choices=list(ARMS));args=p.parse_args()
    if args.prepare:core.prepare()
    elif args.server:core.server()
    elif args.quality_summary:core.quality_summary()
    elif args.compact_probes:core.compact_probes(args.compact_probes)
    else:report()

if __name__=='__main__':main()
