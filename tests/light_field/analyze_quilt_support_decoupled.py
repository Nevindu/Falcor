"""Unified, provenance-preserving report for decoupled quilt angular ablations."""
import argparse, html, os, shutil
from pathlib import Path
from itertools import combinations
import numpy as np
from benchmark_quilt_support_decoupled import bind, OUT, A, PRIOR, BASE, ARMS, NEW_ARMS, OLD_ARMS, SUPPORT, SEEDS
import analyze_quilt_count_decoupled as core
from single_view_equal_time import read,write,sha,rgb
from analyze_quilt_schedules import paired

bind()

class RelativeScorer(core.Scorer):
    """Also retain exact pixelwise relative luminance error before compact cleanup."""
    def __init__(self):
        super().__init__()
        self.epsilon=.01*float(np.mean(self.ref,axis=(0,1))@core.WEIGHTS['Rec709'])

    def relative(self,arm,seed,path):
        dest=A/f'relative/{arm}/{seed}.json'
        if dest.exists():return
        image=rgb(Path(path));total=0.
        for start in range(0,4092,64):
            x=image[start:start+64].astype('f8');x[self.mask[start:start+64]]=0
            ref=self.ref[start:start+64]@core.WEIGHTS['Rec709']
            e=x@core.WEIGHTS['Rec709']-ref
            total+=float(np.sum((e/(ref+self.epsilon))**2))
        write(dest,dict(relativeLuminanceMSE=total/(4092**2),epsilon=self.epsilon,
            definition='mean(((Y-Yref)/(Yref+0.01*mean(Yref)))^2); emission removed, full-quilt denominator; Rec709',
            sourceSHA256=sha(Path(path)),referenceFingerprint=self.reference['fingerprint']))

    def score(self,message):
        kept=dict(message,retain=True,allowDelete=False)
        reply=super().score(kept)
        self.relative(message['arm'],message['seed'],message['image'])
        if message.get('allowDelete') and not message.get('retain',True):
            record=A/f'captures/{message["arm"]}/{message["seed"]}.json'
            obj=read(record);obj['retained']=False;write(record,obj)
            core.safe_unlink(message['image'],OUT/'quality')
        return reply

core.Scorer=RelativeScorer

def link(path,label):
    return '<a href="'+html.escape(Path(os.path.relpath(path,A)).as_posix())+'">'+html.escape(label)+'</a>'

def frontier(rows,ordered):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    colors=plt.get_cmap('tab20')(np.arange(len(ordered)))
    for arm,color in zip(ordered,colors):
        r=rows[arm]
        for ax,field,title in zip(axs,['RGBMSE','luminanceMSE'],['Linear RGB MSE','Rec.709 luminance MSE']):
            ax.scatter(r['timeMs'],r[field],color=color,label=arm,s=35)
            ax.set(xlabel='Complete frame time (ms)',ylabel=title);ax.grid(alpha=.2)
    axs[0].legend(fontsize=8,ncol=2,loc='upper right',framealpha=.95)
    fig.savefig(A/'all-configurations.png',dpi=150);plt.close(fig)

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    core.prepare();core.quality_summary()
    q=read(A/'quality.json');times=read(OUT/'timings.json');provenance=read(OUT/'timing-provenance.json')
    neighbors=read(A/'neighbor-analysis.json') if (A/'neighbor-analysis.json').exists() else core.neighbor_analysis()
    output={}
    for arm in ARMS:
        p=A/f'output-correlation-{arm}.json'
        if not p.exists():write(p,core.output_correlation(arm))
        output[arm]=read(p)
        print('Output correlation complete',arm,flush=True)
    rows={}
    for arm,(n,k) in ARMS.items():
        m=q['arms'][arm]['metrics'];t=times[arm]['medianMs']
        rows[arm]=dict(arm=arm,N=n,K=k,timeMs=t,RGBMSE=m['RGB']['MSE'],RGBRMSE=m['RGB']['RMSE'],
            luminanceMSE=m['Rec709']['MSE'],luminanceRMSE=m['Rec709']['RMSE'],timeRGBMSE=t*m['RGB']['MSE'],
            timeLuminanceMSE=t*m['Rec709']['MSE'],timingFresh=provenance[arm]['fresh'],
            incomingCorrelation=neighbors[arm]['correlation']['shiftBeforeMIS']['Rec709']['pooledRho'],
            angularOutputCorrelation=output[arm]['angular_1']['Rec709']['rho'],
            horizontalOutputCorrelation=output[arm]['horizontal_1']['Rec709']['rho'],
            fewerNeighborsFraction=neighbors[arm]['fewerNeighborsTargetFraction'])
    fixed=['SSS',*SUPPORT];contrasts={}
    for baseline,new in combinations(fixed,2):
        entry={}
        for metric in ['RGB','Rec709']:
            x=q['arms'][new]['metrics'][metric];y=q['arms'][baseline]['metrics'][metric]
            entry[metric]=paired(x['perSeedMSE'],y['perSeedMSE'],21)
            entry[metric]['referenceHalves']=[paired(x[h],y[h],21) for h in ['halfA','halfB']]
        contrasts[new+'_vs_'+baseline]=entry
    write(A/'support-comparisons.json',contrasts)
    ordered=['SSS','SSA-1-1','SSA-2-2','SSA-4-4','SSA-8-1','SSA-8-6','SSA-8-8',*NEW_ARMS]
    summary=dict(rows=[rows[a] for a in ordered],fixedSixNeighbors=fixed,referenceSPP=32768,
                 bestFixedSupportRGB=min(SUPPORT,key=lambda a:rows[a]['RGBMSE']),
                 bestFixedSupportLuminance=min(SUPPORT,key=lambda a:rows[a]['luminanceMSE']),
                 bestAllRGB=min(rows,key=lambda a:rows[a]['RGBMSE']),bestAllTimeRGBMSE=min(rows,key=lambda a:rows[a]['timeRGBMSE']))
    scorer=RelativeScorer()
    for seed in SEEDS:
        old=read(A/f'captures/SSA-8-6/{seed}.json');scorer.relative('SSA-8-6',seed,old['source']['path'])
    relative={a:float(np.mean([read(A/f'relative/{a}/{s}.json')['relativeLuminanceMSE'] for s in SEEDS])) for a in SUPPORT}
    summary['relativeLuminance']={a:dict(MSE=v,RMSE=float(np.sqrt(v)),timeMSE=rows[a]['timeMs']*v) for a,v in relative.items()}
    write(A/'summary.json',summary)
    # Error and time-error products for the controlled fixed-six experiment.
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,field,title in zip(axs.flat,['RGBMSE','luminanceMSE','timeRGBMSE','timeLuminanceMSE'],
                             ['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE','Frame ms × luminance MSE']):
        ns=[ARMS[a][0] for a in SUPPORT]
        ax.plot(ns,[rows[a][field] for a in SUPPORT],'o-',label='SSA, six angular neighbors')
        ax.axhline(rows['SSS'][field],ls='--',c='gray',label='SSS, six spatial neighbors')
        ax.set(xlabel='Eligible other-view support N',ylabel=title,xticks=ns);ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.savefig(A/'fixed-six-support.png',dpi=150);plt.close(fig)
    frontier(rows,ordered)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for arm in fixed:
        for ax,kind,lags in [(axs[0],'angular',[1,2,4,8]),(axs[1],'horizontal',[1,4,10])]:
            ax.plot(lags,[output[arm][f'{kind}_{l}']['Rec709']['rho'] for l in lags],'.-',label=arm)
    axs[0].set(xlabel='View separation',ylabel='Seed-centered Rec.709 correlation',title='Aligned output noise')
    axs[1].set(xlabel='Horizontal pixel separation',ylabel='Seed-centered Rec.709 correlation',title='Within-view output noise');axs[1].legend(fontsize=8)
    fig.savefig(A/'support-correlation.png',dpi=150);plt.close(fig)
    y=(5-32//11)*682;x=32%11*372
    ref=np.load(A/'cache/reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)[y:y+682,x:x+372];ref[mask]=[85,60,20]
    tiles={'reference':ref}
    for arm in ordered:
        path=Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path'])
        tiles[arm]=rgb(path)[y:y+682,x:x+372]
    for arm,tile in tiles.items():
        display=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2)
        Image.fromarray(np.rint(255*display).astype('u1')).save(A/f'view32-{arm}.png')
    fig,axs=plt.subplots(2,4,figsize=(12,11),layout='constrained')
    for ax,arm in zip(axs.flat,['reference',*fixed]):
        ax.imshow(Image.open(A/f'view32-{arm}.png'));ax.set_title(arm if arm!='reference' else 'Reference 32,768 spp');ax.axis('off')
    fig.savefig(A/'view32-fixed-six.png',dpi=145);plt.close(fig)
    def table(arms):
        body=''
        for a in arms:
            r=rows[a];body+=f'<tr><td>{a}</td>'+''.join(f'<td>{r[f]:.6f}</td>' for f in ['timeMs','RGBMSE','luminanceMSE','luminanceRMSE','timeRGBMSE','timeLuminanceMSE'])+'</tr>'
        return '<div class="scroll"><table><tr><th>N/K</th><th>Frame ms</th><th>RGB MSE</th><th>Y709 MSE</th><th>Y709 RMSE</th><th>ms × RGB MSE</th><th>ms × Y709 MSE</th></tr>'+body+'</table></div>'
    selected=''
    for arm in SUPPORT[1:]:
        c=contrasts[arm+'_vs_SSA-6-6']
        selected+=f'<tr><td>{arm} versus SSA-6-6</td>'
        for metric in ['RGB','Rec709']:
            v=c[metric];selected+=f'<td>{v["relativePercent"]:+.2f}% [{v["relativeCI95"][0]:+.2f}%, {v["relativeCI95"][1]:+.2f}%]</td>'
        selected+='</tr>'
    relative_table='<table><tr><th>Other views</th><th>Frame ms</th><th>Y709 RMSE</th><th>Y709 relRMSE</th><th>ms × RMSE²</th><th>ms × relRMSE²</th></tr>'
    for a in SUPPORT:
        r=rows[a];v=summary['relativeLuminance'][a]
        relative_table+=f'<tr><td>{r["N"]}</td><td>{r["timeMs"]:.3f}</td><td>{r["luminanceRMSE"]:.6f}</td><td>{v["RMSE"]:.6f}</td><td>{r["timeLuminanceMSE"]:.6f}</td><td>{v["timeMSE"]:.6f}</td></tr>'
    relative_table+='</table>'
    diagnostics=''
    for a in ordered:
        d=neighbors[a];r=rows[a];rho=r['incomingCorrelation'];num='N/A' if rho is None else f'{rho:.4f}'
        diagnostics+=f'<tr><td>{a}</td><td>{100*d["inBoundsFraction"]:.3f}%</td><td>{100*d["positiveShiftFraction"]:.3f}%</td><td>{100*r["fewerNeighborsFraction"]:.3f}%</td><td>{num}</td><td>{r["angularOutputCorrelation"]:.4f}</td><td>{r["horizontalOutputCorrelation"]:.4f}</td></tr>'
    legacy=[(BASE/'analysis/report.html','One-round Pure EPI support (coupled shading)'),
            (BASE/'epi8-extension/analysis/report.html','One-round EPI-8 extension'),
            (BASE/'round3/analysis/report.html','Three-round Pure EPI support (coupled shading)'),
            (BASE/'schedule-e1/analysis/report.html','Reuse ordering: SSS, ASS, SAS, SSA'),
            (BASE/'ssa-support/analysis/report.html','Previous SSA fixed-six support sweep (coupled shading)'),
            (PRIOR/'analysis/report.html','Previous decoupled N/K count ablation'),
            (BASE/'ssa8-matched-pt/analysis/report.html','Earlier non-temporal matched PT comparison'),
            (PRIOR.parent/'ssa8-decoupled-matched-pt/analysis/report.html','Decoupled SSA-8 matched PT comparison')]
    archive=''.join('<li>'+link(p,label)+'</li>' for p,label in legacy if p.exists())
    capturelinks=''.join('<li>'+a+': '+link(A/f'view32-{a}.png','view 32')+' · '+link(Path(read(A/f'captures/{a}/{SEEDS[0]}.json')['source']['path']),'first-seed quilt HDR')+'</li>' for a in ordered)
    floor=max(q['arms'][a]['metrics']['RGB']['referenceNoiseRMSEFraction'] for a in ARMS)
    fresh=[a for a in ordered if provenance[a]['fresh']];reused=[a for a in ordered if not provenance[a]['fresh']]
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Quilt angular reuse — consolidated decoupled ablations</title>
<style>body{{font:16px/1.6 system-ui;max-width:1400px;margin:32px auto;padding:0 24px;background:#f7f9fb;color:#203244}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto}}.note{{background:#e2f0e8;padding:15px}}a{{color:#165d99}}</style>
<h1>Quilt angular reuse: consolidated decoupled ablations</h1>
<p class="note">Best fixed-six support by RGB MSE: <b>{summary['bestFixedSupportRGB']}</b>; by Rec.709 MSE: <b>{summary['bestFixedSupportLuminance']}</b>. Best RGB error and time×RGB error among all configurations: <b>{summary['bestAllRGB']}</b> and <b>{summary['bestAllTimeRGBMSE']}</b>.</p>
<p>Falcor 9 · fully Lambertian Cornell with emission-only light · 4092×4092 quilt · 66 views · 18.409167 mm/view · one tree · three rounds · decoupled shading on · temporal reuse, accumulation and denoising off. N/K means N eligible <b>other views</b> and K requested angular neighbors. Target view is excluded. The two spatial rounds each use six neighbors and radius 10 px.</p>
<nav><a href="#support">Fixed-six support</a> · <a href="#count">Neighbor-count experiments</a> · <a href="#diagnostics">Diagnostics</a> · <a href="#images">Images</a> · <a href="#archive">Experiment archive</a></nav>
<h2 id="support">Angular support at six neighbors</h2>{table(fixed)}<img src="fixed-six-support.png" alt="Fixed-six support error and time error diagnostics">
<h3>Luminance table with relative error</h3>{relative_table}<p>Relative error is defined explicitly as sqrt(mean(((Y−Yref)/(Yref+epsilon))²)), epsilon=0.01×mean(Yref), using the emission-separated reference and Rec.709. This avoids assuming the unrecorded relative-error convention behind the pasted slide. Values are sqrt(mean seed MSE); the time products use unrounded mean MSE.</p>
<p>N=6,12,16,32,65 were rendered with decoupled shading; all 16 N8/K6 quality seeds were reused. Fresh timing-only checks include N8/K6 and SSS. This controlled comparison changes support while retaining the same six neighbors per round.</p>
<table><tr><th>Comparison</th><th>RGB MSE change [adjusted 95% interval]</th><th>Y709 MSE change [adjusted 95% interval]</th></tr>{selected}</table>
<p>Intervals use paired seed differences, Bonferroni correction over all 21 comparisons in this seven-configuration family, and t(15). Percentage bounds divide absolute-difference bounds by the observed baseline mean; they are not ratio confidence intervals. Independent reference-half sensitivity is saved.</p>
<h2 id="count">All support and neighbor-count ablations</h2>{table(ordered)}<img src="all-configurations.png" alt="All decoupled configurations by error and time">
<p>1/1 versus 8/1 isolates support at one neighbor. 8/1, 8/6 and 8/8 isolate neighbor count at support eight. The diagonal 1/1→2/2→4/4→8/8 changes both support and count. All 12 configurations use the same seeds, reference and mask. The consolidated statistics use 66 pairwise comparisons per metric. Time×MSE is an efficiency proxy, not a rendered equal-time average.</p>
<h2 id="diagnostics">Selection, correlation and validation</h2>
<p><b>Spatial rounds:</b> each target samples six offsets from Falcor's disk sequence at radius 10 tile pixels, within its own view. The per-round sampling state changes between rounds. <b>Angular round:</b> EPI projection uses target depth/disparity to locate one pixel in each selected other view, with zero disk offset. Reservoirs are read from the previous round and written to the next bank. The same Hybrid path-shift, visibility checks and MIS weighting apply. <b>Decoupled shading:</b> the last round accumulates the weighted RGB terms from the canonical path and neighbors; it also retains the selected reservoir. Separated primary emission is added once.</p>
<p>{link(OUT/'runtime/shaders/ReSTIRPathTracing/LFReuse.cs.slang','Reuse and final-round shader')} · {link(OUT/'runtime/shaders/ReSTIRPathTracing/LFQuiltDisk.slang','Disk and EPI selection')} · {link(PRIOR/'private-ReSTIRPathTracingLF.cpp','Validated private host dispatch')}</p>
<table><tr><th>Configuration</th><th>In-bounds slots</th><th>Positive shifted contribution</th><th>Targets with fewer neighbors</th><th>Incoming Y709 correlation</th><th>Output angular lag 1</th><th>Output horizontal lag 1</th></tr>{diagnostics}</table>
<img src="support-correlation.png" alt="Angular and within-view output correlation across support">
<p>The complete geometric in-bounds interval is computed from EPI projection. An N+1-view window is centered/clamped within it; the target is excluded. K distinct neighbors are sampled without replacement. Occluded or zero shifted contributions are not refilled. Six are used unless fewer eligible other views exist. Incoming correlation uses the same fixed interior surface cohort and zero terms are retained; K1 is undefined. Output noise is centered per location across 16 seeds on geometry-fixed aligned pairs.</p>
<p>Strict transport validation passed with unchanged tolerances. The existing validated runtime is reused byte-for-byte. Probe HDRs match uninstrumented quality captures. The first two spatial rounds and the SS input are bitwise identical across all configurations. Weighted terms reconstruct the final decoupled RGB within FP32 tolerance. Reports retain eligible-count histograms, selected view offsets, positive-shift rates and covariance diagnostics.</p>
<h2 id="images">Representative view 32</h2><img src="view32-fixed-six.png" alt="Reference and fixed-six support renders"><p>First paired seed; common Reinhard and gamma 1/2.2 display. Metrics use full-quilt linear HDR.</p><ul>{capturelinks}</ul>
<h2>Measurement and storage</h2>
<p>16 paired seeds, each scored individually. RGB MSE is primary; Rec.709 luminance uses [0.2126,0.7152,0.0722] before squaring, with RMSE = sqrt(mean seed MSE). The reservoir-target [0.299,0.587,0.114] diagnostic is also saved. Primary emission is removed with the fixed emitter mask; the full-quilt denominator includes black and emitter pixels. No denoising, tone mapping, seed averaging or reference-noise subtraction affects metrics.</p>
<p>The independently audited 32,768-spp reference is reused with no overlapping seeds across its halves or quality seeds. Maximum reference-noise/RGB-RMSE fraction: {100*floor:.2f}% (5% gate). Luminance noise fractions are retained separately. Three timing processes per fresh arm: 2 s preconditioning, 24 warmup frames and 16 fenced measured frames; capture/profiling/readbacks disabled, CV ≤5%.</p>
<p>Fresh timings: {', '.join(fresh)}. Reused same-day timings: {', '.join(reused) if reused else 'none'}. {link(OUT/'timing-bridge.json','Timing bridge checks')} document drift relative to the previous campaign.</p>
<p>Five new configurations retain one first-seed HDR each, all seed scores, per-view errors, compact output samples and compressed probes. Other new HDRs are deleted only after scoring and hashing. The superseded coupled support sweep's quality EXRs were removed at the user's request; reports, metrics, references and small preview images remain.</p>
<p>{link(BASE/'ssa-support/quality-capture-cleanup.json','Old quality-capture cleanup manifest')} · {link(BASE/'ssa-support/analysis/retained-previews/index.html','Preserved coupled quilt and view previews')}</p>
<h2 id="archive">Angular-support experiment archive</h2><p>These historical reports retain their original materials, shading mode and sampling definitions. They are separate from the unified decoupled tables above.</p><ul>{archive}</ul>
<p>{link(OUT/'plan.json','Plan')} · {link(A/'summary.json','Summary')} · {link(A/'quality.json','All 66 paired comparisons')} · {link(A/'support-comparisons.json','Fixed-six comparisons')} · {link(A/'neighbor-analysis.json','Neighbor diagnostics')} · {link(OUT/'validation.json','Validation')} · {link(OUT/'timings.json','Timing samples')}</p></html>'''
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
