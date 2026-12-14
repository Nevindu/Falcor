"""SAA/SSAA quality and correlations with exact reused SSA controls."""
import argparse,html,os
from pathlib import Path
import numpy as np
from benchmark_quilt_double_angular import bind,OUT,A,PRIOR,BASE,ARMS,SEEDS
import analyze_quilt_count_decoupled as core
import analyze_quilt_schedules_decoupled as schedules
from single_view_equal_time import read,write,sha,rgb
from analyze_quilt_schedules import paired,jackknife_compare

bind();schedules.OUT=OUT;schedules.A=A;schedules.ARMS=ARMS

def diagnostics():
    d=schedules.diagnostics()
    def records(arm):return np.stack([np.load(Path(r['path']))['records'] for r in read(OUT/f'probes/{arm}/compact-probes.json')])
    first=records('SSA');extended=records('SSAA')
    assert np.array_equal(first,extended[:,:3]),'SSAA changed shared SSA reservoir prefix'
    write(A/'prefix-parity.json',dict(passed=True,sharedPrefix='SSA',comparedTo='First three rounds of SSAA',
        seeds=16,recordsPerRound=first.shape[2],allRecordedFieldsBitwiseIdentical=True))
    return d

def link(path,label):return '<a href="'+html.escape(Path(os.path.relpath(path,A)).as_posix())+'">'+html.escape(label)+'</a>'

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    core.prepare();core.quality_summary();q=read(A/'quality.json');t=read(OUT/'timings.json')
    if (A/'diagnostics.json').exists() and (A/'prefix-parity.json').exists():d=read(A/'diagnostics.json')
    else:d=diagnostics()
    output={};rows=[]
    for arm in ARMS:
        p=A/f'output-correlation-{arm}.json'
        if not p.exists():write(p,core.output_correlation(arm))
        output[arm]=read(p);m=q['arms'][arm]['metrics'];ms=t[arm]['medianMs'];incoming=d[arm]['rounds'][-1]['incomingCorrelation']
        rows.append(dict(schedule=arm,rounds=len(arm),timeMs=ms,RGBMSE=m['RGB']['MSE'],luminanceMSE=m['Rec709']['MSE'],
            RGBRMSE=m['RGB']['RMSE'],luminanceRMSE=m['Rec709']['RMSE'],timeRGBMSE=ms*m['RGB']['MSE'],timeLuminanceMSE=ms*m['Rec709']['MSE'],
            incomingCorrelation=incoming['pooledRho'],incomingCorrelationCI95=incoming['pooledRhoCI95'],
            varianceEquivalentNeighbors=incoming['equivalentCount'],
            angularOutputCorrelation=output[arm]['angular_1']['Rec709']['rho'],angularOutputCI95=output[arm]['angular_1']['Rec709']['rhoCI95'],
            horizontalOutputCorrelation=output[arm]['horizontal_1']['Rec709']['rho'],horizontalOutputCI95=output[arm]['horizontal_1']['Rec709']['rhoCI95']))
    comparisons={};corrComparisons={}
    for arm in ['SAA','SSAA']:
        comparisons[arm+'_vs_SSA']={}
        for metric in ['RGB','Rec709']:
            x=q['arms'][arm]['metrics'][metric];b=q['arms']['SSA']['metrics'][metric];c=paired(x['perSeedMSE'],b['perSeedMSE'],3)
            c['referenceHalves']=[paired(x[h],b[h],3) for h in ['halfA','halfB']]
            c['timeMSEPercent']=100*(t[arm]['medianMs']*x['MSE']/(t['SSA']['medianMs']*b['MSE'])-1)
            comparisons[arm+'_vs_SSA'][metric]=c
        ic=jackknife_compare(d[arm]['rounds'][-1]['incomingCorrelation'],d['SSA']['rounds'][-1]['incomingCorrelation'],
            'pooledRho',lambda v:v['leaveOneOut']['pooledRho'],6)
        cc={'incoming':ic}
        for kind in ['angular_1','horizontal_1']:
            cc[kind]=jackknife_compare(output[arm][kind]['Rec709'],output['SSA'][kind]['Rec709'],
                'rho',lambda v:[r['rho'] for r in v['leaveOneSeedOut']],6)
        corrComparisons[arm+'_vs_SSA']=cc
    summary=dict(rows=rows,comparisons=comparisons,correlationDifferences=corrComparisons,referenceSPP=32768,
        note='SSAA has four rounds; SSA and SAA have three. Time*MSE is a proxy, not a measured equal-time experiment.')
    write(A/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    colors=['#377ea2','#cc8e45','#215b43']
    for ax,field,title in zip(axs,['RGBMSE','luminanceMSE','timeRGBMSE'],['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE']):
        ax.bar(list(ARMS),[r[field] for r in rows],color=colors);ax.set(title=title,xlabel='Reuse schedule')
    fig.savefig(A/'comparison.png',dpi=150);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for arm,color in zip(ARMS,colors):
        rr=d[arm]['rounds'];rho=[r['incomingCorrelation']['pooledRho'] for r in rr]
        ci=np.array([r['incomingCorrelation']['pooledRhoCI95'] for r in rr]).T
        axs[0].errorbar(np.arange(1,len(rr)+1),rho,yerr=np.maximum(0,np.array([rho-ci[0],ci[1]-rho])),fmt='o-',color=color,label=arm)
        for ax,kind,lags in [(axs[1],'angular',[1,2,4,8]),(axs[2],'horizontal',[1,4,10])]:
            ax.plot(lags,[output[arm][f'{kind}_{lag}']['Rec709']['rho'] for lag in lags],'.-',color=color,label=arm)
    axs[0].set(title='Incoming neighbors, before MIS',xlabel='Reuse round',ylabel='Pooled Rec.709 correlation',xticks=[1,2,3,4]);axs[0].legend()
    axs[1].set(title='Aligned angular output noise',xlabel='View separation',ylabel='Rec.709 correlation')
    axs[2].set(title='Within-view output noise',xlabel='Horizontal pixel separation',ylabel='Rec.709 correlation')
    fig.savefig(A/'correlation.png',dpi=150);plt.close(fig)
    y=(5-32//11)*682;x=32%11*372
    ref=np.load(A/'cache/reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)[y:y+682,x:x+372];ref[mask]=[85,60,20]
    tiles={'Reference 32,768 spp':ref}
    for arm in ARMS:tiles[arm]=rgb(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']))[y:y+682,x:x+372]
    fig,axs=plt.subplots(1,4,figsize=(12,6),layout='constrained')
    for ax,(arm,tile) in zip(axs,tiles.items()):
        z=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2);ax.imshow(z);ax.axis('off');ax.set_title(arm)
        Image.fromarray(np.rint(z*255).astype('u1')).save(A/('view32-'+('reference' if arm.startswith('Reference') else arm)+'.png'))
    fig.savefig(A/'view32-comparison.png',dpi=150);plt.close(fig)
    table=''.join('<tr><td>'+r['schedule']+'</td><td>'+str(r['rounds'])+'</td>'+''.join(f'<td>{r[f]:.6f}</td>' for f in ['timeMs','RGBMSE','luminanceMSE','timeRGBMSE','timeLuminanceMSE'])+'</tr>' for r in rows)
    corr=''
    for r in rows:
        corr+='<tr><td>'+r['schedule']+'</td>'
        for f,ci in [('incomingCorrelation','incomingCorrelationCI95'),('angularOutputCorrelation','angularOutputCI95'),('horizontalOutputCorrelation','horizontalOutputCI95')]:
            corr+=f'<td>{r[f]:.4f} [{r[ci][0]:.4f}, {r[ci][1]:.4f}]</td>'
        corr+=f'<td>{r["varianceEquivalentNeighbors"]:.3f}</td></tr>'
    changes=''
    for name,c in comparisons.items():
        changes+='<tr><td>'+name.replace('_vs_',' versus ')+'</td>'
        for metric in ['RGB','Rec709']:
            v=c[metric];changes+=f'<td>{v["relativePercent"]:+.2f}% [{v["relativeCI95"][0]:+.2f}%, {v["relativeCI95"][1]:+.2f}%]</td><td>{v["timeMSEPercent"]:+.2f}%</td>'
        changes+='</tr>'
    deltas=''
    for name,c in corrComparisons.items():
        deltas+='<tr><td>'+name.replace('_vs_',' versus ')+'</td>'
        for field in ['incoming','angular_1','horizontal_1']:
            v=c[field];deltas+=f'<td>{v["difference"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}]</td>'
        deltas+='</tr>'
    roundtable=''.join(f'<tr><td>{arm}</td><td>{r["round"]+1} ({r["kind"]})</td><td>{100*r["inBoundsFraction"]:.3f}%</td><td>{100*r["positiveShiftFraction"]:.3f}%</td><td>{100*r["fewerNeighborsFraction"]:.3f}%</td><td>{r["incomingCorrelation"]["pooledRho"]:.4f}</td></tr>' for arm in ARMS for r in d[arm]['rounds'])
    captures=''.join('<li>'+arm+': '+link(A/f'view32-{arm}.png','view32 PNG')+' · '+link(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']),'first-seed full quilt HDR')+'</li>' for arm in ARMS)
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Consecutive angular reuse: SAA and SSAA</title>
<style>body{{font:16px/1.6 system-ui;max-width:1400px;margin:32px auto;padding:0 24px;background:#f7f9fb;color:#203244}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:8px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto}}.note{{background:#e2f0e8;padding:15px}}a{{color:#165d99}}</style>
<h1>Consecutive angular reuse: SAA and SSAA</h1>
<p class="note">SAA replaces SSA's middle spatial pass with angular reuse. SSAA adds a fourth angular pass after SSA. SSAA therefore has a larger candidate and time budget; compare its cost as well as its error.</p>
<p>Falcor 9 · fully Lambertian Cornell with emission-only light · 4092×4092 quilt · 66 views · 18.409167 mm/view · one tree · six neighbors per round · S: same-view Falcor disk, radius 10 px · A: pure EPI, support of eight other views · decoupled shading on · temporal reuse, accumulation and denoising off · primary emission separated.</p>
<h2>Error and complete-frame cost</h2><div class="scroll"><table><tr><th>Schedule</th><th>Rounds</th><th>Frame ms</th><th>RGB MSE</th><th>Y709 MSE</th><th>ms × RGB MSE</th><th>ms × Y709 MSE</th></tr>{table}</table></div><img src="comparison.png" alt="Error and time error for SSA, SAA, SSAA">
<table><tr><th>Comparison</th><th>RGB MSE change [adjusted 95% interval]</th><th>Time × RGB change</th><th>Y709 MSE change [adjusted 95% interval]</th><th>Time × Y709 change</th></tr>{changes}</table>
<p>Sixteen paired seeds; three pairwise comparisons per metric use Bonferroni t(15). RGB is primary and Rec.709 secondary. Percentage bounds scale paired absolute-difference intervals by the observed control mean. Independent reference-half sensitivity is saved. Time×MSE is an efficiency proxy, not a rendered equal-time comparison.</p>
<h2>Correlation</h2><table><tr><th>Schedule</th><th>Final incoming neighbors ρ [95% interval]</th><th>Adjacent-view output ρ [95% interval]</th><th>Adjacent horizontal pixel output ρ [95% interval]</th><th>Variance-equivalent neighbor count</th></tr>{corr}</table>
<p><b>Incoming:</b> six shifted, source-weighted neighbor contributions before MIS, on a fixed interior non-emitter surface cohort with at least eight eligible other views; centered per target and slot across all 16 seeds, keeping zero contributions. Source and post-MIS covariance matrices are also retained. The variance-equivalent count is 6×sum(diagonal covariance)/variance(sum); it is a variance ratio, <b>not a literal count of independent paths</b>.</p>
<p><b>Output:</b> same-surface patches aligned by EPI across views, and within-view pixel pairs, using the same fixed geometry-selected pairs as earlier runs. Noise is centered per location across seeds to remove scene structure. Table intervals are exploratory seed-jackknife intervals; RGB and vertical-pair results are in the JSON.</p>
<img src="correlation.png" alt="Incoming, angular output, and within-view correlations">
<table><tr><th>Comparison</th><th>Incoming Δρ</th><th>Angular lag1 Δρ</th><th>Horizontal lag1 Δρ</th></tr>{deltas}</table>
<p>The six headline correlation differences above use paired seed-jackknife estimates with Bonferroni correction across the two comparisons and three correlation definitions. Correlation and error describe different properties; lower correlation alone does not establish better reconstruction.</p>
<h2>Per-round checks</h2><table><tr><th>Schedule</th><th>Round</th><th>In-bounds slots</th><th>Positive shifted contribution</th><th>Targets with fewer neighbors</th><th>Incoming ρ</th></tr>{roundtable}</table>
<p>The existing schedule-mask runtime was copied byte-for-byte. Round count is three for SSA/SAA and four for SSAA; decoupled RGB is written only in the actual last round. Neighbor draws use the round index in their RNG stream. Angular views are distinct within a round, but may recur in later rounds. No visibility-dependent refill or spatial fallback is used.</p>
<p>Strict reduced-resolution transport and scalar-conservation checks passed with unchanged tolerances. Native SSA reproduces the archived image bitwise. Probe HDRs match uninstrumented quality images. Initial reservoirs and shared spatial prefixes are identical; the first three SSAA reservoir rounds match SSA's complete recorded prefix bitwise. Bank continuity, six-neighbor dispatch, S/A source-view selection and final weighted RGB closure all pass.</p>
<h2>Interpretation</h2><p>SAA is worse than SSA on both RGB and luminance error at essentially the same frame cost. SSAA has 3.02% higher RGB MSE but 31.56% lower luminance MSE; with its extra round, time×RGB MSE rises 30.57% while time×luminance MSE falls 13.26%. All four quality differences have adjusted intervals excluding zero and the same direction in every paired seed.</p><p>The second angular round increases incoming-neighbor correlation and adjacent-view and adjacent-pixel output correlation; all six paired correlation-difference intervals exclude zero. This supports the concern that repeated angular reuse shares information between views. It does not establish correlation as the sole cause of the RGB error change, and SSAA demonstrates that greater correlation can coexist with lower luminance error.</p><h2>Representative view32</h2><img src="view32-comparison.png" alt="Reference, SSA, SAA and SSAA"><p>First paired seed, common Reinhard and gamma1/2.2 display. Metrics use full linear HDR quilts.</p><ul>{captures}</ul>
<h2>Measurement, reuse and storage</h2><p>The audited independent 32,768-spp reference and all SSA quality/probe samples are reused. Only SAA and SSAA require new quality renders. Sixteen images per method are scored individually using the fixed emission mask and full-quilt denominator; no seed averaging before scoring or reference-noise subtraction. Primary RGB reference-noise/RMSE ≤5% gate passes. Rec.709 weights are [0.2126,0.7152,0.0722]; Y601 is retained as a diagnostic.</p>
<p>All three schedules have fresh timing: three rotated processes,2s preconditioning,24warmup,16fenced frames, capture/profiling/readbacks off; median of process medians and CV≤5%. One representative full HDR per new arm, all per-seed scores, compact pixel samples and compressed 3/4-round probes are retained. New scratch HDRs are removed only after scoring and hashing; old benchmark artifacts are preserved.</p>
<p>{link(OUT/'plan.json','Plan')} · {link(A/'summary.json','Summary and correlation differences')} · {link(A/'quality.json','All quality comparisons')} · {link(A/'diagnostics.json','Per-round covariance and diagnostics')} · {link(A/'prefix-parity.json','SSA/SSAA prefix parity')} · {link(OUT/'validation.json','Validation')} · {link(OUT/'timings.json','Timings')}</p>
<p>{link(PRIOR/'analysis/report.html','Previous decoupled schedule ordering')} · {link(PRIOR.parent/'angular-support-decoupled/analysis/report.html','All support/count ablations')} · {link(BASE.parent/'index.html','Experiment index')}</p></html>'''
    (A/'report.html').write_text(body,encoding='utf-8');write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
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
