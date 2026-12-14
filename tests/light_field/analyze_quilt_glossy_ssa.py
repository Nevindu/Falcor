"""Provisional glossy SSA comparison, independent reference and paired metrics."""
import argparse,html,os,shutil
from pathlib import Path
import numpy as np
from benchmark_quilt_glossy_ssa import OUT,A,PRIOR,LAMBERT,SEEDS
import analyze_quilt_count_decoupled as core
from analyze_quilt_schedules import paired
from single_view_equal_time import read,write,sha,rgb

core.OUT=OUT;core.A=A;core.CACHE=A/'cache'
core.ARMS={'SSA':(0,6),**{f'PT-{i}':(0,0) for i in range(1,129)}}
core.paired=lambda a,b,contrasts=6:paired(a,b,6)

class PTScorer(core.Scorer):
    def score(self,message):
        message=dict(message);message['allowDelete']=False # Keep raw data until reference and timing are final.
        return super().score(message)
    def validate_emission(self,emission,message):
        arm=message['arm'];spp=int(arm[3:]) if arm.startswith('PT-') else 1
        # Same analytic FP32 summation bound used by the earlier matched-PT analysis.
        bound=((spp+3)*2.**-24/(1-(spp+3)*2.**-24))*np.array([85.,60.,20.])
        lo=emission.min(0);hi=emission.max(0)
        assert np.array_equal(lo,hi) and np.all(abs(lo-[85,60,20])<=bound)
        folder=A/'emission-audit'/arm
        for p in folder.glob('*.json'):
            assert np.array_equal(lo,read(p)['observedRGB'])
        write(folder/f'{message["seed"]}.json',dict(observedRGB=lo.tolist(),nominalRGB=[85,60,20],
            analyticFP32Bound=bound.tolist(),spp=spp,spatiallyConstant=True,excludedFromMetrics=True))

core.Scorer=PTScorer

def reference(level):
    halves=[];inputs=[]
    original=read(OUT/'manifest.json')['originalReference']
    for folders in level['halves']:
        acc=np.zeros((4092,4092,3),'f8');total=0
        for folder in map(Path,folders):
            meta=read(folder/'reference.json');p=folder/meta['image'];digest=sha(p)
            if str(p)==original['path']:assert digest==original['sha256']
            assert sha(Path(read(folder/'settings.json')['scene']))==sha(OUT/'cornell_box.pyscene')
            acc+=rgb(p).astype('f8')*meta['spp'];total+=meta['spp']
            inputs.append(dict(path=str(p),sha256=digest,spp=meta['spp']))
        assert 2*total==level['spp'];halves.append(acc/total)
    return (halves[0]+halves[1])/2,(halves[0]-halves[1])/2,inputs

core.reference=reference

def rescore():
    core.prepare();scorer=core.Scorer()
    for p in (A/'captures').glob('*/*.json'):
        r=read(p);src=Path(r['source']['path']);assert src.exists()
        assert sha(src)==r['source']['sha256']
        scorer.score(dict(arm=r['arm'],seed=r['seed'],image=str(src),retain=r['retained'],allowDelete=False))

def pilot_gate(n):
    arms=['SSA',f'PT-{n}',f'PT-{n+1}'];values={}
    for arm in arms:
        r=read(A/f'captures/{arm}/{SEEDS[0]}.json');assert r['referenceFingerprint']==sha(OUT/'reference-level.json')
        m=r['metrics']['RGB'];values[arm]=float(np.sqrt(m['noise']/m['mse']))
    write(A/'pilot-gate.json',dict(fractions=values,threshold=.045,passed=max(values.values())<=.045,referenceSPP=read(OUT/'reference-level.json')['spp']))
    print('PILOT_REFERENCE_GATE',values,flush=True)

def link(p,label):return '<a href="'+html.escape(Path(os.path.relpath(p,A)).as_posix())+'">'+html.escape(label)+'</a>'

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    core.prepare();matching=read(OUT/'matching.json');n=matching['spp'];arms=['SSA',f'PT-{n}',f'PT-{n+1}']
    core.ARMS={a:(0,6 if a=='SSA' else 0) for a in arms};core.quality_summary();q=read(A/'quality.json')
    rows=[]
    for arm,key in zip(arms,['SSA','pt','next']):
        m=q['arms'][arm]['metrics'];t=matching['timing'][key]['medianMs']
        rows.append(dict(arm=arm,label='SSA, decoupled' if arm=='SSA' else f'PT {arm[3:]} spp',
            role='ReSTIR budget' if key=='SSA' else 'Matched PT' if key=='pt' else 'Above-budget sensitivity',
            timeMs=t,RGBMSE=m['RGB']['MSE'],luminanceMSE=m['Rec709']['MSE'],RGBRMSE=m['RGB']['RMSE'],
            luminanceRMSE=m['Rec709']['RMSE'],timeRGBMSE=t*m['RGB']['MSE'],timeLuminanceMSE=t*m['Rec709']['MSE']))
    comparisons={}
    for arm in arms[1:]:
        comparisons['SSA_vs_'+arm]={}
        for metric in ['RGB','Rec709']:
            a=q['arms']['SSA']['metrics'][metric];b=q['arms'][arm]['metrics'][metric];r=paired(a['perSeedMSE'],b['perSeedMSE'],6)
            r['referenceHalves']=[paired(a[h],b[h],6) for h in ['halfA','halfB']]
            r['referenceHalvesAgree']=all(np.sign(x['difference'])==np.sign(r['difference']) for x in r['referenceHalves'])
            target=next(x for x in rows if x['arm']==arm);field='timeRGBMSE' if metric=='RGB' else 'timeLuminanceMSE'
            r['timeMSEPercent']=100*(rows[0][field]/target[field]-1)
            comparisons['SSA_vs_'+arm][metric]=r
    attempts={k:read(OUT/f'{k}-attempts.json') for k in ['pre','post']}
    summary=dict(rows=rows,comparisons=comparisons,matching=matching,timingAttempts=attempts,referenceSPP=read(OUT/'reference-level.json')['spp'],seeds=SEEDS,validation=read(OUT/'validation.json'),status='provisional-current-implementation')
    write(A/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,field,title in zip(axs,['RGBMSE','luminanceMSE','timeRGBMSE'],['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE']):
        ax.bar(arms,[r[field] for r in rows],color=['#215b43','#377ea2','#a6b9c6']);ax.set(title=title,xlabel='Method')
    fig.savefig(A/'comparison.png',dpi=150);plt.close(fig)
    y=(5-32//11)*682;x=32%11*372;ref=np.load(A/'cache/reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(core.BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)[y:y+682,x:x+372];ref[mask]=[85,60,20]
    tiles={f"Reference {read(OUT/'reference-level.json')['spp']} spp":ref}
    for arm in arms:tiles[arm]=rgb(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']))[y:y+682,x:x+372]
    fig,axs=plt.subplots(1,4,figsize=(12,6),layout='constrained')
    for ax,(arm,tile) in zip(axs,tiles.items()):
        z=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2);ax.imshow(z);ax.axis('off');ax.set_title(arm)
        Image.fromarray(np.rint(z*255).astype('u1')).save(A/f'view32-{arm}.png')
    fig.savefig(A/'view32-comparison.png',dpi=150);plt.close(fig)
    table=''.join('<tr><td>'+r['label']+'</td><td>'+r['role']+'</td>'+''.join(f'<td>{r[f]:.6f}</td>' for f in ['timeMs','RGBMSE','luminanceMSE','timeRGBMSE','timeLuminanceMSE'])+'</tr>' for r in rows)
    diff=''
    for name,c in comparisons.items():
        diff+='<tr><td>'+name.replace('_vs_',' versus ')+'</td>'
        for metric in ['RGB','Rec709']:
            v=c[metric];diff+=f'<td>{v["relativePercent"]:+.2f}% [{v["relativeCI95"][0]:+.2f}%, {v["relativeCI95"][1]:+.2f}%]</td><td>{v["timeMSEPercent"]:+.2f}%</td>'
        diff+='</tr>'
    primary=comparisons['SSA_vs_'+arms[1]]
    lead=f'Glossy SSA-8 has {primary["RGB"]["relativePercent"]:+.2f}% RGB MSE and {primary["Rec709"]["relativePercent"]:+.2f}% luminance MSE relative to matched PT at {n} spp. Negative changes favor SSA.'
    links=''.join('<li>'+arm+': '+link(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']),'first-seed full quilt HDR')+' · '+link(A/f'view32-{arm}.png','view32 PNG')+'</li>' for arm in arms)
    floor=''.join(f'<tr><td>{arm}</td><td>{100*q["arms"][arm]["metrics"]["RGB"]["referenceNoiseRMSEFraction"]:.2f}%</td><td>{100*q["arms"][arm]["metrics"]["Rec709"]["referenceNoiseRMSEFraction"]:.2f}%</td></tr>' for arm in arms)
    attempttable=''.join(f'<tr><td>{phase} {i+1}</td><td>{v["timing"]["SSA"]["medianMs"]:.3f}</td><td>{v["spp"]}</td><td>{v["timing"]["pt"]["medianMs"]:.3f}</td><td>{v["spp"]+1}</td><td>{v["timing"]["next"]["medianMs"]:.3f}</td></tr>' for phase,values in attempts.items() for i,v in enumerate(values))
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Glossy SSA-8 versus matched-time PT</title>
<style>body{{font:16px/1.6 system-ui;max-width:1400px;margin:32px auto;padding:0 24px;color:#203244;background:#f7f9fb}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:9px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.note{{background:#e2f0e8;padding:16px}}a{{color:#165d99}}.scroll{{overflow:auto}}</style>
<h1>Glossy SSA-8 versus matched-time PT — provisional</h1><p style="background:#fff0ce;padding:16px"><b>Transport validation failed.</b> Strict identity and inverse checks fail on glossy materials; initial identity failures also reproduce with reuse disabled. These results measure the current implementation, but cannot establish estimator correctness or unbiased algorithmic superiority. No transport tolerance was relaxed or shader changed to hide these failures. Full diagnostics are linked below.</p><p class="note">{lead}</p>
<p>Falcor9 · glossy Cornell, emission-only light; roughness0.20, metallic0, IOR1.5 · 4092×4092 quilt ·66 views ·18.409167mm/view · one initial tree · three rounds S→S→A · six neighbors per round · S: same-view Falcor disk radius10px; A: pure EPI, eight-other-view support · decoupled shading on · temporal reuse, accumulation and denoising off · primary emission excluded from errors.</p>
<h2>Quality and complete-frame time</h2><div class="scroll"><table><tr><th>Method</th><th>Role</th><th>Frame ms</th><th>RGB MSE</th><th>Y709 MSE</th><th>ms × RGB MSE</th><th>ms × Y709 MSE</th></tr>{table}</table></div><img src="comparison.png" alt="Quality and time-error comparison">
<table><tr><th>Comparison</th><th>RGB MSE change [adjusted95% interval]</th><th>Time×RGB change</th><th>Y709 MSE change [adjusted95% interval]</th><th>Time×Y709 change</th></tr>{diff}</table>
<p>Sixteen paired quality seeds. RGB is the primary metric and Rec.709 luminance is secondary. The three pairwise comparisons in both metrics form a joint Bonferroni family of six with t(15) intervals. Percentage bounds scale paired absolute-difference intervals by the observed control mean; they are not ratio confidence intervals. The upper PT bracket is a sensitivity control. Independent reference-half comparisons and all per-seed errors are retained.</p>
<h2>What time matched means</h2><p>PT {n}spp is the largest measured integer sample count within SSA's frame budget. PT {n+1}spp exceeds it. Utilization is {matching['utilizationPercent']:.2f}%, leaving {matching['unusedMs']:.3f}ms unused. These are actual rendered estimates at their measured costs, not interpolated errors or exactly identical runtimes. Timing alone selected the bracket before scoring quality and reconfirmed it afterward.</p>
<p>Three rotated processes per method before and after quality:2s preconditioning,24warmup,16fenced complete frames. Startup/compilation, seed assignment, captures, profiling and statistics readbacks are excluded. Headline time is the median of post-quality process medians. All process-median CVs≤5%; SSA pre/post drift is {100*matching['SSAFrameDriftFraction']:.2f}%. The timing search and unsuccessful brackets are retained.</p>
<p>All bracket attempts are retained below. Small integer-SPP boundaries may move with ordinary timing variation; the adjacent PT result is included to show sensitivity.</p><table><tr><th>Timing cycle</th><th>SSA ms</th><th>PT spp</th><th>PT ms</th><th>Next spp</th><th>Next ms</th></tr>{attempttable}</table>
<h2>Reference and validation</h2><p>The glossy reference uses {q['referenceSPP']:,}spp in two independent equal-weight halves. It reuses the original4096-spp preview as one reference batch, then adds disjoint PT seeds. Reference seeds are disjoint from all16 quality seeds. Every glossy SSA and matched PT quality frame is newly rendered; no diffuse-scene quality samples are reused. Only fixed geometry-based emitter/pixel indexing is shared with the diffuse scene.</p><p>The glossy preview's frozen runtime is reused without new renderer or shader edits. Strict reduced-resolution transport failed with unchanged tolerances. The coupled/decoupled scalar-conservation measurements and no-reuse/cache-off controls are retained in validation.json. Native PT64 matches the original glossy smoke image bitwise. Material, camera, device and effective settings are audited.</p>
<table><tr><th>Method</th><th>Reference noise / RGB RMSE</th><th>Reference noise / luminance RMSE</th></tr>{floor}</table><p>The primary reference-noise/RGB RMSE≤5% gate passes. No reference-noise subtraction. Full-quilt linear HDR errors use the fixed primary-emission mask and full-quilt denominator; frames are scored individually, not averaged across seeds first. Rec.709 uses [0.2126,0.7152,0.0722].</p>
<h2>Representative view32</h2><img src="view32-comparison.png" alt="Reference, SSA, matched PT and upper-bracket PT"><p>First paired seed, common Reinhard and gamma1/2.2 display, no denoising.</p><ul>{links}</ul>
<p>All old captures and reports are preserved. New nonrepresentative quality HDRs are removed after the final reference and scoring checks; first-seed HDR per method, reference batches, per-seed metrics, compact samples and logs are retained.</p>
<p>{link(OUT/'plan.json','Plan')} · {link(OUT/'matching.json','Timing bracket')} · {link(A/'summary.json','Summary')} · {link(A/'quality.json','Per-seed errors and intervals')} · {link(OUT/'validation.json','Failed transport checks and controls')} · {link(OUT/'manifest.json','Provenance')}</p>
<p>{link(PRIOR/'analysis/report.html','Original glossy PT preview')} · {link(LAMBERT/'analysis/report.html','Diffuse schedule ordering')} · {link(LAMBERT.parent.parent/'index.html','Experiment index')}</p></html>'''
    (A/'report.html').write_text(body,encoding='utf-8');write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
    print('REPORT_READY',A/'report.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','server','report','rescore']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--pilot-gate',type=int);args=p.parse_args()
    if args.prepare:core.prepare()
    elif args.server:core.server()
    elif args.rescore:rescore()
    elif args.pilot_gate:pilot_gate(args.pilot_gate)
    else:report()
