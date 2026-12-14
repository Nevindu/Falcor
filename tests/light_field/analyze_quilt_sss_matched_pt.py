"""Shared32k scoring and paired SSS versus measured integer-SPP PT."""
import argparse,html,os,shutil
from pathlib import Path
import numpy as np
from benchmark_quilt_sss_matched_pt import OUT,A,PRIOR,PTPRIOR,SEEDS
import analyze_quilt_count_decoupled as core
from analyze_quilt_schedules import paired
from single_view_equal_time import read,write,sha,rgb

core.OUT=OUT;core.A=A;core.CACHE=A/'cache'
core.ARMS={'SSS':(0,6),**{f'PT-{i}':(0,0) for i in range(1,129)}}
core.paired=lambda a,b,contrasts=6:paired(a,b,6)

class PTScorer(core.Scorer):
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

def reuse(n):
    core.prepare();scorer=core.Scorer();arm=f'PT-{n}';sources=read(PTPRIOR/'quality-sources.json')[arm]
    assert [r['seed'] for r in sources]==SEEDS
    for r in sources:
        assert sha(Path(r['path']))==r['sha256']
        scorer.score(dict(arm=arm,seed=r['seed'],image=r['path'],retain=True,allowDelete=False))
    write(A/f'reused-{arm}.json',dict(source=str(PTPRIOR/'quality-sources.json'),sources=sources,deletedArchivedImages=False))
    print('Rescored archived',arm,'against32k reference',flush=True)

def link(p,label):return '<a href="'+html.escape(Path(os.path.relpath(p,A)).as_posix())+'">'+html.escape(label)+'</a>'

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    core.prepare();matching=read(OUT/'matching.json');n=matching['spp'];arms=['SSS',f'PT-{n}',f'PT-{n+1}']
    for path,h in read(OUT/'manifest.json')['reusedSSSFiles'].items():assert sha(A/path)==h
    core.ARMS={a:(0,6 if a=='SSS' else 0) for a in arms};core.quality_summary();q=read(A/'quality.json')
    rows=[]
    for arm,key in zip(arms,['SSS','pt','next']):
        m=q['arms'][arm]['metrics'];t=matching['timing'][key]['medianMs']
        rows.append(dict(arm=arm,label='SSS, decoupled' if arm=='SSS' else f'PT {arm[3:]} spp',
            role='ReSTIR budget' if key=='SSS' else 'Matched PT' if key=='pt' else 'Above-budget sensitivity',
            timeMs=t,RGBMSE=m['RGB']['MSE'],luminanceMSE=m['Rec709']['MSE'],RGBRMSE=m['RGB']['RMSE'],
            luminanceRMSE=m['Rec709']['RMSE'],timeRGBMSE=t*m['RGB']['MSE'],timeLuminanceMSE=t*m['Rec709']['MSE']))
    comparisons={}
    for arm in arms[1:]:
        comparisons['SSS_vs_'+arm]={}
        for metric in ['RGB','Rec709']:
            a=q['arms']['SSS']['metrics'][metric];b=q['arms'][arm]['metrics'][metric];r=paired(a['perSeedMSE'],b['perSeedMSE'],6)
            r['referenceHalves']=[paired(a[h],b[h],6) for h in ['halfA','halfB']]
            r['referenceHalvesAgree']=all(np.sign(x['difference'])==np.sign(r['difference']) for x in r['referenceHalves'])
            target=next(x for x in rows if x['arm']==arm);field='timeRGBMSE' if metric=='RGB' else 'timeLuminanceMSE'
            r['timeMSEPercent']=100*(rows[0][field]/target[field]-1)
            comparisons['SSS_vs_'+arm][metric]=r
    attempts={k:read(OUT/f'{k}-attempts.json') for k in ['pre','post']}
    summary=dict(rows=rows,comparisons=comparisons,matching=matching,timingAttempts=attempts,referenceSPP=32768,seeds=SEEDS)
    write(A/'summary.json',summary)
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,field,title in zip(axs,['RGBMSE','luminanceMSE','timeRGBMSE'],['Linear RGB MSE','Rec.709 luminance MSE','Frame ms × RGB MSE']):
        ax.bar(arms,[r[field] for r in rows],color=['#215b43','#377ea2','#a6b9c6']);ax.set(title=title,xlabel='Method')
    fig.savefig(A/'comparison.png',dpi=150);plt.close(fig)
    y=(5-32//11)*682;x=32%11*372;ref=np.load(A/'cache/reference.npy',mmap_mode='r')[y:y+682,x:x+372].copy()
    mask=np.load(core.BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)[y:y+682,x:x+372];ref[mask]=[85,60,20]
    tiles={'Reference32k':ref}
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
    primary=comparisons['SSS_vs_'+arms[1]]
    lead=f'SSS has {primary["RGB"]["relativePercent"]:+.2f}% RGB MSE and {primary["Rec709"]["relativePercent"]:+.2f}% luminance MSE relative to matched PT at {n} spp. Negative changes favor SSS.'
    links=''.join('<li>'+arm+': '+link(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']),'first-seed full quilt HDR')+' · '+link(A/f'view32-{arm}.png','view32 PNG')+'</li>' for arm in arms)
    floor=''.join(f'<tr><td>{arm}</td><td>{100*q["arms"][arm]["metrics"]["RGB"]["referenceNoiseRMSEFraction"]:.2f}%</td><td>{100*q["arms"][arm]["metrics"]["Rec709"]["referenceNoiseRMSEFraction"]:.2f}%</td></tr>' for arm in arms)
    attempttable=''.join(f'<tr><td>{phase} {i+1}</td><td>{v["timing"]["SSS"]["medianMs"]:.3f}</td><td>{v["spp"]}</td><td>{v["timing"]["pt"]["medianMs"]:.3f}</td><td>{v["spp"]+1}</td><td>{v["timing"]["next"]["medianMs"]:.3f}</td></tr>' for phase,values in attempts.items() for i,v in enumerate(values))
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SSS versus matched-time PT</title>
<style>body{{font:16px/1.6 system-ui;max-width:1400px;margin:32px auto;padding:0 24px;color:#203244;background:#f7f9fb}}table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}td,th{{padding:9px;border-bottom:1px solid #ccd6de;text-align:right}}td:first-child,th:first-child{{text-align:left}}th{{background:#e5edf3}}img{{max-width:100%;height:auto}}.note{{background:#e2f0e8;padding:16px}}a{{color:#165d99}}.scroll{{overflow:auto}}</style>
<h1>SSS versus matched-time PT</h1><p class="note">{lead}</p>
<p>Falcor9 · fully Lambertian Cornell, emission-only light · 4092×4092 quilt ·66 views ·18.409167mm/view · one initial tree · three spatial rounds S→S→S · six neighbors per round · same-view Falcor disk radius10px · decoupled shading on · temporal reuse, accumulation and denoising off · primary emission excluded from errors.</p>
<h2>Quality and complete-frame time</h2><div class="scroll"><table><tr><th>Method</th><th>Role</th><th>Frame ms</th><th>RGB MSE</th><th>Y709 MSE</th><th>ms × RGB MSE</th><th>ms × Y709 MSE</th></tr>{table}</table></div><img src="comparison.png" alt="Quality and time-error comparison">
<table><tr><th>Comparison</th><th>RGB MSE change [adjusted95% interval]</th><th>Time×RGB change</th><th>Y709 MSE change [adjusted95% interval]</th><th>Time×Y709 change</th></tr>{diff}</table>
<p>Sixteen paired quality seeds. RGB is the primary metric and Rec.709 luminance is secondary. The three pairwise comparisons in both metrics form a joint Bonferroni family of six with t(15) intervals. Percentage bounds scale paired absolute-difference intervals by the observed control mean; they are not ratio confidence intervals. The upper PT bracket is a sensitivity control. Independent reference-half comparisons and all per-seed errors are retained.</p>
<h2>What time matched means</h2><p>PT {n}spp is the largest measured integer sample count within SSS's frame budget. PT {n+1}spp exceeds it. Utilization is {matching['utilizationPercent']:.2f}%, leaving {matching['unusedMs']:.3f}ms unused. These are actual rendered estimates at their measured costs, not interpolated errors or exactly identical runtimes. Timing alone selected the bracket before scoring quality and reconfirmed it afterward.</p>
<p>Three rotated processes per method before and after quality:2s preconditioning,24warmup,16fenced complete frames. Startup/compilation, seed assignment, captures, profiling and statistics readbacks are excluded. Headline time is the median of post-quality process medians. All process-median CVs≤5%; SSS pre/post drift is {100*matching['SSSFrameDriftFraction']:.2f}%. The timing search and unsuccessful brackets are retained.</p>
<p>PT29 sits very close to SSS's budget: the first two calibration cycles put it0.12ms below and0.05ms above SSS, respectively. Its under/over-budget classification is sensitive to ordinary timing variation. The adjacent PT result and all bracket attempts below make that boundary visible; an error advantage should not depend solely on assigning PT29 to one side.</p><table><tr><th>Timing cycle</th><th>SSS ms</th><th>PT spp</th><th>PT ms</th><th>Next spp</th><th>Next ms</th></tr>{attempttable}</table>
<h2>Reference and reuse</h2><p>The existing independent32,768-spp reference and16 SSS score/sample sets are reused. SSS's first seed reproduces bitwise in a fresh render. Available archived PT images are hash-checked and rescored against this same reference; new PT sample counts are rendered only when needed. The frozen runtime has no new renderer or shader modifications. Native PT28 parity, strict reduced SSS transport, effective properties, material, camera and device checks pass. Tolerances are unchanged.</p>
<table><tr><th>Method</th><th>Reference noise / RGB RMSE</th><th>Reference noise / luminance RMSE</th></tr>{floor}</table><p>The primary reference-noise/RGB RMSE≤5% gate passes. No reference-noise subtraction. Full-quilt linear HDR errors use the fixed primary-emission mask and full-quilt denominator; frames are scored individually, not averaged across seeds first. Rec.709 uses [0.2126,0.7152,0.0722].</p>
<h2>Representative view32</h2><img src="view32-comparison.png" alt="Reference, SSS, matched PT and upper-bracket PT"><p>First paired seed, common Reinhard and gamma1/2.2 display, no denoising.</p><ul>{links}</ul>
<p>All old captures and reports are preserved. New nonrepresentative PT HDRs are scored and hashed before removal; first-seed HDR, per-seed metrics, compact pixel samples and logs are retained.</p>
<p>{link(OUT/'plan.json','Plan')} · {link(OUT/'matching.json','Timing bracket')} · {link(A/'summary.json','Summary')} · {link(A/'quality.json','Per-seed errors and intervals')} · {link(OUT/'validation.json','Validation')} · {link(OUT/'manifest.json','Provenance')}</p>
<p>{link(PTPRIOR/'analysis/report.html','Earlier decoupled SSA versus matched PT')} · {link(PRIOR/'analysis/report.html','SSS/ASS/SAS/SSA ordering')} · {link(PRIOR.parent.parent/'index.html','Experiment index')}</p></html>'''
    (A/'report.html').write_text(body,encoding='utf-8');write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
    print('REPORT_READY',A/'report.html',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    for flag in ['prepare','server','report']:g.add_argument('--'+flag,action='store_true')
    g.add_argument('--reuse-pt',type=int);args=p.parse_args()
    if args.prepare:core.prepare()
    elif args.server:core.server()
    elif args.reuse_pt:reuse(args.reuse_pt)
    else:report()
