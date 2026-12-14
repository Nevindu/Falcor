"""Paired RGB/luminance quality and measured-time report for SSA-8 decoupling."""
import argparse
from pathlib import Path
import os
import html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from benchmark_quilt_ssa8_decoupled_pt import OUT, OLD, BASE, QUAL, SEEDS
from analyze_quilt_ssa8_matched_pt import reference
from analyze_quilt_schedules import paired
from single_view_equal_time import read, write, rgb, sha

A=OUT/'analysis'
LUMA={'Rec709':np.array([.2126,.7152,.0722]),'reservoirTarget':np.array([.299,.587,.114])}


def sums(error,noise):
    total={k:np.zeros(3,dtype='f8') for k in ['RGB',*LUMA]}
    for start in range(0,4092,64):
        e=error[start:start+64];n=noise[start:start+64]
        total['RGB'] += [np.sum(e*e),np.sum(n*n),np.sum(e*n)]
        for name,w in LUMA.items():
            es=np.einsum('...c,c->...',e,w);ns=np.einsum('...c,c->...',n,w)
            total[name] += [np.sum(es*es),np.sum(ns*ns),np.sum(es*ns)]
    return {k:dict(zip(['mse','noise','cross'],(v/(4092**2*(3 if k=='RGB' else 1))).tolist())) for k,v in total.items()}


def score():
    A.mkdir(exist_ok=True)
    match=read(OUT/'matching.json');level=read(OUT/'reference-level.json');sources=read(OUT/'quality-sources.json')
    fingerprint=dict(matching=sha(OUT/'matching.json'),reference=sha(OUT/'reference-level.json'),sources=sha(OUT/'quality-sources.json'))
    if (A/'scores.json').exists() and read(A/'scores.json')['fingerprint']==fingerprint:return
    print('Reconstructing reference',level['spp'],'spp',flush=True)
    ref,noise,inputs=reference(level)
    expected={r['path']:r['sha256'] for r in read(OLD/'analysis/scores.json')['referenceInputs']}
    for r in inputs:
        if r['path'] in expected:assert r['sha256']==expected[r['path']]
    emitter=np.load(BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(-1)
    assert np.max(abs(ref.reshape(-1,3)[emitter]-[85,60,20]))<1e-5
    view=32;x=view%11*372;y=(5-view//11)*682
    tiles={'reference':ref[y:y+682,x:x+372].copy()}
    ref.reshape(-1,3)[emitter]=0.;noise.reshape(-1,3)[emitter]=0.
    results={};scalar_checks=[]
    old=read(OLD/'analysis/scores.json')
    for arm,key in match['qualityKeys'].items():
        rows=sources[key];assert [r['seed'] for r in rows]==SEEDS
        spp=match['spp'] if arm=='pt' else match['nextSpp'] if arm=='next' else 1
        light_bound=((spp+3)*2.**-24/(1-(spp+3)*2.**-24))*np.array([85.,60.,20.])
        metrics={k:[] for k in ['RGB',*LUMA]};perview=[];light_audit=[]
        for i,row in enumerate(rows):
            p=Path(row['path']);assert sha(p)==row['sha256']
            image=rgb(p,[4092,4092]).astype('f8')
            values=image.reshape(-1,3)[emitter];lo=values.min(0);hi=values.max(0)
            assert np.array_equal(lo,hi) and np.all(abs(lo-[85,60,20])<=light_bound)
            if light_audit:assert np.array_equal(lo,light_audit[0])
            light_audit.append(lo.tolist())
            if i==0:tiles[arm]=image[y:y+682,x:x+372].copy()
            if arm=='decoupled':
                coupled=rgb(Path(sources['coupled'][i]['path']))
                largest=0.
                for start in range(0,4092,64):
                    on=np.einsum('...c,c->...',image[start:start+64],LUMA['reservoirTarget'])
                    off=np.einsum('...c,c->...',coupled[start:start+64],LUMA['reservoirTarget'])
                    assert np.allclose(on,off,rtol=5e-5,atol=2e-5), (i,'Reservoir target changed')
                    largest=max(largest,float(abs(on-off).max()))
                scalar_checks.append(dict(seed=row['seed'],maxAbsoluteDifference=largest))
                del coupled
            image.reshape(-1,3)[emitter]=0.
            image-=ref
            measured=sums(image,noise)
            perview.append([float(np.mean(image[(5-v//11)*682:(6-v//11)*682,v%11*372:(v%11+1)*372]**2)) for v in range(66)])
            if level['spp']==16384 and (arm=='coupled' or key in ['PT-26','PT-27']):
                original=old['arms']['reuse' if arm=='coupled' else 'pt' if key=='PT-26' else 'next']['regions']['full']['perSeedMSE'][i]
                assert abs(measured['RGB']['mse']-original)<1e-12,(arm,i,'Archived metric mismatch')
            for name,m in measured.items():
                metrics[name].append(dict(seed=row['seed'],MSE=m['mse'],halfA=m['mse']+m['noise']-2*m['cross'],
                    halfB=m['mse']+m['noise']+2*m['cross']))
            print(f'Scored {arm} {i+1}/16: RGB MSE {measured["RGB"]["mse"]:.8f}',flush=True)
            del image,values
        summary={}
        for name,records in metrics.items():
            mse=float(np.mean([r['MSE'] for r in records]));floor=measured[name]['noise']
            summary[name]=dict(MSE=mse,RMSE=float(np.sqrt(mse)),perSeed=records,
                referenceNoiseMSE=floor,referenceNoiseRMSEFraction=float(np.sqrt(floor/mse)),
                timeMsTimesMSE=match['timing'][arm]['medianMs']*mse)
        results[arm]=dict(spp=spp,metrics=summary,inputs=rows,perViewRGBMSE=perview,
            primaryEmissionAudit=dict(expected=[85,60,20],measuredPerSeed=light_audit,bound=light_bound.tolist()),
            timing=match['timing'][arm])
        write(A/'partial-scores.json',results)
    comparisons={}
    for control in ['pt','coupled','next']:
        comparisons[control]={}
        for name in ['RGB',*LUMA]:
            a=results['decoupled']['metrics'][name];b=results[control]['metrics'][name]
            family=4 if control in ['pt','coupled'] and name in ['RGB','Rec709'] else 1
            p=paired([r['MSE'] for r in a['perSeed']],[r['MSE'] for r in b['perSeed']],family)
            p['referenceHalves']=[paired([r[h] for r in a['perSeed']],[r[h] for r in b['perSeed']],family) for h in ['halfA','halfB']]
            sign=lambda r:-1 if r['ci95'][1]<0 else 1 if r['ci95'][0]>0 else 0
            p['halfConclusionStable']=all(sign(v)==sign(p) for v in p['referenceHalves'])
            p['timeMSEPercent']=100*(a['timeMsTimesMSE']/b['timeMsTimesMSE']-1)
            comparisons[control][name]=p
    gate={arm:r['metrics']['RGB']['referenceNoiseRMSEFraction'] for arm,r in results.items()}
    output=dict(referenceSPP=level['spp'],referenceInputs=inputs,referenceNoisePassed=all(v<=.05 for v in gate.values()),
        RGBReferenceNoiseRMSEFraction=gate,arms=results,comparisons=comparisons,fingerprint=fingerprint,
        reservoirTargetConservation=scalar_checks,
        primaryEmissionMask=dict(path=str(BASE/'analysis/primary-emitter-mask.npz'),sha256=sha(BASE/'analysis/primary-emitter-mask.npz')),
        estimator='Mean of individual-seed full-quilt MSEs after fixed-mask primary-emission removal; no averaging across seeds before scoring. Full pixel denominator retained.',
        intervals='Four RGB/Rec709 decoupled-vs-PT/coupled contrasts form one Bonferroni paired t(15) family. Upper PT and Y601 are exploratory.',
        covarianceNote='Paired seeds are the statistical replicates; pixels are not independent trials.')
    write(A/f'scores-reference-{level["spp"]}.json',output);write(A/'scores.json',output)
    np.savez_compressed(A/'view32-hdr.npz',**tiles)
    print('RGB reference-noise fractions',gate,flush=True)


def report():
    q=read(A/'scores.json');m=read(OUT/'matching.json');v=read(OUT/'validation.json')
    assert q['referenceNoisePassed'] and v['passed']
    labels={'decoupled':'SSA-8 · decoupled','coupled':'SSA-8 · coupled','pt':f'PT {m["spp"]} spp','next':f'PT {m["nextSpp"]} spp (upper bracket)'}
    rows=[]
    for key in ['decoupled','coupled','pt','next']:
        a=q['arms'][key]
        rows.append(dict(arm=key,label=labels[key],timeMs=a['timing']['medianMs'],
            RGBMSE=a['metrics']['RGB']['MSE'],RGBRMSE=a['metrics']['RGB']['RMSE'],
            luminanceMSE=a['metrics']['Rec709']['MSE'],luminanceRMSE=a['metrics']['Rec709']['RMSE']))
    write(A/'summary.json',dict(rows=rows,comparisons=q['comparisons'],matching=m,referenceSPP=q['referenceSPP']))
    tiles=np.load(A/'view32-hdr.npz')
    order=['reference','coupled','decoupled','pt','next']
    fig,axes=plt.subplots(1,5,figsize=(14,5.8),layout='constrained')
    for ax,key in zip(axes,order):
        tile=tiles[key];display=(np.maximum(tile,0)/(1+np.maximum(tile,0)))**(1/2.2)
        ax.imshow(display);ax.set_title(f'Reference {q["referenceSPP"]:,} spp' if key=='reference' else labels[key],fontsize=10);ax.axis('off')
        Image.fromarray(np.rint(255*display).astype('u1')).save(A/f'view32-{key}.png')
    fig.savefig(A/'view32-comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout='constrained')
    names=[r['label'].replace(' · ','\n').replace(' (upper bracket)','\nupper') for r in rows]
    for ax,field,title in zip(axes,['timeMs','RGBMSE','luminanceMSE'],['Complete-frame time (ms)','Linear RGB MSE','Rec.709 luminance MSE']):
        ax.bar(range(4),[r[field] for r in rows],color=['#287a5b','#8a939c','#3b69ad','#9eafd0'])
        ax.set(xticks=range(4),xticklabels=names,title=title);ax.tick_params(axis='x',labelsize=8)
    fig.savefig(A/'metrics.png',dpi=160);plt.close(fig)
    def link(p,label):return f'<a href="{html.escape(Path(os.path.relpath(p,A)).as_posix())}">{html.escape(label)}</a>'
    table=''.join(f'<tr><td>{html.escape(r["label"])}</td><td>{r["timeMs"]:.3f}</td><td>{r["RGBMSE"]:.8f}</td><td>{r["RGBRMSE"]:.6f}</td><td>{r["luminanceMSE"]:.8f}</td><td>{r["luminanceRMSE"]:.6f}</td></tr>' for r in rows)
    comparisons=''
    for control in ['pt','coupled']:
        for metric,label in [('RGB','RGB'),('Rec709','Rec.709 luminance')]:
            c=q['comparisons'][control][metric]
            comparisons+=f'<tr><td>{html.escape(labels[control])}</td><td>{label}</td><td>{c["relativePercent"]:+.2f}%</td><td>[{c["relativeCI95"][0]:+.2f}%, {c["relativeCI95"][1]:+.2f}%]</td><td>{c["seedsLower"]}/16</td><td>{c["halfConclusionStable"]}</td><td>{c["timeMSEPercent"]:+.2f}%</td></tr>'
    floors=''.join(f'<tr><td>{html.escape(labels[k])}</td><td>{100*a["metrics"]["RGB"]["referenceNoiseRMSEFraction"]:.2f}%</td><td>{100*a["metrics"]["Rec709"]["referenceNoiseRMSEFraction"]:.2f}%</td></tr>' for k,a in q['arms'].items())
    rgbchange=q['comparisons']['pt']['RGB']['relativePercent'];lumchange=q['comparisons']['pt']['Rec709']['relativePercent']
    paragraph=f'Decoupled SSA-8 versus matched PT: RGB MSE {rgbchange:+.2f}%; Rec.709 luminance MSE {lumchange:+.2f}%.'
    newref='The existing 16,384-spp reference was reused without rendering additional reference batches.' if q['referenceSPP']==16384 else 'The existing 16,384-spp reference was retained and extended to 32,768 spp because the original RGB noise gate required refinement.'
    capturelinks=''.join('<li>'+html.escape(labels[k])+': '+link(Path(a['inputs'][0]['path']),'first-seed full-quilt HDR')+' · '+link(A/f'view32-{k}.png','view 32 PNG')+'</li>' for k,a in q['arms'].items())
    body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SSA-8 decoupled — one-tree matched PT</title>
<style>body{{font:16px/1.6 system-ui;color:#203044;max-width:1250px;margin:32px auto;padding:0 24px;background:#f7f9fb}}h1{{line-height:1.2}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}}td,th{{text-align:right;border-bottom:1px solid #d5dce4;padding:9px}}td:first-child,th:first-child{{text-align:left}}th{{background:#e7edf3}}img{{max-width:100%;height:auto}}.scroll{{overflow:auto}}.note{{padding:14px 18px;background:#e6f2eb}}a{{color:#145da8}}</style>
<h1>SSA-8 with decoupled shading versus matched-time PT</h1><p class="note"><b>{paragraph}</b> Negative changes favor SSA.</p>
<p>Falcor 9 · fully Lambertian Cornell with emission-only light · 4092×4092 quilt, 66 views · 18.409167 mm/view · one initial tree · three rounds S→S→A · six neighbors per round · spatial radius 10 · angular support eight other views · Point/Hybrid · temporal reuse off. Sixteen paired quality seeds; primary emission excluded from error.</p>
<h2>Measured result</h2><div class="scroll"><table><tr><th>Method</th><th>Frame ms</th><th>RGB MSE</th><th>RGB RMSE</th><th>Luminance MSE</th><th>Luminance RMSE</th></tr>{table}</table></div><img src="metrics.png" alt="Measured frame time and RGB/luminance error">
<p>PT {m['spp']} spp is the largest measured integer count under the decoupled SSA budget; PT {m['nextSpp']} is the adjacent upper bracket. PT uses {m['utilizationPercent']:.2f}% of the budget ({m['unusedMs']:.3f} ms unused). These are actual rendered images; no interpolation or synthetic fractional-SPP image is used. RGB and luminance measure different quantities and their absolute MSE values should not be compared directly.</p>
<h2>Paired comparisons</h2><div class="scroll"><table><tr><th>SSA-decoupled versus</th><th>Metric</th><th>MSE change</th><th>Adjusted 95% interval</th><th>Seeds improved</th><th>Both reference halves agree</th><th>Time×MSE change</th></tr>{comparisons}</table></div>
<p>Intervals use paired seed differences, t(15), with one Bonferroni family of four RGB/Rec709 comparisons against matched PT and coupled SSA. Percentage intervals scale the absolute difference interval by the observed control mean; they are not ratio confidence intervals. Pixels are not independent replicates. Upper-bracket PT and reservoir-target Y601 are exploratory checks retained in the JSON.</p>
<h2>Images</h2><img src="view32-comparison.png" alt="View 32 reference, coupled SSA, decoupled SSA and matched PT"><p>View 32, seed {SEEDS[0]}, identical Reinhard x/(1+x) and gamma 1/2.2 display mapping; no denoising. Error metrics use linear HDR over the entire quilt, not the displayed crop.</p><ul>{capturelinks}</ul>
<h2>Reuse, validation and reference</h2><p>{newref} Saved coupled SSA and applicable PT26/PT27 captures were hash-verified and reused. Only fifteen new decoupled seeds were required; seed zero is the previously requested qualitative render. Missing PT sample counts, if required by fresh timings, were rendered with the same sixteen seeds.</p>
<p>Fresh native first-seed coupled SSA and PT26/PT27 outputs are bitwise identical to the archives. Reduced-resolution decoupled and coupled SSA transport checks pass with unchanged tolerances. Scene, material, camera, options and runtime hashes are audited. All sixteen on/off images preserve the reservoir Y601 scalar within FP32 rounding (maximum absolute difference {max(r['maxAbsoluteDifference'] for r in q['reservoirTargetConservation']):.3g}). This isolates the changed RGB final-selection behavior; it does not alter the target function.</p>
<table><tr><th>Method</th><th>Reference noise / RGB RMSE</th><th>Reference noise / luminance RMSE</th></tr>{floors}</table><p>The original primary RGB gate, reference noise ≤5% of each method's RMSE, passes. Rec.709 reference-noise fractions are disclosed separately. Headline errors retain reference noise; no noise subtraction is used. Independent reference halves test conclusion stability. The fixed emitter mask and deterministic FP32 emission values are audited and removed before scoring; black and emitter pixels remain in the full-quilt denominator.</p>
<p>Timings use three rotated processes per arm before and after quality, 2 s preconditioning, 24 warmup and 16 fenced complete frames per process. Capture, profiling and statistics readback are disabled during timing. Pre/post decoupled frame-time drift is {100*m['SSAFrameDriftFraction']:.2f}%; all process-median CVs are ≤5%. Integer-SPP boundary adjustments and every attempt are retained.</p>
<p>{link(OUT/'plan.json','Recorded plan')} · {link(OUT/'matching.json','Timing and budget matching')} · {link(A/'scores.json','Per-seed metrics and reference checks')} · {link(OUT/'validation.json','Validation')} · {link(OUT/'manifest.json','Runtime provenance')} · {link(OUT/'quality-sources.json','All capture sources')}</p></html>'''
    (A/'report.html').write_text(body,encoding='utf-8')
    write(A/'report-metadata.json',dict(analyzerSHA256=sha(Path(__file__)),reportSHA256=sha(A/'report.html')))
    print(paragraph,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['score','report'],default='score');args=p.parse_args()
    if args.phase=='score':score()
    else:report()
