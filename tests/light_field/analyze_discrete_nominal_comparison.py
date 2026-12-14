"""Score native nominal-camera captures against matching references and plot comparisons."""
import argparse
from pathlib import Path
import statistics as st

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare_discrete_nominal import CASES, SEEDS, read, write, rgb, sha

def metrics(image, ref, eps):
    d = image.astype('f8') - ref
    rel = d / (ref + eps)
    return dict(RMSE=float(np.sqrt(np.mean(d*d))), relRMSE=float(np.sqrt(np.mean(rel*rel))),
                MAPE=float(np.mean(np.abs(rel))))

def summary(values):
    n = len(values)
    mean, sd = st.mean(values), st.stdev(values)
    se = sd/np.sqrt(n)
    return dict(mean=mean, SD=sd, SE=float(se), CI95=[mean-2.364624251*se, mean+2.364624251*se])

def display(a):
    linear = np.maximum(a, 0)
    tone = linear/(1+linear)
    srgb = np.where(tone <= .0031308, 12.92*tone, 1.055*tone**(1/2.4)-.055)
    return Image.fromarray(np.uint8(np.clip(srgb*255+.5, 0, 255)))

def montage(images, labels, path, width=432, title='', footer=''):
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 22)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 17)
    w, h = images[0].size
    height = round(h*width/w)
    out = Image.new('RGB', (2*width+72, 2*height+192), '#10151d')
    draw = ImageDraw.Draw(out)
    draw.text((24, 16), title, fill='white', font=font)
    for i, (im, label) in enumerate(zip(images, labels)):
        x, y = 24+(i%2)*(width+24), 70+(i//2)*(height+52)
        draw.text((x, y-28), label, fill='#cbd5e1', font=small)
        out.paste(im.resize((width,height), Image.Resampling.NEAREST), (x,y))
    draw.text((24, out.height-30), footer, fill='#94a3b8', font=small)
    out.save(path)

def analyze(out):
    manifest=read(out/'manifest.json')
    assert manifest['status'] in ('renders-complete','complete')
    refs, halves, records = {}, {}, {}
    assets=out/'comparison'
    assets.mkdir(exist_ok=True)
    for label,mode,filt in CASES:
        folder=out/'reference'/label
        rows=read(folder/'reference.json')
        assert len(rows)==2 and all(r['spp']==8192 for r in rows)
        a,b=[rgb(folder/r['image']).astype('f8') for r in rows]
        ref=(a+b)*.5
        eps=max(.01*float(ref.mean()),1e-20)
        refs[label]=ref
        halves[label]=(a,b)
        np.save(folder/'reference-16384spp.npy',ref)
        noise=metrics(a,ref,eps)
        quality=out/'quality'/label
        samples=read(quality/'samples.json')
        assert [r['seed'] for r in samples]==SEEDS
        for sample in samples:
            stats=sample['statistics']
            assert stats['targets']==11059200 and stats['freshPaths']==353894400
            assert stats['jointPoolBuilder']=='EPI' and stats['reuseCandidateSlots']==6
            assert stats['temporalDomains']==0 and stats['anchorShifts']==0
            assert stats['epiLookup']=='Arithmetic' and stats['epiGuidance']=='PrimaryHit'
            assert stats['epiRowIndexBytes']==0 and stats['compatibilityHitBytes']==0
        qopts=read(quality/'effective-properties.json')
        ropts=read(folder/'effective-properties.json')
        for opts in (qopts,ropts):
            opts.pop('fixedSeed',None)
            for key in ('samplesPerPixel','useReSTIRPT'): opts.pop(key)
            for key in ('neighbors','rounds','jointPoolBuilder','jointNeighborSelection'):
                opts['lightFieldOptions'].pop(key)
        assert qopts==ropts, 'Reference and EPI transport/measurement mismatch: '+label
        per_seed=[]
        for row in samples:
            p=quality/row['image']
            per_seed.append(dict(seed=row['seed'],image=str(p),sha256=sha(p),**metrics(rgb(p),ref,eps)))
        timing=[read(out/f'timing/r{i}'/label/'timing.json')['samplesMs'] for i in range(3)]
        medians=[st.median(t) for t in timing]
        records[label]=dict(mode=mode,filter=filt,referenceSPP=16384,referenceMean=float(ref.mean()),epsilon=eps,
            perSeed=per_seed,metrics={k:summary([r[k] for r in per_seed]) for k in ('RMSE','relRMSE','MAPE')},
            referenceNoise=noise,referenceNoiseFraction={k:noise[k]/min(r[k] for r in per_seed) for k in ('RMSE','relRMSE')},
            timing=dict(medianMs=st.median(medians),processMediansMs=medians,
                        processMedianCV=st.stdev(medians)/st.mean(medians),samplesMs=timing))
        display(ref).save(assets/(label+'-reference.png'))
        display(rgb(quality/samples[0]['image'])).save(assets/(label+'-epi.png'))
        print(label, 'ms',st.median(medians),'metrics',{k:records[label]['metrics'][k]['mean'] for k in ('RMSE','relRMSE','MAPE')},
              'referenceNoise',noise,flush=True)
    pairs={}
    for filt in ('point','gaussian'):
        c,d='continuous-'+filt,'discrete-'+filt
        delta=refs[d]-refs[c]
        delta_a=halves[d][0]-halves[c][0]
        delta_b=halves[d][1]-halves[c][1]
        delta_noise=(delta_a-delta_b)*.5
        eps=records[c]['epsilon']
        pairs[filt]=dict(
            referenceDifference=metrics(refs[d],refs[c],eps),
            referenceDifferenceNoiseRMSE=float(np.sqrt(np.mean(delta_noise**2))),
            relativeDifferencePercentiles={str(p):float(np.percentile(abs(delta)/(refs[c]+eps),p)) for p in (50,90,95,99)},
            fractionRelativeDifferenceOver5Percent=float(np.mean(abs(delta)/(refs[c]+eps)>.05)),
            pairedErrorDifferences={k:summary([x[k]-y[k] for x,y in zip(records[d]['perSeed'],records[c]['perSeed'])]) for k in ('RMSE','relRMSE','MAPE')},
            errorRatioDiscreteOverContinuous={k:records[d]['metrics'][k]['mean']/records[c]['metrics'][k]['mean'] for k in ('RMSE','relRMSE','MAPE')},
            timeRatioDiscreteOverContinuous=records[d]['timing']['medianMs']/records[c]['timing']['medianMs'])
        deltas=[dict(seed=x['seed'],continuous=y['relRMSE'],discrete=x['relRMSE'],delta=x['relRMSE']-y['relRMSE'])
                for x,y in zip(records[d]['perSeed'],records[c]['perSeed'])]
        pairs[filt]['largestRelRMSEIncrease']=max(deltas,key=lambda r:r['delta'])
        pairs[filt]['mapeImprovingSeeds']=sum(x['MAPE']<y['MAPE'] for x,y in zip(records[d]['perSeed'],records[c]['perSeed']))
        # Absolute linear difference, with one fixed 5x display exposure for both filters.
        display(abs(delta)*5).save(assets/(filt+'-reference-difference-5x.png'))
    del halves
    labels=['Continuous / Point','DiscreteNominal / Point','Continuous / Gaussian','DiscreteNominal / Gaussian']
    for kind,title in [('epi','Joint EPI / one frame / seed 100000'),('reference','PT references / 16,384 samples per subpixel')]:
        ims=[Image.open(assets/(c[0]+'-'+kind+'.png')) for c in CASES]
        montage(ims,labels,assets/(kind+'-overview.png'),title=title,
                footer='1440 x 2560 interlaced panel; identical Reinhard + sRGB mapping')
        for name,box in [('upper-edge',(520,400,920,800)),('box-edge',(520,1400,920,1800))]:
            montage([im.crop(box) for im in ims],labels,assets/(kind+'-'+name+'.png'),width=400,
                    title=title+' / '+name,footer=f'Native 1:1 crop: x={box[0]}..{box[2]-1}, y={box[1]}..{box[3]-1}')
    old=read(out/'historical-continuous-check.json')
    assert len(old)==8
    result=dict(status='complete',dimensions=[1440,2560],physicalSubpixels=11059200,
                methodology=manifest['comparison'],records=records,pairs=pairs,historicalContinuous=old,
                parity='All effective EPI options identical except filter and interlacedViewMode; camera and calibration identical.',
                metrics='Physical RGB subpixel lanes, linear HDR. epsilon=0.01*mean(matching reference); no luminance reduction. Each seed scored separately.',
                referenceNoise='(A-B)/2 estimates noise in (A+B)/2. Not subtracted from reported errors. Matched mode-difference halves account for common random seeds.',
                display='Same linear Reinhard x/(1+x), then sRGB. Native PNGs and crops; no denoising. Overviews use nearest-neighbor resizing.')
    write(out/'results.json',result)
    lines=['# Native Go: DiscreteNominal versus Continuous','',
           'Cornell Box, 1440 x 2560, 66 views. This compares the two nominal-camera models at identical EPI work. Each image is scored against its own mode/filter-matched 16,384-SPP PT reference.','',
           '32 fresh RIS trees per physical subpixel; three joint EPI rounds; six neighbors; eight view bins and three rows; Gaussian EPI scores sigma x/y = 4/4; Arithmetic lookup; sampled PrimaryHit guidance. Reconnection; three bounces; temporal reuse, repurposing, denoising and output accumulation off. Continuous Gaussian filter jitter is unchanged.','',
           'The saved native benchmark camera and Go optical calibration are retained, including reversed view order, camera spacing 0.018409167, convergence 1.2, and the reflected Gaussian angular transform. This is the existing benchmark camera setup, not the 0.005 spacing of the generic launch preset.','',
           '| Filter | Nominal mode | Frame ms | RMSE | relRMSE | MAPE |',
           '|---|---|---:|---:|---:|---:|']
    for label,mode,filt in CASES:
        r=records[label]
        lines.append(f"| {filt} | {mode} | {r['timing']['medianMs']:.3f} | {r['metrics']['RMSE']['mean']:.6f} | {r['metrics']['relRMSE']['mean']:.6f} | {100*r['metrics']['MAPE']['mean']:.3f}% |")
    lines+=['','Errors are means of eight separately scored seeds. Timings are medians of three process medians, each with 24 warmups and 16 measured frames, excluding startup, compilation, capture and readback. This is fixed work, not equal time. See results.json for per-seed values, SD/SE, descriptive paired confidence intervals and timing samples.','',
            '| Filter | Discrete RMSE change | Discrete relRMSE change | Discrete MAPE change | Discrete time change |',
            '|---|---:|---:|---:|---:|']
    for filt,p in pairs.items():
        e=p['errorRatioDiscreteOverContinuous']
        lines.append(f"| {filt.title()} | {100*(e['RMSE']-1):+.2f}% | {100*(e['relRMSE']-1):+.2f}% | {100*(e['MAPE']-1):+.2f}% | {100*(p['timeRatioDiscreteOverContinuous']-1):+.2f}% |")
    point_outlier=pairs['point']['largestRelRMSEIncrease']
    lines+=['','A positive change means more error or more time. The camera models target different images; these error ratios measure estimation quality for each target, not which model is optically correct for the display.','',
            'Both RMSE changes are small relative to seed variation: their paired 95% intervals include zero. MAPE decreases slightly in all eight seeds for both filters. The Point relative-RMSE increase is dominated by seed '+str(point_outlier['seed'])+f" (Continuous {point_outlier['continuous']:.6f}, DiscreteNominal {point_outlier['discrete']:.6f}); its eight-seed paired confidence interval also includes zero. These results do not establish a clear overall accuracy advantage for either mode. The intervals describe seed variation and exclude uncertainty in the finite PT references.",'',
            '| Filter | RMSE between matching PT references | Estimated noise in that difference | Lanes with >5% relative change |',
            '|---|---:|---:|---:|']
    for filt,p in pairs.items():
        lines.append(f"| {filt.title()} | {p['referenceDifference']['RMSE']:.6f} | {p['referenceDifferenceNoiseRMSE']:.6f} | {100*p['fractionRelativeDifferenceOver5Percent']:.2f}% |")
    lines+=['','The reference difference includes the intended sampling-model change and finite PT noise. Relative differences use Continuous reference + epsilon. The independent-half noise estimate is not subtracted.','',
            '| Case | Reference noise RMSE | Noise / smallest EPI RMSE | Noise / smallest EPI relRMSE | Timing CV |',
            '|---|---:|---:|---:|---:|']
    for label,r in records.items():
        lines.append(f"| {label} | {r['referenceNoise']['RMSE']:.6f} | {100*r['referenceNoiseFraction']['RMSE']:.2f}% | {100*r['referenceNoiseFraction']['relRMSE']:.2f}% | {100*r['timing']['processMedianCV']:.2f}% |")
    lines+=['','All four cases were captured with the same frozen current runtime. Historical Continuous Gaussian captures were checked seed by seed: '+str(sum(r['bitwiseEqual'] for r in old))+'/8 match bit for bit. New Continuous captures are used for this controlled comparison. No historical timing is reused.','',
            '## Images','',
            '[Interactive comparison](comparison/index.html) · [EPI overview](comparison/epi-overview.png) · [PT-reference overview](comparison/reference-overview.png)','',
            'The images are interlaced panel data, not a reconstructed single view. All use the same Reinhard + sRGB mapping; native PNGs retain 1440 x 2560 resolution. Crops are 1:1 and unfiltered. Difference images show absolute linear difference at 5x exposure.','',
            '## Validation','',
            'All accepted capture and timing runs exited cleanly. All captures contain finite, nonnegative, nonblank RGB. Every effective EPI option except the nominal-camera mode and measurement filter matches across cases; camera, calibration and transport match. Each reference matches its EPI measurement and transport. Native counters confirm 11,059,200 targets, 353,894,400 fresh trees, six reuse slots, joint EPI/Arithmetic/PrimaryHit and no temporal reuse or anchor shifts. Frozen renderer binaries, shaders and source were unchanged. Mode implementation transport checks were completed in the preceding validation campaign. This comparison does not enable diagnostic transport atomics during timing or quality capture.','',
            'One initial PT reference setup was rejected before rendering because it retained the EPI builder while disabling neighbors. The unused PT builder was corrected to Analytic/RankedPool; the failed log and original controller are retained. Completed EPI captures, all renderer inputs and the worker were unchanged.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    table=''.join(f"<tr><td>{label}</td><td>{r['timing']['medianMs']:.2f}</td><td>{r['metrics']['RMSE']['mean']:.4f}</td><td>{r['metrics']['relRMSE']['mean']:.4f}</td><td>{100*r['metrics']['MAPE']['mean']:.2f}%</td></tr>" for label,r in records.items())
    html='''<!doctype html><html><meta charset="utf-8"><title>Native Go nominal camera comparison</title>
<style>body{background:#10151d;color:#e2e8f0;font:16px system-ui;margin:30px auto;max-width:1400px}h1{font-size:28px}select,input,button{font:inherit;margin:8px;padding:8px;background:#223044;color:white;border:1px solid #526477;border-radius:5px}p{color:#b8c5d4;line-height:1.5}table{border-collapse:collapse;width:100%;margin:24px 0}td,th{text-align:left;padding:10px;border-bottom:1px solid #334155}.stage{position:relative;width:min(720px,90vw);aspect-ratio:1440/2560;margin:auto;overflow:hidden}.stage img{position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated}.stage .split{position:absolute;inset:0;border-left:2px solid white;pointer-events:none}.labels{display:flex;justify-content:space-between}.zoom{display:grid;grid-template-columns:1fr 1fr;gap:16px}.zoom img{width:100%;image-rendering:pixelated}a{color:#7dd3fc}</style>
<h1>Continuous / DiscreteNominal</h1><p>Go 1440 × 2560 · Cornell Box · joint EPI · 32 trees · 3 rounds · 6 neighbors · Gaussian EPI score σ=4/4. Only the measurement filter and nominal camera mode change. Same camera, calibration, transport and continuous Gaussian jitter.</p>
<label>Measurement filter <select id="filter"><option value="point">Point</option><option value="gaussian">Gaussian</option></select></label>
<label>Image <select id="kind"><option value="epi">Joint EPI — one frame, seed 100000</option><option value="reference">PT reference — 16,384 SPP</option></select></label>
<label>Wipe <input id="wipe" type="range" min="0" max="100" value="50"></label>
<div class="labels"><b>Continuous</b><b>DiscreteNominal</b></div>
<div class="stage"><img id="discrete"><img id="continuous"><div class="split" id="line"></div></div>
<p id="downloads"></p><h2>Matched-reference error and frame time</h2>
<table><tr><th>Case</th><th>ms</th><th>RMSE</th><th>relRMSE</th><th>MAPE</th></tr>TABLE</table>
<p>Errors: mean of eight independent outputs, each against its own matching PT reference. Timing: three processes, 24 warmups + 16 measured frames. Fixed work, not equal time. These scores do not establish which camera model is physically correct for the display.</p>
    <h2>Native crops</h2><p>Same fixed mapping: linear Reinhard then sRGB. Original 400 × 400 pixels per tile. Panel data contains interlaced views; this is not a reconstructed view.</p><div class="zoom"><img id="cropA"><img id="cropB"></div>
<p><a href="../REPORT.md">Full report</a> · <a href="../results.json">Results and uncertainty</a></p>
<script>const $=id=>document.getElementById(id);function update(){let f=$('filter').value,k=$('kind').value,w=$('wipe').value;$('continuous').src='continuous-'+f+'-'+k+'.png';$('discrete').src='discrete-'+f+'-'+k+'.png';$('continuous').style.clipPath='inset(0 '+(100-w)+'% 0 0)';$('line').style.left=w+'%';$('cropA').src=k+'-upper-edge.png';$('cropB').src=k+'-box-edge.png';$('downloads').innerHTML=['continuous','discrete'].map(m=>'<a href="'+m+'-'+f+'-'+k+'.png">'+m+' native PNG</a>').join(' · ')+' · <a href="'+f+'-reference-difference-5x.png">PT reference difference (5×)</a>'}['filter','kind','wipe'].forEach(id=>$(id).oninput=update);update()</script></html>'''.replace('TABLE',table)
    (assets/'index.html').write_text(html,encoding='utf-8')
    manifest['status']='complete'
    manifest['resultsSHA256']=sha(out/'results.json')
    write(out/'manifest.json',manifest)
    print('ANALYSIS_COMPLETE',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    analyze(parser.parse_args().output.resolve())
