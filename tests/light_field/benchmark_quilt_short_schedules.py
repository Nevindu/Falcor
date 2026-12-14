"""Diffuse one-tree S/A/SS/SA comparison using the frozen schedule runtime."""
import argparse,copy,shutil,subprocess,sys
from pathlib import Path
import numpy as np
import benchmark_quilt_view_ablation as base
import analyze_quilt_count_decoupled as core
from analyze_quilt_schedules import paired
from benchmark_quilt_pure_epi import runtime_hashes
from prepare_quilt_count_decoupled import SEEDS
from single_view_equal_time import read,write,sha,rgb

PRIOR=base.ROOT/'build/lf-quilt-lambertian-support/20261029/schedule-decoupled'
OUT=base.ROOT/'build/lf-quilt-lambertian-support/20261031/short-schedules-decoupled'
A=OUT/'analysis';RUNTIME=PRIOR/'runtime';ARMS=['S','A','SS','SA']

def bind():
    core.OUT=OUT;core.A=A;core.CACHE=A/'cache';core.ARMS={a:(8 if 'A' in a else 0,6) for a in ARMS}
    core.paired=lambda a,b,contrasts=12:paired(a,b,12)

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert shutil.disk_usage(base.ROOT).free>5*2**30
    OUT.mkdir(parents=True);A.mkdir()
    expected=read(PRIOR/'manifest.json')['runtimeHashes']['runtime'];assert runtime_hashes(RUNTIME)==expected
    for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json']:
        shutil.copy2(PRIOR/n,OUT/n)
    for n in ['pairs.npz','pairs.json']:shutil.copy2(PRIOR/'analysis'/n,A/n)
    plan=dict(arms=ARMS,trees=1,rounds={a:len(a) for a in ARMS},decoupled=True,temporal=False,
        neighborsPerRound=6,spatialRadiusPixels=10,angularOtherViewSupport=8,dimensions=[4092,4092],views=66,
        scene='Fully Lambertian Cornell, emission-only light',spacingMeters=.018409167,shift='Hybrid',
        seeds=SEEDS,referenceSPP=32768,primaryEmissionExcluded=True,
        methodology='16 paired seeds; full-quilt linear RGB and Rec709 errors, no denoising or accumulation. Six pairwise contrasts across two metrics use joint Bonferroni family12, t15 intervals. Independent reference-half sensitivity. S vs A and SS vs SA compare equal round counts; one vs two rounds compares different work.',
        timing='Three rotated processes per arm,2s preconditioning,24warmup,16fenced complete frames; capture/profiling/statistics off. Median process time, CV<=5%.',
        runtime='Reuse exact frozen diffuse schedule-mask runtime; no glossy diagnostic patches or production changes.',
        retention='Reuse existing32k reference. Keep first HDR per arm, all per-seed metrics and compact output samples; delete only newly scored nonrepresentative scratch HDRs.')
    write(OUT/'plan.json',plan)
    m=dict(runtime=str(RUNTIME),runtimeHashes=expected,inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']})
    write(OUT/'manifest.json',m);return m

class Experiment:
    def __init__(self):self.out=OUT;self.manifest=prepare()
    def check_runtime(self):
        assert runtime_hashes(RUNTIME)==self.manifest['runtimeHashes']
        for n,h in self.manifest['inputs'].items():assert sha(OUT/n)==h
    def progress(self,msg):print(msg,flush=True);write(OUT/'progress.json',dict(message=msg))
    def cfg(self,arm,phase,seeds=None,small=False,decoupled=True):
        c=copy.deepcopy(read(PRIOR/'timing/SSA/0/settings.json'))
        c.update(arm=arm,schedule=arm,phase=phase,seeds=SEEDS if seeds is None else seeds,scene=str(OUT/'cornell_box.pyscene'),dimensions=[352,192] if small else [4092,4092])
        o=c['options'];o['samplesPerPixel']=1
        o['reSTIRPathTracingOptions'].update(useTemporalResampling=False,useDecoupledShading=decoupled)
        o['lightFieldOptions'].update(calibrationProfile=str(OUT/'calibration.json'),rounds=len(arm),
            quiltViewCount=1+sum((ch=='A')<<i for i,ch in enumerate(arm)),validateTransport=phase=='validation')
        return c
    def launch(self,label,c):base.DEPLOY=RUNTIME;return base.Campaign.launch(self,label,c)

def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[]
    for arm in ARMS:
        on=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        off=e.launch('validation/'+arm+'-coupled',e.cfg(arm,'validation',[713,714],True,False))
        diffs=[]
        for x,y in zip(read(on/'samples.json'),read(off/'samples.json')):
            for r in [x,y]:
                s=r['statistics'];assert all(s[k]==0 for k in base.FAILURES),(arm,s)
                assert s['reuseInverseTests']>0 and s['temporalDomains']==0
            a=rgb(on/x['image']).astype('f8')@[.299,.587,.114];b=rgb(off/y['image']).astype('f8')@[.299,.587,.114]
            assert np.allclose(a,b,rtol=5e-5,atol=2e-5)
            diffs.append(float(abs(a-b).max()))
        checks.append(dict(arm=arm,strictTransportPassed=True,scalarConservationPassed=True,maxScalarDifferences=diffs))
    write(OUT/'validation.json',dict(passed=True,checks=checks,tolerancesUnchanged=True))

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    core.quality_summary();q=read(A/'quality.json');t=read(OUT/'timings.json');rows=[]
    for arm in ARMS:
        m=q['arms'][arm]['metrics'];ms=t[arm]['medianMs']
        rows.append(dict(arm=arm,timeMs=ms,RGBMSE=m['RGB']['MSE'],RGBRMSE=m['RGB']['RMSE'],YMSE=m['Rec709']['MSE'],YRMSE=m['Rec709']['RMSE'],timeRGBMSE=ms*m['RGB']['MSE'],timeYMSE=ms*m['Rec709']['MSE']))
    write(A/'summary.json',dict(rows=rows,comparisons=q['comparisons'],seeds=SEEDS,referenceSPP=q['referenceSPP'],validation=read(OUT/'validation.json')))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,key,title in zip(axes,['RGBMSE','YMSE','timeRGBMSE'],['RGB MSE','Rec.709 luminance MSE','Time × RGB MSE']):
        ax.bar(ARMS,[r[key] for r in rows]);ax.set_title(title)
    fig.savefig(A/'errors.png',dpi=150);plt.close(fig)
    ref=np.load(A/'cache/reference.npy',mmap_mode='r');mask=np.load(core.BASE/'analysis/primary-emitter-mask.npz')['mask'].reshape(4092,4092)
    x=32%11*372;y=(5-32//11)*682;sl=np.s_[y:y+682,x:x+372]
    tiles={'Reference':ref[sl].copy()};tiles['Reference'][mask[sl]]=[85,60,20]
    for arm in ARMS:tiles[arm]=rgb(Path(read(A/f'captures/{arm}/{SEEDS[0]}.json')['source']['path']))[sl]
    fig,axes=plt.subplots(1,5,figsize=(15,6),layout='constrained')
    for ax,(name,z) in zip(axes,tiles.items()):z=np.maximum(z,0);ax.imshow((z/(1+z))**(1/2.2));ax.set_title(name);ax.axis('off')
    fig.savefig(A/'view32.png',dpi=140);plt.close(fig)
    table=''.join('<tr><td>'+r['arm']+'</td>'+''.join(f'<td>{r[k]:.6f}</td>' for k in ['timeMs','RGBMSE','RGBRMSE','YMSE','YRMSE','timeRGBMSE','timeYMSE'])+'</tr>' for r in rows)
    contrasts=''
    for left,right in [('A','S'),('SA','SS'),('SS','S'),('SA','S')]:
        vals=[]
        for metric in ['RGB','Rec709']:
            a=q['arms'][left]['metrics'][metric]['perSeedMSE'];b=q['arms'][right]['metrics'][metric]['perSeedMSE'];p=paired(a,b,12)
            vals.append(f"{p['relativePercent']:+.2f}% [{p['relativeCI95'][0]:+.2f}%, {p['relativeCI95'][1]:+.2f}%]")
        contrasts+=f'<tr><td>{left} versus {right}</td><td>{vals[0]}</td><td>{vals[1]}</td></tr>'
    text=f'''<!doctype html><meta charset="utf-8"><title>Diffuse quilt: S, A, SS and SA</title><style>body{{font:16px/1.6 system-ui;max-width:1350px;margin:32px auto;padding:0 24px}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{padding:9px;border-bottom:1px solid #ccc;text-align:right}}td:first-child{{text-align:left}}img{{max-width:100%}}</style>
<h1>Diffuse Cornell quilt: S, A, SS and SA</h1><p>4092×4092,66views,18.409167mm spacing, one tree, six neighbors each round. Decoupled shading on; temporal reuse, denoising and accumulation off. Hybrid shift. S: same-view Falcor disk, radius10px. A: pure EPI, eight-other-view support, distinct selection without replacement. Fully Lambertian non-light materials; emission-only light. Existing frozen diffuse runtime reused without shader edits.</p>
<p>16 paired seeds against the existing32,768-spp PT reference. Primary emission excluded; full-quilt linear HDR denominator. Metrics average per-frame MSE; RMSE is the square root of mean MSE.</p>
<table><tr><th>Schedule</th><th>Time ms</th><th>RGB MSE</th><th>RGB RMSE</th><th>Y MSE</th><th>Y RMSE</th><th>ms × RGB MSE</th><th>ms × Y MSE</th></tr>{table}</table><img src="errors.png">
<h2>Paired comparisons</h2><p>Negative favors the first schedule. Adjusted95% intervals use one Bonferroni family of12: all six pairwise contrasts across RGB and luminance, t(15). Percentage intervals scale absolute-difference bounds by the observed baseline mean; they are not ratio confidence intervals. All comparisons and independent reference-half sensitivity are in quality.json.</p><table><tr><th>Comparison</th><th>RGB MSE change</th><th>Luminance MSE change</th></tr>{contrasts}</table>
<p>S versus A and SS versus SA compare equal round counts. One versus two rounds changes computational work. Time × MSE is an efficiency diagnostic, not a rendered equal-time comparison. Fresh timings use three rotated processes per arm,2s preconditioning,24warmup and16fenced frames, with captures/profiling/readbacks disabled. All timing CVs≤5%.</p>
<p>Strict reduced-resolution identity/inverse checks and coupled/decoupled scalar conservation pass for every schedule with unchanged tolerances. Reference-noise/RGB-RMSE≤5% for all arms. No reference-noise subtraction.</p><img src="view32.png"><p>View32, first paired seed, common Reinhard and gamma1/2.2 display.</p>
<p><a href="summary.json">Summary</a> · <a href="quality.json">Per-seed metrics and comparisons</a> · <a href="../validation.json">Validation</a> · <a href="../plan.json">Protocol</a> · <a href="../timings.json">Timing</a></p>'''
    (A/'report.html').write_text(text,encoding='utf-8')

def run():
    e=Experiment();validate(e);core.prepare()
    for arm in ARMS:
        for label,seeds in [('pilot',SEEDS[:1]),('quality',SEEDS[1:])]:
            c=e.cfg(arm,'quality',seeds);c.update(compactQuality=True,analysisPython=sys.executable,analyzer=str(Path(__file__).resolve()))
            e.launch(label+'/'+arm,c)
    core.quality_summary()
    if not (OUT/'timings.json').exists():
        for i in range(3):
            for arm in ARMS[i:]+ARMS[:i]:e.launch(f'timing/{arm}/{i}',e.cfg(arm,'timing',[]))
        timings={arm:base.summarize([read(OUT/f'timing/{arm}/{i}/timing.json')['samplesMs'] for i in range(3)]) for arm in ARMS}
        assert all(v['processMedianCV']<=.05 for v in timings.values());write(OUT/'timings.json',timings)
    report();e.check_runtime();shutil.copy2(__file__,OUT/Path(__file__).name)
    for n in ['reference.npy','noise.npy']:core.safe_unlink(A/'cache'/n,A/'cache')
    write(OUT/'completion.json',dict(complete=True,report=str(A/'report.html')));e.progress('Short-schedule benchmark complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--server',action='store_true');args=p.parse_args();bind()
    if args.server:core.server()
    else:run()
