"""Explicitly authorized native diffuse Cornell, 1 tree/3 rounds/6 slots campaign.

Private frozen runtime; no production shader changes. Resume completed jobs only.
"""
import ast
import copy
import csv
from datetime import datetime, timezone
from pathlib import Path
import shutil
import statistics as st
import traceback

import numpy as np
import benchmark_lf_baseline_ablation as b

ROOT = Path(__file__).resolve().parents[2]
PRIOR = ROOT / 'build/lf-baseline-ablation/20261021-69p696mm'
OUT = ROOT / 'build/lf-diffuse-four-selectors/20261028-t1-r3-k6'
LEVEL = '69p696mm'
ARMS = ['enumeration', 'cells', 'epi', 'disk']
b.ROOT = ROOT
b.OUT = OUT


def prepare():
    if (OUT / 'manifest.json').exists():
        assert b.read(OUT / 'manifest.json')['controllerSHA256'] == b.sha(__file__)
        return
    b.idle()
    assert shutil.disk_usage(ROOT).free > 12 * 2**30
    OUT.mkdir(parents=True, exist_ok=False)
    b.status('Freezing diffuse Cornell benchmark runtime')
    shutil.copytree(b.DEPLOY, OUT / 'runtime', ignore=b.IGNORE)
    # Reuse only the already-audited emission-only transformation, without
    # importing or executing the unrelated quilt campaign controller.
    source = (ROOT / 'tests/light_field/benchmark_quilt_lambertian_support.py').read_text()
    tree = ast.parse(source)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('replace_body', 'emission_only_shader')]
    namespace = {}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<emission-only>', 'exec'), namespace)
    material = OUT / 'runtime/shaders/Rendering/Materials/StandardMaterialInstance.slang'
    before = b.sha(material)
    material.write_text(namespace['emission_only_shader'](material.read_text()), encoding='utf-8')
    shutil.copy2(ROOT / 'data/light_field/cornell_box_lambertian.pyscene', OUT / 'cornell_box.pyscene')
    shutil.copy2(PRIOR / f'profiles/{LEVEL}.json', OUT / 'calibration.json')
    worker = (PRIOR / 'worker.py').read_text()
    worker = worker.replace("m.loadScene(cfg['scene'])", """os.environ['LF_VERIFIED_EMISSION_ONLY'] = '1'
m.loadScene(cfg['scene'])
audit=[]
for index in range(m.scene.stats['materialCount']):
    mat=m.scene.get_material(index)
    assert ('Standard' if mat.name=='Light' else 'PBRTDiffuse') in str(mat.type)
    assert mat.emissive == (mat.name=='Light')
    audit.append(dict(name=mat.name,type=str(mat.type),emissive=mat.emissive))
assert sum('Standard' in x['type'] for x in audit)==1
save('material-audit.json',audit)""")
    (OUT / 'worker.py').write_text(worker)
    old = b.read(PRIOR / 'configs.json')
    configs = {}
    for arm in ARMS + ['pt']:
        c = copy.deepcopy(old[LEVEL + '/' + (arm if arm in ('disk', 'pt') else 'epi')])
        c.update(scene=str(OUT / 'cornell_box.pyscene'))
        c['options']['samplesPerPixel'] = 1
        lf = c['options']['lightFieldOptions']
        lf.update(calibrationProfile=str(OUT / 'calibration.json'), rounds=3,
                  epiGeometryGate=False, epiDirectEnumeration=arm=='enumeration',
                  epiDirectCellEnumeration=arm=='cells', epiDirectIntervalRanks=False,
                  epiDirectViewRadius=4., epiDirectResidualRadius=8.,
                  epiDirectOccupiedPeriods=True, neighborDiagnosticSamples=0,
                  measureReuseSuccess=False, profileReuseStages=False)
        if arm in ('enumeration','cells'):
            lf['jointPoolBuilder'] = 'EPIDirect'
        configs[LEVEL + '/' + arm] = c
    b.write(OUT / 'configs.json', configs)
    m = b.read(PRIOR / 'manifest.json')
    b.write(OUT / 'manifest.json', dict(status='prepared', createdUTC=datetime.now(timezone.utc).isoformat(),
        camera=m['camera'], levels=m['levels'], seeds=b.SEEDS, controllerSHA256=b.sha(__file__),
        settings='Diffuse Cornell native 1440x2560; Continuous Point; baseline 69.696mm; 1 tree; 3 rounds; 6 slots; Hybrid; full sampling; no temporal reuse; primary emission separated; reflected DI reused.',
        selectors=dict(enumeration='Exact band V=4 views, Rx=8 pixels, Ry=1 row; Algorithm R uniform.',
            cells='Same band and RNG, conservative FP32 membership certification with exact fallback.',
            epi='Uniform EPI, 8 bins, 3 rows, 2 brackets; shared geometry; no compatibility gate.',
            disk='SingleView disk sequence, radius 8 pixels; normal dot >=.5 and relative radial depth <.1 gate; no refill.'),
        lighting='Seven PBRTDiffuse reflectors; StandardMaterial emitter has zero scattering and unchanged radiance [85,60,20].',
        materialOriginalSHA256=before, materialPrivateSHA256=b.sha(material),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'), calibrationSHA256=b.sha(OUT/'calibration.json'),
        runtimeHashes=b.hashes(OUT/'runtime'), workerSHA256=b.sha(OUT/'worker.py'),
        timing='3 processes before and 3 after quality, 2s preconditioning,24 warmup,16 fenced frames each; profiler/capture off.',
        metrics='Full illumination physical subpixel errors; epsilon=.01 mean(reference); both time-error conventions recorded.'))
    shutil.copy2(__file__, OUT / 'controller.py')
    shutil.copy2(Path(b.__file__), OUT / 'controller-dependency.py')


def validate():
    if (OUT/'validation.json').exists():
        assert b.read(OUT/'validation.json')['passed']
        return
    images = {}
    for arm in ARMS + ['pt']:
        folder=b.launch('validation/'+arm,b.config(LEVEL,arm,spp=20 if arm=='pt' else None,
            seeds=[100000,204729,100000]))
        rows=b.read(folder/'samples.json')
        ims=[b.rgb(folder/r['image']) for r in rows]
        assert np.array_equal(ims[0].view('u4'),ims[2].view('u4')),arm
        assert not np.array_equal(ims[0],ims[1]),arm
        if arm in ('enumeration','cells'): images[arm]=ims
    parity=[np.array_equal(a.view('u4'),c.view('u4')) for a,c in zip(images['enumeration'],images['cells'])]
    assert all(parity), 'Old enumeration/cells differ'
    b.write(OUT/'validation.json',dict(passed=True,finite=True,repeatBitwise=True,
        seedVariation=True,enumerationCellsImageBitwise=parity))


def run():
    if (OUT/LEVEL/'matching.json').exists():return
    for i in range(3):
        order=ARMS[i:]+ARMS[:i]
        for a in order:b.timer(LEVEL,a,'pre',i)
    pre={a:b.timing(LEVEL,a,'pre') for a in ARMS}
    pp={20:b.timing(LEVEL,'pt','pre',20)}
    initial={}
    for a in ARMS:
        n=max(1,int(20*pre[a]['ms']/pp[20]['ms']))
        for _ in range(30):
            for z in (n,n+1):
                if z not in pp:pp[z]=b.timing(LEVEL,'pt','pre',z)
            if pp[n]['ms']<=pre[a]['ms']<pp[n+1]['ms']:break
            n+=1 if pp[n+1]['ms']<=pre[a]['ms'] else -1
            assert 1<=n<=128
        else:raise RuntimeError('Unstable PT pre bracket')
        initial[a]=n
    b.write(OUT/LEVEL/'pre-match.json',dict(reuse=pre,pt=pp,initial=initial))
    for a in ARMS:b.quality(LEVEL,a)
    # Eight paired independent estimates plus one exact replay per arm.
    for i in range(9):
        fs=[OUT/LEVEL/'quality'/a for a in ('enumeration','cells')]
        rs=[b.read(f/'samples.json')[i] for f in fs]
        assert np.array_equal(*(b.rgb(f/r['image']).view('u4') for f,r in zip(fs,rs)))
    counts=sorted({n+k for n in initial.values() for k in (0,1)})
    for n in counts:b.quality(LEVEL,'pt',n)
    jobs=[(a,None) for a in ARMS]+[('pt',n) for n in counts]
    for i in range(3):
        order=jobs[i:]+jobs[:i]
        if i==1:order=order[::-1]
        for a,n in order:b.timer(LEVEL,a,'post',i,n)
    post={a:b.timing(LEVEL,a,'post') for a in ARMS}
    pq={n:b.timing(LEVEL,'pt','post',n) for n in counts}
    matched={}
    for a in ARMS:
        n=initial[a]
        for _ in range(30):
            for z in (n,n+1):
                if z not in pp:pp[z]=b.timing(LEVEL,'pt','pre',z)
                if z not in pq:pq[z]=b.timing(LEVEL,'pt','post',z)
            fits=lambda z:pp[z]['ms']<=pre[a]['ms'] and pq[z]['ms']<=post[a]['ms']
            if not fits(n):n-=1;continue
            if fits(n+1):n+=1;continue
            break
        else:raise RuntimeError('Unstable final PT bracket')
        for z in (n,n+1):b.quality(LEVEL,'pt',z)
        matched[a]=dict(ptSPP=n,before=pre[a],after=post[a],ptBefore=pp[n],ptAfter=pq[n],
            adjacentBefore=pp[n+1],adjacentAfter=pq[n+1],
            boundaryStable=pp[n+1]['ms']>pre[a]['ms'] and pq[n+1]['ms']>post[a]['ms'])
    b.write(OUT/LEVEL/'matching.json',matched)


def reference(chunks):
    root=OUT/f'references/{LEVEL}'
    halves=[]
    for half in range(2):
        total=None
        for chunk in range(chunks):
            seeds=[50000000+half*100000000+1000003*i for i in range(128*chunk,128*(chunk+1))]
            f=b.launch(f'references/{LEVEL}/half-{half}-chunk-{chunk}',
                b.config(LEVEL,'pt','reference',spp=64,seeds=seeds))
            im=b.rgb(f/b.read(f/'reference.json')['image']).astype('f8')
            total=im if total is None else total+im
        halves.append(total/chunks)
    ref=(halves[0]+halves[1])/2; noise=(halves[0]-halves[1])/2
    den=ref+.01*ref.mean()
    np.save(root/'reference.npy',ref)
    b.write(root/'metadata.json',dict(spp=16384*chunks,path=str(root/'reference.npy'),sha256=b.sha(root/'reference.npy'),
        sceneSHA256=b.sha(OUT/'cornell_box.pyscene'), calibrationSHA256=b.sha(OUT/'calibration.json'),
        noise=dict(rmse_subpixel=float(np.sqrt(np.mean(noise**2))),relrmse_subpixel=float(np.sqrt(np.mean((noise/den)**2))),mape_subpixel=float(np.mean(abs(noise)/den))),
        estimator=f'Independent A,B {8192*chunks} SPP halves; reference=(A+B)/2; noise=(A-B)/2',epsilon=float(.01*ref.mean())))


def report():
    data=b.read(OUT/LEVEL/'results.json')
    lines=['# Fully diffuse Cornell: four selectors versus matched PT','',
        b.read(OUT/'manifest.json')['settings'],'',
        'Diffuse PBRT materials and an emission-only light; private frozen runtime. Reference and every comparison use the same scene, camera and transport settings. Eight paired quality seeds, six fresh timing processes per reported configuration. Times include the complete fenced frame, without profiling or image capture.', '',
        '| Method | Frame ms | RMSE | relRMSE | MAPE % | t × mean(RMSE)² | t × mean(relRMSE)² | t × mean(MAPE)² |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    flat=[]
    for name,row in data['rows'].items():
        e=row['mean'];te=row['timeSquareMean']
        lines.append(f"| {name} | {row['frameMs']:.3f} | {e['RMSE']:.6f} | {e['relRMSE']:.6f} | {100*e['MAPE']:.3f} | {te['RMSE']:.6f} | {te['relRMSE']:.6f} | {te['MAPE']:.6f} |")
        flat.append(dict(method=name,frameMs=row['frameMs'],**e,
            **{'t_square_mean_'+k:v for k,v in te.items()},**{'t_mean_square_'+k:v for k,v in row['timeMeanSquare'].items()}))
    lines+=['','Time-error uses milliseconds and MAPE as a fraction. Table follows t × (mean per-seed error)²; JSON/CSV additionally provide t × mean(per-seed error²). Errors score all physical R/G/B subpixels independently, without luminance conversion; relative denominator R + 0.01 mean(R).','',
        '| Selector | Matched PT SPP | RMSE / PT | relRMSE / PT | MAPE / PT | Paired MSE-ratio 95% CI |',
        '|---|---:|---:|---:|---:|---|']
    for a in ARMS:
        c=data['comparisons'][a];m=data['matching'][a];ci=c['RMSE']['pairedMSE95']
        lines.append(f"| {a} | {m['ptSPP']} | {c['RMSE']['errorRatio']:.6f} | {c['relRMSE']['errorRatio']:.6f} | {c['MAPE']['errorRatio']:.6f} | [{ci[0]:.6f}, {ci[1]:.6f}] |")
    lines+=['','PT matches use the largest integer SPP fitting both timing blocks; adjacent SPP results are included above. Ratios below one favor reuse. Bootstrap intervals include seed variation only, not timing/reference uncertainty.', '',
        'Old enumeration and optimized cells: all eight quality images and replay are bitwise identical.', '',
        f"Reference: {data['reference']['spp']:,} SPP. Estimated reference-noise/error fractions: {data['referenceNoiseFraction']}. Passes 5% threshold: {data['referencePasses5Percent']}.", '',
        'Exact band selectors: ±4 continuous views, ±8 pixels horizontal EPI residual, ±1 row; uniform sampling without replacement. Uniform EPI: eight bins, three rows, up to two brackets each. Gated disk: radius eight pixels, normal/depth gate, no refill. Only disk has a compatibility gate. These are distinct neighborhood definitions.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    b.write(OUT/'results.json',data)
    with (OUT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)


def main():
    prepare();validate();run()
    b.report=lambda:None
    for chunks in (1,2,4):
        reference(chunks);b.analyze_level(LEVEL)
        if b.read(OUT/LEVEL/'results.json')['referencePasses5Percent']:break
    assert b.hashes(OUT/'runtime')==b.read(OUT/'manifest.json')['runtimeHashes']
    report()
    m=b.read(OUT/'manifest.json');m.update(status='complete',completedUTC=datetime.now(timezone.utc).isoformat())
    b.write(OUT/'manifest.json',m);b.status('Complete: diffuse four-selector comparison')


if __name__=='__main__':
    try:main()
    except Exception:
        b.status('FAILED',traceback=traceback.format_exc());raise
