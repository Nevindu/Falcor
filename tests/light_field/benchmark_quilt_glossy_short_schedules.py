"""Glossy S/A/SS/SA counterpart, retaining known transport failures explicitly."""
import argparse,shutil
from pathlib import Path
import numpy as np
import benchmark_quilt_short_schedules as common
from single_view_equal_time import read,write,sha,rgb
from benchmark_quilt_pure_epi import runtime_hashes

PRIOR=common.base.ROOT/'build/lf-quilt-glossy/20261029-r020-ssa8-matched-pt'
RUNTIME=PRIOR.parent/'20261029-r020-reference/runtime'
OUT=PRIOR.parent/'20261031-r020-short-schedules-decoupled';A=OUT/'analysis'
TEMPLATE=common.PRIOR
original_report=common.report

def reference(level):
    expected={r['path']:r['sha256'] for r in read(PRIOR/'analysis/cache/reference.json')['inputs']}
    halves=[];inputs=[]
    for folders in level['halves']:
        acc=np.zeros((4092,4092,3),'f8');total=0
        for name in folders:
            f=Path(name);m=read(f/'reference.json');p=f/m['image'];h=sha(p)
            assert h==expected[str(p)]
            assert sha(Path(read(f/'settings.json')['scene']))==sha(OUT/'cornell_box.pyscene')
            acc+=rgb(p).astype('f8')*m['spp'];total+=m['spp'];inputs.append(dict(path=str(p),sha256=h,spp=m['spp']))
        assert total*2==level['spp'];halves.append(acc/total)
    return (halves[0]+halves[1])/2,(halves[0]-halves[1])/2,inputs

def prepare():
    if (OUT/'manifest.json').exists():return read(OUT/'manifest.json')
    assert shutil.disk_usage(common.base.ROOT).free>5*2**30
    OUT.mkdir(parents=True);A.mkdir()
    expected=read(PRIOR/'manifest.json')['runtimeHashes'];assert runtime_hashes(RUNTIME)==expected
    for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','native-device-camera.json']:shutil.copy2(PRIOR/n,OUT/n)
    for n in ['pairs.npz','pairs.json']:shutil.copy2(PRIOR/'analysis'/n,A/n)
    plan=read(common.base.ROOT/'build/lf-quilt-lambertian-support/20261031/short-schedules-decoupled/plan.json')
    plan.update(scene='Glossy Cornell, StandardMaterial non-light surfaces roughness0.20, metallic0, IOR1.5; emission-only light',referenceSPP=16384,
        runtime='Exact original glossy benchmark runtime; no endpoint diagnostic patches or production changes.',
        validation='Retain known initial/repeated identity and reuse-inverse failures. Provisional implementation comparison. Require scalar conservation, no temporal domains, settings/material/camera parity, finite outputs and reference noise gate.',
        retention='Reuse existing16k glossy reference; all64 quality frames new. Keep first full HDR per schedule, per-seed metrics and compact samples. Delete only scored new scratch quality HDRs.')
    write(OUT/'plan.json',plan)
    m=dict(runtime=str(RUNTIME),runtimeHashes=expected,parentManifestSHA256=sha(PRIOR/'manifest.json'),inputs={n:sha(OUT/n) for n in ['worker.py','cornell_box.pyscene','calibration.json','reference-level.json','plan.json']})
    write(OUT/'manifest.json',m);return m

class Experiment(common.Experiment):
    def launch(self,label,c):
        if c.get('compactQuality'):c['analyzer']=str(Path(__file__).resolve())
        return super().launch(label,c)

def validate(e):
    if (OUT/'validation.json').exists():return
    checks=[];passed=True;allowed={'identityFailures','repeatedIdentityFailures','reuseInverseFailures'}
    for arm in common.ARMS:
        on=e.launch('validation/'+arm,e.cfg(arm,'validation',[713,714],True))
        off=e.launch('validation/'+arm+'-coupled',e.cfg(arm,'validation',[713,714],True,False))
        diffs=[];failures=[]
        for x,y in zip(read(on/'samples.json'),read(off/'samples.json')):
            for mode,r in [('decoupled',x),('coupled',y)]:
                s=r['statistics'];f={k:s[k] for k in common.base.FAILURES if s[k]}
                assert set(f)<=allowed,(arm,mode,f)
                assert s['reuseInverseTests']>0 and s['temporalDomains']==0
                failures.append(dict(seed=r['seed'],mode=mode,failures=f,identityTests=s['identityTests'],reuseInverseTests=s['reuseInverseTests']))
                passed=passed and not f
            a=rgb(on/x['image']).astype('f8')@[.299,.587,.114];b=rgb(off/y['image']).astype('f8')@[.299,.587,.114]
            assert np.allclose(a,b,rtol=5e-5,atol=2e-5);diffs.append(float(abs(a-b).max()))
        checks.append(dict(arm=arm,transport=failures,scalarConservationPassed=True,maxScalarDifferences=diffs))
    write(OUT/'validation.json',dict(passed=passed,status='provisional-current-implementation',checks=checks,tolerancesUnchanged=True))

def report():
    original_report()
    p=A/'report.html';s=p.read_text(encoding='utf-8')
    s=s.replace('Diffuse Cornell quilt: S, A, SS and SA','Glossy Cornell quilt: S, A, SS and SA — provisional')
    s=s.replace('Diffuse quilt: S, A, SS and SA','Glossy quilt: S, A, SS and SA')
    s=s.replace('Fully Lambertian non-light materials; emission-only light. Existing frozen diffuse runtime reused without shader edits.',
        'Glossy non-light materials: roughness0.20, metallic0, IOR1.5; emission-only light. Original frozen glossy runtime reused without shader edits.')
    s=s.replace('existing32,768-spp PT reference','existing16,384-spp glossy PT reference')
    s=s.replace('Strict reduced-resolution identity/inverse checks and coupled/decoupled scalar conservation pass for every schedule with unchanged tolerances.',
        'Strict reduced-resolution transport checks fail: counts are preserved in validation.json. Coupled/decoupled scalar conservation passes for every schedule with unchanged tolerances.')
    banner='<p style="background:#fff0ce;padding:16px"><b>Provisional implementation results.</b> Known glossy identity and inverse transport failures remain in this runtime. The endpoint-offset discrepancy and rare hybrid-threshold disagreements were investigated previously; diagnostic patches are not applied here. This comparison characterizes the current implementation and does not establish estimator correctness. <a href="../../20261029-r020-transport-diagnosis/analysis/report.html">Transport diagnosis</a>.</p>'
    s=s.replace('</h1>','</h1>'+banner,1);p.write_text(s,encoding='utf-8')
    q=read(A/'summary.json');q.update(status='provisional-current-implementation',scene=read(OUT/'plan.json')['scene']);write(A/'summary.json',q)

def bind():
    common.OUT=OUT;common.A=A;common.RUNTIME=RUNTIME;common.PRIOR=TEMPLATE
    common.prepare=prepare;common.Experiment=Experiment;common.validate=validate;common.report=report
    common.bind();common.core.reference=reference

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--server',action='store_true');args=p.parse_args();bind()
    if args.server:common.core.server()
    else:
        common.run()
        shutil.copy2(__file__,OUT/Path(__file__).name)
        write(OUT/'completion.json',dict(complete=True,status='provisional-current-implementation',report=str(A/'report.html')))
